"""
Systeme SLAM stereo (sans ROS), structure d'ORB-SLAM3 adaptee a nos capteurs.

  Suivi (Tracking)
    Une image-cle est creee quand l'odometrie fusionnee (IMU + stereo) a avance de kf_min_distance ou
    tourne de kf_min_angle (ou apres kf_max_interval). Sa pose est predite par le mouvement odometrique
    depuis l'image-cle precedente, puis affinee par la vision : points de la carte locale projetes,
    appariement guide (rayon + Hamming + test du ratio), PnP RANSAC + Levenberg-Marquardt. Si la vision
    contredit fortement l'odometrie ou trouve trop peu de points, la prediction odometrique est gardee.
  Cartographie locale (LocalMapping)
    Nouveaux points de carte (profondeur stereo verifiee), graphe de covisibilite, BA local stereo sur une
    fenetre d'images-cles, rejet des observations aberrantes, elimination des points peu observes.
  Fermeture de boucle (LoopClosing)
    Sac de mots ORB (TF-IDF) + index inverse ; candidats anciens (> loop_min_age s), score superieur a
    celui des voisins, coherence sur plusieurs images-cles ; verification geometrique PnP dans les deux
    sens ; puis optimisation du graphe de poses (aretes sequentielles, de covisibilite et de boucle),
    correction des points de carte et fusion des points vus des deux cotes de la boucle.
  Carte : nuages denses des images-cles replaces avec les poses optimisees (voir mapping.py).

Repere "map" = base_link a la premiere image-cle (z vers le haut). Poses des images-cles : T_map_cam.
"""
import threading
import os
import time
from collections import defaultdict

import cv2
import numpy as np
from scipy.spatial import cKDTree

from slam.keyframe import SlamParams, build_keyframe, orb_extractor
from slam.optim import bundle_adjust, pose_graph_optimize, refine_pose_stereo
from stereovision.lie import inv_T, make_T, so3_log

CHI2_STEREO, CHI2_MONO = 7.815, 5.991


class Landmark:
    __slots__ = ('id', 'X', 'desc', 'obs', 'ref_kf')

    def __init__(self, lm_id, X, desc, ref_kf):
        self.id, self.X, self.desc, self.ref_kf = lm_id, X, desc, ref_kf
        self.obs = {}                                   # {kf_id: indice du point dans l'image-cle}


def _hamming(a, b):
    """Distances de Hamming (N, M) entre descripteurs ORB uint8 (N, 32) et (M, 32)."""
    x = np.bitwise_xor(a[:, None, :], b[None, :, :])
    return np.unpackbits(x, axis=2).sum(axis=2)


def _rot_deg(R):
    return float(np.degrees(np.linalg.norm(so3_log(R))))


class SlamSystem:

    def __init__(self, K, baseline, params=None, vocabulary=None, T_base_cam=None, log=print):
        self.K = np.asarray(K, float)
        self.baseline = float(baseline)
        self.p = params or SlamParams()
        self.voc = vocabulary
        self.T_base_cam = np.eye(4) if T_base_cam is None else np.asarray(T_base_cam, float)
        self.orb = orb_extractor(self.p)
        self.log = log
        self.lock = threading.RLock()
        self.kfs = []
        self.landmarks = {}
        self.next_lm = 0
        self.inv_index = defaultdict(set)
        self.loop_edges = []                            # (i, j, T_i^-1 T_j, racine information 6x6)
        self.loop_groups = []                           # [(groupe, compteur)] coherence des candidats
        self.last_loop_kf = None
        self.map_version = 0                            # incremente a chaque correction globale
        self.stats = defaultdict(float)

    # ------------------------------------------------------------------ acces
    @property
    def last_kf(self):
        return self.kfs[-1] if self.kfs else None

    @property
    def T_map_odom(self):
        """Correction SLAM du repere odometrique (derniere image-cle)."""
        kf = self.last_kf
        if kf is None:
            return None
        return kf.T_map_cam @ inv_T(kf.T_odom_cam)

    def need_keyframe(self, t, T_odom_cam):
        kf = self.last_kf
        if kf is None:
            return True
        d = inv_T(kf.T_odom_cam) @ T_odom_cam
        return (np.linalg.norm(d[:3, 3]) >= self.p.kf_min_distance
                or _rot_deg(d[:3, :3]) >= self.p.kf_min_angle_deg
                or t - kf.t >= self.p.kf_max_interval)

    # ------------------------------------------------------------------ entree principale
    def add_keyframe(self, t, gray, right, depth, rgb, T_odom_cam):
        t0 = time.perf_counter()
        prev = self.last_kf
        if prev is None:
            T_pred = self.T_base_cam.copy()            # map = base_link a la 1re image-cle
        else:
            T_pred = prev.T_map_cam @ inv_T(prev.T_odom_cam) @ T_odom_cam
        kf = build_keyframe(len(self.kfs), t, gray, right, depth, rgb, T_odom_cam, T_pred, self.K, self.baseline,
                            self.orb, self.p)
        if self.voc is not None:
            kf.words, kf.bow = self.voc.bow(kf.desc)
        with self.lock:
            if prev is not None:
                self._track_local_map(kf, prev)
            self._create_landmarks(kf)
            self.kfs.append(kf)
            self._update_covisibility(kf)
            self._cull_landmarks(kf)
        t1 = time.perf_counter()
        self.local_bundle_adjustment(kf)
        t2 = time.perf_counter()
        loop = self.detect_and_close_loop(kf)
        t3 = time.perf_counter()
        s = self.stats
        s['kf'] += 1
        s['ms_track'] += 1000 * (t1 - t0)
        s['ms_ba'] += 1000 * (t2 - t1)
        s['ms_loop'] += 1000 * (t3 - t2)
        s['tracked_ok'] += int(kf.tracked_ok)
        return kf, loop

    # ------------------------------------------------------------------ suivi
    def _local_kfs(self, ref):
        ids = {k.id for k in self.kfs[-self.p.local_kfs:]}
        ids |= set(sorted(ref.neighbors, key=ref.neighbors.get, reverse=True)[:self.p.local_kfs])
        return [self.kfs[i] for i in sorted(ids)]

    def _project(self, T_cam_map, X):
        Xc = X @ T_cam_map[:3, :3].T + T_cam_map[:3, 3]
        z = Xc[:, 2]
        with np.errstate(divide='ignore', invalid='ignore'):
            u = self.K[0, 0] * Xc[:, 0] / z + self.K[0, 2]
            v = self.K[1, 1] * Xc[:, 1] / z + self.K[1, 2]
        return np.stack([u, v], 1), z

    def _guided_match(self, kf, lm_ids, X, D, T_cam_map, radius):
        """Points de carte (X monde, descripteurs D) -> points de kf, par projection + Hamming + ratio."""
        if len(lm_ids) == 0 or len(kf.kps) == 0:
            return np.zeros((0, 2), int)
        uv, z = self._project(T_cam_map, X)
        h, w = int(2 * self.K[1, 2]), int(2 * self.K[0, 2])
        vis = (z > self.p.min_depth) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        idx = np.where(vis)[0]
        if len(idx) == 0:
            return np.zeros((0, 2), int)
        tree = cKDTree(kf.kps)
        cands = tree.query_ball_point(uv[idx], radius)
        best = {}
        for a, c in zip(idx, cands):
            if not c:
                continue
            c = np.asarray(c)
            d = _hamming(D[a:a + 1], kf.desc[c])[0]
            o = np.argsort(d)
            d1 = d[o[0]]
            if d1 > self.p.match_max_hamming:
                continue
            if len(o) > 1 and d1 > self.p.match_ratio * d[o[1]]:
                continue
            f = int(c[o[0]])
            if f not in best or best[f][1] > d1:
                best[f] = (a, d1)
        return np.array([(a, f) for f, (a, _) in best.items()], int).reshape(-1, 2)

    def _track_local_map(self, kf, prev):
        p = self.p
        local = self._local_kfs(prev)
        lm_ids = sorted({int(lid_) for k in local for lid_ in k.lm if lid_ >= 0 and int(lid_) in self.landmarks})
        if not lm_ids:
            kf.tracked_ok = False
            return
        X = np.array([self.landmarks[i].X for i in lm_ids])
        D = np.array([self.landmarks[i].desc for i in lm_ids])
        T_pred = kf.T_map_cam
        pairs = self._guided_match(kf, lm_ids, X, D, inv_T(T_pred), p.search_radius_px)
        if len(pairs) < p.min_tracked:
            pairs = self._guided_match(kf, lm_ids, X, D, inv_T(T_pred), 3 * p.search_radius_px)
        if len(pairs) < p.min_tracked:
            kf.tracked_ok = False
            self.stats['track_few'] += 1
            return
        obj = X[pairs[:, 0]].astype(np.float64)
        img = kf.kps[pairs[:, 1]].astype(np.float64)
        Tcw = inv_T(T_pred)
        rvec0, _ = cv2.Rodrigues(Tcw[:3, :3])
        ok, rvec, tvec, inl = cv2.solvePnPRansac(obj, img, self.K, None, iterationsCount=200,
                                                 reprojectionError=p.pnp_reproj_px, confidence=0.999,
                                                 flags=cv2.SOLVEPNP_AP3P)
        if os.environ.get('SLAM_DEBUG'):
            self.log(f'kf {kf.id}: paires {len(pairs)} inliers {0 if inl is None else len(inl)}')
        if not ok or inl is None or len(inl) < p.min_tracked:
            kf.tracked_ok = False
            self.stats['track_pnp_fail'] += 1
            return
        inl = inl.ravel()
        rvec, tvec = cv2.solvePnPRefineLM(obj[inl], img[inl], self.K, None, rvec, tvec)
        T_vis = inv_T(make_T(cv2.Rodrigues(rvec)[0], tvec.ravel()))
        # coherence avec l'odometrie (deplacement depuis l'image-cle precedente)
        d_odo = inv_T(prev.T_map_cam) @ T_pred
        d_vis = inv_T(prev.T_map_cam) @ T_vis
        dt = np.linalg.norm(d_vis[:3, 3] - d_odo[:3, 3])
        if (dt > p.max_odom_disagreement + 0.05 * np.linalg.norm(d_odo[:3, 3])
                or _rot_deg(d_odo[:3, :3].T @ d_vis[:3, :3]) > 3.0):
            kf.tracked_ok = False
            self.stats['track_disagree'] += 1
            return
        if p.track_use_pnp_pose or not p.odom_factors:
            kf.T_map_cam = T_vis
        # sinon : la pose reste la prediction odometrique ; le BA local fusionne vision + odometrie
        for a, f in pairs[inl]:
            lid = lm_ids[a]
            kf.lm[f] = lid
            self.landmarks[lid].obs[kf.id] = int(f)

    def _create_landmarks(self, kf):
        new = np.where((kf.lm < 0) & kf.has_depth)[0]
        Xw = kf.X[new] @ kf.T_map_cam[:3, :3].T + kf.T_map_cam[:3, 3]
        for f, X in zip(new, Xw):
            lm = Landmark(self.next_lm, X, kf.desc[f].copy(), kf.id)
            lm.obs[kf.id] = int(f)
            self.landmarks[lm.id] = lm
            kf.lm[f] = lm.id
            self.next_lm += 1

    def _update_covisibility(self, kf):
        cnt = defaultdict(int)
        for lid_ in kf.lm:
            if lid_ >= 0 and int(lid_) in self.landmarks:
                for k in self.landmarks[int(lid_)].obs:
                    if k != kf.id:
                        cnt[k] += 1
        kf.neighbors = {k: c for k, c in cnt.items() if c >= 15}
        for k, c in kf.neighbors.items():
            self.kfs[k].neighbors[kf.id] = c

    def _remove_landmark(self, lid):
        lm = self.landmarks.pop(lid, None)
        if lm is None:
            return
        for k, f in lm.obs.items():
            if self.kfs[k].lm[f] == lid:
                self.kfs[k].lm[f] = -1

    def _cull_landmarks(self, kf):
        """Points crees il y a 3 images-cles et jamais re-observes : supprimes (MapPointCulling)."""
        old = kf.id - 3
        if old < 0:
            return
        for lid in [int(lid_) for lid_ in self.kfs[old].lm if lid_ >= 0]:
            lm = self.landmarks.get(lid)
            if lm is not None and lm.ref_kf == old and len(lm.obs) < 2:
                self._remove_landmark(lid)

    # ------------------------------------------------------------------ BA local
    def local_bundle_adjustment(self, kf):
        p = self.p
        with self.lock:
            window = set(sorted(kf.neighbors, key=kf.neighbors.get, reverse=True)[:p.ba_window - 1])
            if p.odom_factors:                         # chaine sequentielle recente toujours optimisee
                window |= {k.id for k in self.kfs[-3:]}
            window = sorted(window | {kf.id})
            win = set(window)
            lms = {}
            for k in window:
                for lid_ in self.kfs[k].lm:
                    lid_ = int(lid_)
                    if lid_ >= 0 and lid_ in self.landmarks and len(self.landmarks[lid_].obs) >= 2:
                        lms[lid_] = self.landmarks[lid_]
            if len(window) < 2 or len(lms) < 30:
                return
            fixed_ids = set()
            for lm in lms.values():
                fixed_ids |= set(lm.obs) - win
            if 0 in win:
                fixed_ids.add(0)
            if p.odom_factors:                         # predecesseur de chaque image-cle : ancre odometrique
                fixed_ids |= {k - 1 for k in win if k > 0 and k - 1 not in win}
            if not fixed_ids:
                fixed_ids.add(window[0])
            pose_ids = sorted(win | fixed_ids)
            pidx = {k: i for i, k in enumerate(pose_ids)}
            lm_list = list(lms)
            lidx = {lid_: i for i, lid_ in enumerate(lm_list)}
            obs, sig, ref = [], [], []
            for lid_ in lm_list:
                for k, f in self.landmarks[lid_].obs.items():
                    if k not in pidx:
                        continue
                    k_ = self.kfs[k]
                    obs.append([pidx[k], lidx[lid_], k_.kps[f, 0], k_.kps[f, 1], k_.u_right[f]])
                    sig.append(p.ba_pixel_sigma * p.scale_factor ** k_.octave[f])
                    ref.append((lid_, k))
            poses_cw = np.array([inv_T(self.kfs[k].T_map_cam) for k in pose_ids])
            fixed = np.array([k in fixed_ids for k in pose_ids])
            pts = np.array([self.landmarks[lid_].X for lid_ in lm_list])
            rel = []
            if p.odom_factors:
                for k in pose_ids:
                    if k in win and k - 1 in pidx:
                        Z = inv_T(self.kfs[k - 1].T_odom_cam) @ self.kfs[k].T_odom_cam
                        d = float(np.linalg.norm(Z[:3, 3]))
                        rel.append((pidx[k - 1], pidx[k], Z, p.odom_sigma_t + p.odom_sigma_t_per_m * d,
                                    np.radians(p.odom_sigma_r_deg + p.odom_sigma_r_deg_per_m * d)))
        out, X, chi2 = bundle_adjust(poses_cw, fixed, pts, np.array(obs), self.K, self.baseline, np.array(sig),
                                     p.ba_iterations, rel=rel)
        with self.lock:
            for k in pose_ids:
                if k in win:
                    self.kfs[k].T_map_cam = inv_T(out[pidx[k]])
            for lid_, i in lidx.items():
                if lid_ in self.landmarks:
                    self.landmarks[lid_].X = X[i]
            stereo = np.isfinite(np.array(obs)[:, 4])
            bad = chi2 > np.where(stereo, CHI2_STEREO, CHI2_MONO)
            if os.environ.get('SLAM_DEBUG'):
                self.log(f'BA kf {kf.id}: obs {len(chi2)} chi2 med {np.median(chi2):.2f} p99 '
                         f'{np.percentile(chi2, 99):.1f} max {chi2.max():.1f} bad {int(bad.sum())}')
            for (lid_, k), b in zip(ref, bad):
                lm = self.landmarks.get(lid_)
                if b and lm is not None and k in lm.obs:
                    f = lm.obs.pop(k)
                    self.kfs[k].lm[f] = -1
                    if not lm.obs:
                        self.landmarks.pop(lid_)
            self.stats['ba_runs'] += 1
            self.stats['ba_outliers'] += int(bad.sum())

    # ------------------------------------------------------------------ fermeture de boucle
    def _bow_score(self, a, b):
        return self.voc.score(a.bow, b.bow) if a.bow and b.bow else 0.0

    def detect_and_close_loop(self, kf):
        if self.voc is None or not kf.bow:
            return None
        p = self.p
        with self.lock:
            for w in kf.bow:
                self.inv_index[w].add(kf.id)
            if self.last_loop_kf is not None and kf.id - self.last_loop_kf < p.loop_cooldown_kfs:
                return None                            # boucle recente : la carte vient d'etre corrigee
            near = set(kf.neighbors) | {kf.id}
            nb = [self.kfs[k] for k in range(max(0, kf.id - 3), kf.id)]
            min_score = min([self._bow_score(kf, n) for n in nb] or [1.0])
            shared = defaultdict(int)
            for w in kf.bow:
                for k in self.inv_index[w]:
                    if k not in near and kf.t - self.kfs[k].t > p.loop_min_age:
                        shared[k] += 1
            if not shared:
                self.loop_groups = []
                return None
            max_shared = max(shared.values())
            scored = [(self._bow_score(kf, self.kfs[k]), k) for k, c in shared.items() if c >= 0.8 * max_shared]
            thr = max(p.loop_min_score, 0.75 * min_score)
            cands = sorted([sk for sk in scored if sk[0] >= thr], reverse=True)[:3]
            # coherence : un candidat doit prolonger un groupe deja vu a l'image-cle precedente
            new_groups, accepted = [], []
            for score, c in cands:
                group = {c} | set(self.kfs[c].neighbors)
                count = 0
                for g, n in self.loop_groups:
                    if g & group:
                        count = max(count, n + 1)
                new_groups.append((group, count))
                if count + 1 >= p.loop_consistency:
                    accepted.append((score, c))
            self.loop_groups = new_groups
        for score, c in accepted:
            T = self._verify_loop(kf, self.kfs[c])
            if T is not None:
                self.stats['loops'] += 1
                self.log(f'boucle detectee : image-cle {kf.id} <-> {c} (score {score:.3f}), correction...')
                self._close_loop(kf, self.kfs[c], T)
                self.loop_groups = []
                self.last_loop_kf = kf.id
                return c
            self.stats['loop_rejected'] += 1
        return None

    def _pnp(self, X3, px, min_inliers, guess=None):
        if len(X3) < 4:
            return None, None
        if guess is None:
            ok, rvec, tvec, inl = cv2.solvePnPRansac(X3, px, self.K, None, iterationsCount=300, reprojectionError=3.0,
                                                     confidence=0.999, flags=cv2.SOLVEPNP_AP3P)
        else:
            rv0, _ = cv2.Rodrigues(guess[:3, :3])
            ok, rvec, tvec, inl = cv2.solvePnPRansac(X3, px, self.K, None, rv0, guess[:3, 3].reshape(3, 1).copy(),
                                                     useExtrinsicGuess=True, iterationsCount=100,
                                                     reprojectionError=3.0, confidence=0.999,
                                                     flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok or inl is None or len(inl) < min_inliers:
            return None, None
        inl = inl.ravel()
        rvec, tvec = cv2.solvePnPRefineLM(X3[inl], px[inl], self.K, None, rvec, tvec)
        return make_T(cv2.Rodrigues(rvec)[0], tvec.ravel()), inl

    def _verify_loop(self, kf, cand):
        """Verification geometrique (cf. ORB-SLAM3 : solveur sur appariements BoW puis recherche guidee) :
        1) appariement ORB kf <-> cand, PnP RANSAC des points 3D de cand -> kf (>= loop_min_pnp_inliers) ;
        2) projection de la carte locale de cand dans kf avec cette pose, appariement guide, PnP raffine
           (>= loop_min_inliers). -> T_cand_kf (pose de kf dans cand) ou None."""
        p = self.p
        dbg = os.environ.get('SLAM_DEBUG')
        bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        m = bf.knnMatch(kf.desc, cand.desc, k=2)
        pairs = np.array([(a.queryIdx, a.trainIdx) for a, b in (x for x in m if len(x) == 2)
                          if a.distance < p.match_max_hamming and a.distance < 0.8 * b.distance], int).reshape(-1, 2)
        i_k, i_c = pairs[:, 0], pairs[:, 1]
        a = cand.has_depth[i_c]
        T_kc, inl = self._pnp(cand.X[i_c[a]].astype(np.float64), kf.kps[i_k[a]].astype(np.float64),
                              p.loop_min_pnp_inliers)
        if T_kc is None:
            if dbg:
                self.log(f'loop {kf.id}->{cand.id}: paires {len(pairs)} ({int(a.sum())} 3D), PnP echoue')
            return None
        # carte locale de cand, exprimee dans le repere map courant
        with self.lock:
            local = [cand] + [self.kfs[k] for k in sorted(cand.neighbors, key=cand.neighbors.get, reverse=True)[:5]]
            lm_ids = sorted({int(lid_) for k in local for lid_ in k.lm if lid_ >= 0 and int(lid_) in self.landmarks})
            if not lm_ids:
                return None
            X = np.array([self.landmarks[i].X for i in lm_ids])
            D = np.array([self.landmarks[i].desc for i in lm_ids])
        T_kf_map = T_kc @ inv_T(cand.T_map_cam)        # kf vu depuis la carte de cand
        g = self._guided_match(kf, lm_ids, X, D, T_kf_map, 10.0)
        T2, inl2 = self._pnp(X[g[:, 0]].astype(np.float64), kf.kps[g[:, 1]].astype(np.float64),
                             p.loop_min_inliers, guess=T_kf_map) if len(g) else (None, None)
        n_ok = n_near = 0
        if T2 is not None:
            # raffinement stereo (pose seule, residu u_droite) sur les appariements guides
            Xg = X[g[:, 0]]
            fk = g[:, 1]
            meas = np.column_stack([kf.kps[fk], kf.u_right[fk]]).astype(np.float64)
            sig = p.ba_pixel_sigma * p.scale_factor ** kf.octave[fk]
            T2, chi2, info = refine_pose_stereo(T2, Xg, meas, self.K, self.baseline, sig, 15)
            ok = chi2 < np.where(np.isfinite(meas[:, 2]), CHI2_STEREO, CHI2_MONO)
            inl2 = np.where(ok)[0]
            z = (Xg[inl2] @ T2[:3, :3].T + T2[:3, 3])[:, 2]
            n_ok, n_near = len(inl2), int(np.sum(z < p.loop_near_depth))
        if dbg:
            self.log(f'loop {kf.id}->{cand.id}: paires {len(pairs)}, PnP {len(inl)}, guide {len(g)} -> {n_ok} '
                     f'(proches {n_near})')
        if T2 is None or n_ok < p.loop_min_inliers or n_near < p.loop_min_near_inliers:
            return None
        d = T2 @ inv_T(T_kf_map)
        if np.linalg.norm(d[:3, 3]) > 1.0 or _rot_deg(d[:3, :3]) > 5.0:
            return None
        self._loop_pairs = [(int(f), lm_ids[i]) for i, f in g[inl2]]
        # racine de l'information de l'arete : covariance de la pose (perturbation [rho, phi] de T_kf_map,
        # = perturbation de l'arete T_cand_kf au 1er ordre) gonflee + plancher
        C = p.loop_cov_scale * np.linalg.inv(info + 1e-9 * np.eye(6))
        C += np.diag([p.loop_sigma_t_floor ** 2] * 3 + [np.radians(p.loop_sigma_r_floor_deg) ** 2] * 3)
        self._loop_sqrt_info = np.linalg.cholesky(np.linalg.inv(C)).T
        return inv_T(cand.T_map_cam) @ inv_T(T2)       # T_cand_kf

    def _close_loop(self, kf, cand, T_cand_kf):
        with self.lock:
            n = len(self.kfs)
            old = np.array([k.T_map_cam for k in self.kfs])
            edges = []
            for k in range(1, n):
                Z = inv_T(old[k - 1]) @ old[k]
                edges.append((k - 1, k, Z, 0.02 + 0.01 * np.linalg.norm(Z[:3, 3]), np.radians(0.2)))
            for k in self.kfs:
                for j, c in k.neighbors.items():
                    if j > k.id + 1 and c >= 100:
                        Z = inv_T(old[k.id]) @ old[j]
                        edges.append((k.id, j, Z, 0.02 + 0.01 * np.linalg.norm(Z[:3, 3]), np.radians(0.2)))
            self.loop_edges.append((cand.id, kf.id, T_cand_kf, self._loop_sqrt_info))
            for i, j, Z, L in self.loop_edges:
                edges.append((i, j, Z, L))
        t0 = time.perf_counter()
        new, _ = pose_graph_optimize(old, edges, fixed=(0,))
        with self.lock:
            for k, T in zip(self.kfs[:n], new):
                k.T_map_cam = T
            # images-cles ajoutees pendant l'optimisation : meme correction que la derniere optimisee
            corr_last = new[-1] @ inv_T(old[-1])
            for k in self.kfs[n:]:
                k.T_map_cam = corr_last @ k.T_map_cam
            # points de carte : corriges avec leur image-cle de reference
            for lm in self.landmarks.values():
                r = lm.ref_kf
                if r < n:
                    C = new[r] @ inv_T(old[r])
                    lm.X = C[:3, :3] @ lm.X + C[:3, 3]
            # fusion des points vus des deux cotes de la boucle
            fused = 0
            for f_k, lc in self._loop_pairs:
                lk = int(kf.lm[f_k])
                if lk < 0 and lc in self.landmarks and kf.id not in self.landmarks[lc].obs:
                    kf.lm[f_k] = lc                   # point de l'autre cote de la boucle vu par kf
                    self.landmarks[lc].obs[kf.id] = int(f_k)
                    fused += 1
                elif lk >= 0 and lc >= 0 and lk != lc and lk in self.landmarks and lc in self.landmarks:
                    keep, drop = self.landmarks[lc], self.landmarks.pop(lk)
                    for k, f in drop.obs.items():
                        if k not in keep.obs:
                            keep.obs[k] = f
                            self.kfs[k].lm[f] = lc
                        else:
                            self.kfs[k].lm[f] = -1
                    fused += 1
            kf.neighbors[cand.id] = cand.neighbors[kf.id] = max(fused, 15)
            self.map_version += 1
        self.log(f'graphe de poses : {n} images-cles, {len(edges)} aretes, {1000 * (time.perf_counter() - t0):.0f} ms ;'
                 f' correction de la derniere pose {np.linalg.norm(corr_last[:3, 3]):.2f} m,'
                 f' {_rot_deg(corr_last[:3, :3]):.2f} deg ; {fused} points fusionnes')

    # ------------------------------------------------------------------ export
    def trajectory(self):
        with self.lock:
            return [(k.t, k.T_map_cam @ inv_T(self.T_base_cam)) for k in self.kfs]

    def snapshot_clouds(self):
        with self.lock:
            return [(k.T_map_cam.copy(), k.cloud, k.cloud_rgb) for k in self.kfs if k.cloud is not None]

    def save(self, path):
        with self.lock:
            np.savez_compressed(
                path,
                kf_t=np.array([k.t for k in self.kfs]),
                kf_T_map_cam=np.array([k.T_map_cam for k in self.kfs]),
                kf_T_odom_cam=np.array([k.T_odom_cam for k in self.kfs]),
                lm_X=np.array([lid_.X for lid_ in self.landmarks.values()]).reshape(-1, 3),
                lm_desc=np.array([lid_.desc for lid_ in self.landmarks.values()]).reshape(-1, 32),
                loops=np.array([(i, j) for i, j, *_ in self.loop_edges]).reshape(-1, 2),
                K=self.K, baseline=self.baseline)
