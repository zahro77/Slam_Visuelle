"""
Odometrie visuelle stereo (sans IMU) : suivi KLT + PnP RANSAC par images-cles.  Module sans ROS.

Principe
  * Image-cle : points d'interet (GFTT, repartis sur une grille) dont la profondeur stereo est
    fiable -> points 3D dans le repere camera de l'image-cle.
  * Chaque nouvelle image : suivi KLT pyramidal depuis l'image precedente (position initiale =
    projection des points 3D avec la pose predite a vitesse constante -> robuste a haute vitesse),
    controle aller-retour, puis PnP RANSAC (3D de l'image-cle -> 2D courants) affine par
    Levenberg-Marquardt sur les inliers. La pose est donc mesuree par rapport a l'image-cle (pas
    d'accumulation image par image entre deux images-cles).
  * Nouvelle image-cle quand il reste trop peu de points, ou apres trop de deplacement / rotation.
  * Covariance de la pose : (J^T J)^-1 sigma^2 avec J la jacobienne analytique des reprojections.
  * Echec (trop peu d'inliers, mouvement incoherent) : la pose suit la prediction a vitesse
    constante, l'image courante devient image-cle, et le resultat est marque invalide.

Reperes : camera optique (x droite, y bas, z avant). "Monde VO" = repere camera de la 1re image.
Covariances 6x6 en (rho, phi) perturbation a droite (voir lie.py).
"""
from dataclasses import dataclass

import cv2
import numpy as np

from stereovision.lie import adjoint, inv_T, make_T, so3_exp, so3_log
from stereovision.stereo_check import stereo_verify


@dataclass
class VOParams:
    max_features: int = 800            # points par image-cle (repartis sur la grille)
    grid_cols: int = 8
    grid_rows: int = 6
    gftt_quality: float = 0.005
    gftt_min_distance: int = 10
    oversample: int = 3                # candidats detectes par place disponible (avant verification)
    min_eigen: float = 5e-4            # plancher absolu de "coin" (valeur propre min) : rejette bords et asphalte lisse
    stereo_check: bool = True          # verification NCC de chaque point le long de l'epipolaire (image droite)
    stereo_window: int = 11
    stereo_max_disparity: int = 128
    stereo_min_ncc: float = 0.8
    stereo_peak_margin: float = 0.1    # 2e pic distinct a moins de cette marge du 1er -> ambigu (texture periodique)
    stereo_max_disp_error: float = 1.0  # px : ecart max entre pic NCC et disparite SGBM
    klt_window: int = 21
    klt_levels: int = 4
    fb_max_error: float = 1.0          # px, controle aller-retour du suivi
    min_depth: float = 0.8
    max_depth: float = 80.0            # points verifies par NCC : les lointains contraignent la rotation
    depth_edge_ratio: float = 0.05     # rejet pres des bords de profondeur (variation 3x3 > 5 %)
    ransac_reproj_px: float = 1.5
    pnp_method: str = 'ap3p'           # solveur minimal du RANSAC : ap3p | epnp | sqpnp | iterative
    klt_use_prediction: bool = True    # position initiale du KLT = projection avec la pose predite
    ransac_iterations: int = 150
    min_inliers: int = 25
    kf_min_tracked: int = 80          # nouvelle image-cle sous ce nombre d'inliers...
    kf_min_tracked_ratio: float = 0.4  # ... ou sous cette fraction des points de depart
    kf_max_translation: float = 3.0    # m depuis l'image-cle
    kf_max_rotation_deg: float = 10.0
    max_speed: float = 60.0            # m/s : au-dela, mesure rejetee
    max_rotation_rate_deg: float = 150.0
    pixel_sigma: float = 1.0           # bruit de reprojection minimal pour la covariance (px)
    cov_scale: float = 2.0             # gonflage (erreurs de profondeur non modelisees)


@dataclass
class VOResult:
    ok: bool                 # pose mesuree par la vision (sinon : prediction a vitesse constante)
    T_w_c: np.ndarray        # pose de la camera courante dans le monde VO
    T_rel: np.ndarray        # mouvement depuis l'image precedente (T_prev_cur)
    cov_rel: np.ndarray      # 6x6 covariance de T_rel (None si invalide)
    dt: float
    n_tracked: int = 0
    n_inliers: int = 0
    rms_px: float = 0.0
    keyframe: bool = False
    status: str = ''


class VisualOdometry:

    def __init__(self, K, width, height, params=None, baseline=None):
        self.K = np.asarray(K, float)
        self.baseline = baseline           # m ; requis pour la verification stereo (image droite)
        self.fx, self.fy, self.cx, self.cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        self.w, self.h = int(width), int(height)
        self.p = params or VOParams()
        self.lk = dict(winSize=(self.p.klt_window, self.p.klt_window), maxLevel=self.p.klt_levels,
                       criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        self.reset()

    def reset(self):
        self.T_w_cur = np.eye(4)
        self.kf_img = None
        self.kf_pts3 = None
        self.kf_n0 = 0
        self.T_w_kf = np.eye(4)
        self.T_kf_prev = np.eye(4)
        self.cov_prev = np.zeros((6, 6))
        self.track_ids = None
        self.track_px = None
        self.prev_img = None
        self.prev_t = None
        self.last_rel = None              # (T_rel, dt) pour la prediction
        self.n_frames = self.n_fail = self.n_keyframes = 0

    # ------------------------------------------------------------------ outils
    def _project(self, Xc):
        z = Xc[:, 2]
        return np.stack([self.fx * Xc[:, 0] / z + self.cx, self.fy * Xc[:, 1] / z + self.cy], axis=1)

    def _predict_rel(self, dt):
        if self.last_rel is None:
            return np.eye(4)
        T, dt0 = self.last_rel
        s = dt / dt0 if dt0 > 0 else 1.0
        return make_T(so3_exp(so3_log(T[:3, :3]) * s), T[:3, 3] * s)

    def _valid_depth_mask(self, depth):
        d = np.nan_to_num(depth, nan=0.0).astype(np.float32)
        big = np.where(d > 0, d, 1e6).astype(np.float32)
        k = np.ones((3, 3), np.uint8)
        dmax = cv2.dilate(d, k)
        dmin = cv2.erode(big, k)
        return ((d > self.p.min_depth) & (d < self.p.max_depth)
                & ((dmax - dmin) < self.p.depth_edge_ratio * d + 0.05))

    def _backproject(self, px, depth):
        u = np.round(px[:, 0]).astype(int).clip(0, self.w - 1)
        v = np.round(px[:, 1]).astype(int).clip(0, self.h - 1)
        z = depth[v, u]
        X = np.stack([(px[:, 0] - self.cx) * z / self.fx, (px[:, 1] - self.cy) * z / self.fy, z], axis=1)
        return X, u, v

    def stereo_verify(self, left, right, px, disp):
        """Verification NCC le long de l'epipolaire (voir stereo_check.stereo_verify)."""
        p = self.p
        return stereo_verify(left, right, px, disp, p.stereo_window, p.stereo_max_disparity, p.stereo_min_ncc,
                             p.stereo_peak_margin, p.stereo_max_disp_error)

    def _new_keyframe(self, gray, depth, keep_px=None, right=None):
        valid = self._valid_depth_mask(depth)
        if self.p.min_eigen > 0:                       # bords, asphalte lisse : le KLT y glisse
            valid &= cv2.cornerMinEigenVal(gray, 5, 3) > self.p.min_eigen
        check = right is not None and self.p.stereo_check

        def verified(pts):
            X, u, v = self._backproject(pts, depth)
            ok = np.isfinite(X).all(axis=1) & valid[v, u]
            if check and ok.any():
                idx = np.where(ok)[0]
                ok[idx] = self.stereo_verify(gray, right, pts[idx], self.fx * self.baseline / X[idx, 2])
            return X, ok

        pts = np.zeros((0, 2), np.float32)
        X = np.zeros((0, 3))
        if keep_px is not None and len(keep_px):
            Xk, ok = verified(keep_px.astype(np.float32))
            pts, X = keep_px[ok].astype(np.float32), Xk[ok]
        mask = valid.astype(np.uint8) * 255
        for x, y in pts:
            cv2.circle(mask, (int(x), int(y)), self.p.gftt_min_distance, 0, -1)
        per_cell = max(1, self.p.max_features // (self.p.grid_cols * self.p.grid_rows))
        cw, ch = self.w // self.p.grid_cols, self.h // self.p.grid_rows
        cand, cell, need = [], [], {}
        for gy in range(self.p.grid_rows):
            for gx in range(self.p.grid_cols):
                x0, y0 = gx * cw, gy * ch
                in_cell = ((pts[:, 0] >= x0) & (pts[:, 0] < x0 + cw) & (pts[:, 1] >= y0) & (pts[:, 1] < y0 + ch)).sum()
                n = per_cell - int(in_cell)
                if n <= 0:
                    continue
                # sur-echantillonnage : une partie des candidats sera rejetee par la verification stereo
                c = cv2.goodFeaturesToTrack(gray[y0:y0 + ch, x0:x0 + cw], maxCorners=n * self.p.oversample,
                                            qualityLevel=self.p.gftt_quality,
                                            minDistance=self.p.gftt_min_distance,
                                            mask=mask[y0:y0 + ch, x0:x0 + cw], blockSize=5)
                if c is not None:
                    cand.append(c.reshape(-1, 2) + np.array([x0, y0], np.float32))
                    cell += [len(need)] * len(c)
                    need[len(need)] = n
        if cand:
            cand = np.vstack(cand).astype(np.float32)
            cell = np.array(cell)
            Xc, ok = verified(cand)
            keep = np.zeros(len(cand), bool)
            for k, n in need.items():                  # GFTT trie par qualite : on garde les n meilleurs verifies
                idx = np.where(ok & (cell == k))[0][:n]
                keep[idx] = True
            pts = np.vstack([pts, cand[keep]])
            X = np.vstack([X, Xc[keep]])
        self.kf_img = gray
        self.kf_pts3 = X
        self.track_px = pts
        self.track_ids = np.arange(len(self.kf_pts3))
        self.kf_n0 = len(self.kf_pts3)
        self.T_w_kf = self.T_w_cur.copy()
        self.T_kf_prev = np.eye(4)
        self.cov_prev = np.zeros((6, 6))
        self.n_keyframes += 1

    def _covariance(self, P_kf, px, T_cur_kf):
        """RMS de reprojection et covariance 6x6 de T_kf_cur (perturbation a droite, repere courant)."""
        Xc = P_kf @ T_cur_kf[:3, :3].T + T_cur_kf[:3, 3]
        res = px - self._project(Xc)
        rms = float(np.sqrt(np.mean(np.sum(res ** 2, axis=1))))
        sigma = max(rms, self.p.pixel_sigma)
        x, y, z = Xc[:, 0], Xc[:, 1], Xc[:, 2]
        n = len(Xc)
        Jp = np.zeros((n, 2, 3))
        Jp[:, 0, 0] = self.fx / z
        Jp[:, 0, 2] = -self.fx * x / z ** 2
        Jp[:, 1, 1] = self.fy / z
        Jp[:, 1, 2] = -self.fy * y / z ** 2
        Jx = np.zeros((n, 3, 6))
        Jx[:, :, :3] = -np.eye(3)
        Jx[:, 0, 4], Jx[:, 0, 5] = z, -y           # skew(Xc) : d(Xc)/d(phi)
        Jx[:, 1, 3], Jx[:, 1, 5] = -z, x
        Jx[:, 2, 3], Jx[:, 2, 4] = y, -x
        J = (Jp @ Jx).reshape(-1, 6)
        H = J.T @ J / sigma ** 2
        cov = np.linalg.inv(H + 1e-9 * np.eye(6))
        return rms, cov

    # ------------------------------------------------------------------ boucle principale
    def process(self, t, gray, depth, right=None):
        """Image gauche rectifiee (niveaux de gris) + profondeur (m, NaN invalide) [+ image droite rectifiee,
        pour verifier la profondeur des points] -> VOResult."""
        self.n_frames += 1
        if self.baseline is None:
            right = None
        if self.kf_img is None:
            self._new_keyframe(gray, depth, right=right)
            self.prev_img, self.prev_t = gray, t
            return VOResult(True, self.T_w_cur.copy(), np.eye(4), None, 0.0, keyframe=True, status='init')
        dt = t - self.prev_t
        if dt <= 0:
            return None
        T_pred_rel = self._predict_rel(dt)
        T_kf_pred = self.T_kf_prev @ T_pred_rel
        T_cur_kf_pred = inv_T(T_kf_pred)
        status = ''
        n_tracked = n_inl = 0
        rms = 0.0
        try:
            if self.track_ids is None or len(self.track_ids) < self.p.min_inliers:
                raise _Fail('trop peu de points suivis')
            P3 = self.kf_pts3[self.track_ids]
            Xp = P3 @ T_cur_kf_pred[:3, :3].T + T_cur_kf_pred[:3, 3]
            guess = self.track_px.copy()
            front = Xp[:, 2] > 0.3
            guess[front] = self._project(Xp[front]).astype(np.float32)
            p0 = self.track_px.reshape(-1, 1, 2).astype(np.float32)
            if self.p.klt_use_prediction:
                p1, st1, _ = cv2.calcOpticalFlowPyrLK(self.prev_img, gray, p0, guess.reshape(-1, 1, 2).copy(),
                                                      flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **self.lk)
            else:
                p1, st1, _ = cv2.calcOpticalFlowPyrLK(self.prev_img, gray, p0, None, **self.lk)
            # retour SANS position initiale : un controle aller-retour seede avec la reponse ne prouve rien
            p0b, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_img, p1, None, **self.lk)
            p1, p0b = p1.reshape(-1, 2), p0b.reshape(-1, 2)
            good = ((st1.ravel() == 1) & (st2.ravel() == 1)
                    & (np.linalg.norm(p0b - self.track_px, axis=1) < self.p.fb_max_error)
                    & (p1[:, 0] >= 0) & (p1[:, 0] < self.w) & (p1[:, 1] >= 0) & (p1[:, 1] < self.h))
            ids, px = self.track_ids[good], p1[good]
            n_tracked = len(ids)
            if n_tracked < self.p.min_inliers:
                raise _Fail(f'suivi perdu ({n_tracked} points)')
            ok, rvec, tvec, inl = cv2.solvePnPRansac(
                self.kf_pts3[ids].astype(np.float64), px.astype(np.float64), self.K, None,
                iterationsCount=self.p.ransac_iterations, reprojectionError=self.p.ransac_reproj_px,
                confidence=0.999, flags=_PNP_FLAGS[self.p.pnp_method])
            if not ok or inl is None or len(inl) < self.p.min_inliers:
                raise _Fail(f'PnP : {0 if inl is None else len(inl)} inliers')
            inl = inl.ravel()
            rvec, tvec = cv2.solvePnPRefineLM(self.kf_pts3[ids[inl]], px[inl], self.K, None, rvec, tvec)
            T_cur_kf = make_T(cv2.Rodrigues(rvec)[0], tvec.ravel())
            T_kf_cur = inv_T(T_cur_kf)
            n_inl = len(inl)
            rms, cov_kf_cur = self._covariance(self.kf_pts3[ids[inl]], px[inl], T_cur_kf)
            T_rel = inv_T(self.T_kf_prev) @ T_kf_cur
            speed = np.linalg.norm(T_rel[:3, 3]) / dt
            rot_rate = np.degrees(np.linalg.norm(so3_log(T_rel[:3, :3]))) / dt
            if speed > self.p.max_speed or rot_rate > self.p.max_rotation_rate_deg:
                raise _Fail(f'mouvement incoherent ({speed:.1f} m/s, {rot_rate:.0f} deg/s)')
        except _Fail as e:
            return self._fail(t, gray, depth, dt, T_pred_rel, str(e), n_tracked, right)

        cov_rel = (cov_kf_cur + self.cov_prev) * self.p.cov_scale
        self.T_w_cur = self.T_w_kf @ T_kf_cur
        self.T_kf_prev, self.cov_prev = T_kf_cur, cov_kf_cur
        self.track_ids, self.track_px = ids[inl], px[inl]
        self.prev_img, self.prev_t = gray, t
        self.last_rel = (T_rel, dt)
        kf_rot = np.degrees(np.linalg.norm(so3_log(T_kf_cur[:3, :3])))
        new_kf = (n_inl < self.p.kf_min_tracked or n_inl < self.p.kf_min_tracked_ratio * self.kf_n0
                  or np.linalg.norm(T_kf_cur[:3, 3]) > self.p.kf_max_translation
                  or kf_rot > self.p.kf_max_rotation_deg)
        if new_kf:
            self._new_keyframe(gray, depth, keep_px=self.track_px, right=right)
        return VOResult(True, self.T_w_cur.copy(), T_rel, cov_rel, dt, n_tracked, n_inl, rms, new_kf, status)

    def _fail(self, t, gray, depth, dt, T_pred_rel, why, n_tracked, right=None):
        self.n_fail += 1
        self.T_w_cur = self.T_w_cur @ T_pred_rel
        self.prev_img, self.prev_t = gray, t
        self._new_keyframe(gray, depth, right=right)
        return VOResult(False, self.T_w_cur.copy(), T_pred_rel, None, dt, n_tracked, 0, 0.0, True, why)


_PNP_FLAGS = {'ap3p': cv2.SOLVEPNP_AP3P, 'epnp': cv2.SOLVEPNP_EPNP,
              'sqpnp': getattr(cv2, 'SOLVEPNP_SQPNP', cv2.SOLVEPNP_EPNP), 'iterative': cv2.SOLVEPNP_ITERATIVE}


class _Fail(Exception):
    pass


def rel_cov_to_body(cov_c, T_b_c):
    """Covariance (rho, phi) d'un mouvement relatif camera -> meme mouvement exprime en repere corps."""
    A = adjoint(T_b_c)
    return A @ cov_c @ A.T
