"""
Images-cles et points d'interet du SLAM (sans ROS).

Comme ORB-SLAM3 en mode stereo : points ORB (pyramide, repartis sur une grille), et pour chacun une
observation stereo (u, v, u_droite) quand la profondeur est fiable. Ici la profondeur vient de SGBM puis
est re-verifiee et affinee point par point par correlation dans l'image droite (stereo_check), ce qui
elimine les fausses profondeurs des facades periodiques.

Reperes : camera optique (x droite, y bas, z avant). Poses T_map_cam (4x4).
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from stereovision.stereo_check import stereo_verify


@dataclass
class SlamParams:
    # --- points ORB
    n_features: int = 1500
    scale_factor: float = 1.2
    n_levels: int = 8
    fast_threshold: int = 12
    grid_cols: int = 8
    grid_rows: int = 6
    # --- profondeur des points
    min_depth: float = 0.8
    max_depth: float = 40.0            # points 3D (au-dela : observation monoculaire seulement)
    stereo_window: int = 11
    stereo_min_ncc: float = 0.8
    stereo_peak_margin: float = 0.1
    stereo_max_disp_error: float = 1.0
    # --- images-cles (declenchees par l'odometrie)
    kf_min_distance: float = 2.0       # m
    kf_min_angle_deg: float = 8.0
    kf_max_interval: float = 3.0       # s (meme a l'arret lent)
    # --- suivi / carte locale
    match_max_hamming: int = 50
    match_ratio: float = 0.85
    search_radius_px: float = 15.0
    local_kfs: int = 6                 # images-cles dont les points forment la carte locale
    pnp_reproj_px: float = 2.0
    min_tracked: int = 30              # en dessous : la pose de l'odometrie est conservee
    max_odom_disagreement: float = 0.5  # m (+ 5 % du deplacement) entre vision et odometrie
    # --- BA local
    ba_window: int = 10
    ba_iterations: int = 10
    ba_pixel_sigma: float = 1.0
    # facteurs odometriques dans le BA (equivalent des contraintes inertielles du BA d'ORB-SLAM3) :
    # sigma = base + proportionnel a la distance entre images-cles
    odom_factors: bool = True
    odom_sigma_t: float = 0.02         # m
    odom_sigma_t_per_m: float = 0.01   # 1 % de la distance
    odom_sigma_r_deg: float = 0.05     # gyro tres precis
    odom_sigma_r_deg_per_m: float = 0.005
    track_use_pnp_pose: bool = False   # True : la pose PnP remplace la prediction (ORB-SLAM3 visuel pur)
    # --- fermeture de boucle
    loop_min_age: float = 20.0         # s : candidats plus vieux que ca
    loop_min_score: float = 0.04
    loop_consistency: int = 2          # detections consecutives coherentes
    loop_cooldown_kfs: int = 10        # pas de nouvelle detection pendant N images-cles apres une boucle
    loop_min_inliers: int = 40         # apres recherche guidee dans la carte locale du candidat
    loop_min_pnp_inliers: int = 20     # 1re estimation sur appariements directs
    loop_near_depth: float = 20.0      # m : seuls les points proches levent l'ambiguite lacet / translation
    loop_min_near_inliers: int = 10
    loop_cov_scale: float = 4.0        # covariance de l'arete de boucle = scale * H^-1 + plancher
    loop_sigma_t_floor: float = 0.05   # m
    loop_sigma_r_floor_deg: float = 0.1
    # --- carte
    cloud_step: int = 6                # pixels
    cloud_max_depth: float = 25.0
    voxel_size: float = 0.20
    grid_resolution: float = 0.25
    grid_min_height: float = 0.3       # m au-dessus de la route (obstacles)
    grid_max_height: float = 2.5


def orb_extractor(p):
    return cv2.ORB_create(nfeatures=p.n_features * 3, scaleFactor=p.scale_factor, nlevels=p.n_levels,
                          edgeThreshold=19, patchSize=31, fastThreshold=p.fast_threshold)


def extract_orb(gray, orb, p):
    """ORB repartis sur une grille (equivalent simple du quadtree d'ORB-SLAM) -> (keypoints, desc)."""
    kps = orb.detect(gray, None)
    if not kps:
        return np.zeros((0, 2), np.float32), np.zeros((0, 32), np.uint8), np.zeros(0)
    h, w = gray.shape[:2]
    pts = np.array([k.pt for k in kps])
    resp = np.array([k.response for k in kps])
    cell = (np.minimum(pts[:, 1] * p.grid_rows // h, p.grid_rows - 1) * p.grid_cols
            + np.minimum(pts[:, 0] * p.grid_cols // w, p.grid_cols - 1)).astype(int)
    per_cell = max(1, p.n_features // (p.grid_cols * p.grid_rows))
    keep = []
    for c in np.unique(cell):
        idx = np.where(cell == c)[0]
        keep.extend(idx[np.argsort(-resp[idx])[:per_cell]])
    kps = [kps[i] for i in keep]
    kps, desc = orb.compute(gray, kps)
    if desc is None or not kps:
        return np.zeros((0, 2), np.float32), np.zeros((0, 32), np.uint8), np.zeros(0)
    return (np.array([k.pt for k in kps], np.float32), desc,
            np.array([k.octave for k in kps], np.int32))


def depth_edge_mask(depth, p, ratio=0.05):
    d = np.nan_to_num(depth, nan=0.0).astype(np.float32)
    big = np.where(d > 0, d, 1e6).astype(np.float32)
    k = np.ones((3, 3), np.uint8)
    return ((d > p.min_depth) & ((cv2.dilate(d, k) - cv2.erode(big, k)) < ratio * d + 0.05))


@dataclass
class Keyframe:
    id: int
    t: float
    T_odom_cam: np.ndarray                 # pose donnee par l'odometrie (repere de l'odometrie)
    T_map_cam: np.ndarray                  # pose estimee par le SLAM (optimisee)
    kps: np.ndarray                        # (N, 2) pixels
    desc: np.ndarray                       # (N, 32) ORB
    octave: np.ndarray
    X: np.ndarray                          # (N, 3) points dans le repere camera (NaN : pas de profondeur)
    u_right: np.ndarray                    # (N,) abscisse dans l'image droite (NaN : mono)
    lm: np.ndarray = None                  # (N,) identifiant de point de carte (-1 : aucun)
    bow: dict = None                       # sac de mots {mot: poids}
    words: np.ndarray = None               # mot de chaque point
    cloud: np.ndarray = None               # (M, 3) nuage dense sous-echantillonne (repere camera)
    cloud_rgb: np.ndarray = None           # (M, 3) uint8
    tracked_ok: bool = True                # pose affinee par la vision (sinon : odometrie seule)
    neighbors: dict = field(default_factory=dict)   # covisibilite {kf_id: nb de points communs}

    @property
    def has_depth(self):
        return np.isfinite(self.u_right)


def build_keyframe(kf_id, t, gray, right, depth, rgb, T_odom_cam, T_map_cam, K, baseline, orb, p):
    """Image-cle : ORB + profondeur verifiee (u_droite sous-pixel) + nuage dense."""
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    kps, desc, octave = extract_orb(gray, orb, p)
    n = len(kps)
    X = np.full((n, 3), np.nan)
    u_r = np.full(n, np.nan)
    if n:
        h, w = depth.shape
        ui = np.clip(np.round(kps[:, 0]).astype(int), 0, w - 1)
        vi = np.clip(np.round(kps[:, 1]).astype(int), 0, h - 1)
        z = depth[vi, ui]
        good = np.isfinite(z) & (z > p.min_depth) & (z < 1.5 * p.max_depth) & depth_edge_mask(depth, p)[vi, ui]
        idx = np.where(good)[0]
        if len(idx) and right is not None:
            ok, d_ncc = stereo_verify(gray, right, kps[idx], fx * baseline / z[idx], p.stereo_window,
                                      128, p.stereo_min_ncc, p.stereo_peak_margin, p.stereo_max_disp_error,
                                      return_disparity=True)
            idx, d = idx[ok], d_ncc[ok]
        else:
            d = fx * baseline / z[idx]
        zz = fx * baseline / d
        keep = (zz > p.min_depth) & (zz < p.max_depth)
        idx, d, zz = idx[keep], d[keep], zz[keep]
        X[idx, 0] = (kps[idx, 0] - cx) * zz / fx
        X[idx, 1] = (kps[idx, 1] - cy) * zz / fy
        X[idx, 2] = zz
        u_r[idx] = kps[idx, 0] - d
    kf = Keyframe(kf_id, t, T_odom_cam.copy(), T_map_cam.copy(), kps, desc, octave, X, u_r,
                  lm=np.full(n, -1, np.int64))
    # nuage dense (carte) : 1 pixel sur cloud_step
    s = p.cloud_step
    dd = depth[::s, ::s]
    vv, uu = np.mgrid[0:depth.shape[0]:s, 0:depth.shape[1]:s]
    m = np.isfinite(dd) & (dd > p.min_depth) & (dd < p.cloud_max_depth)
    zc = dd[m]
    kf.cloud = np.stack([(uu[m] - cx) * zc / fx, (vv[m] - cy) * zc / fy, zc], 1).astype(np.float32)
    if rgb is not None:
        kf.cloud_rgb = (rgb[::s, ::s][m] if rgb.ndim == 3 else np.repeat(rgb[::s, ::s][m][:, None], 3, 1))
    return kf
