"""
Appariement stereo : disparite (SGBM + controle gauche-droite + filtre WLS), profondeur, nuage de points.
Module sans ROS (testable hors simulation).

Geometrie (images rectifiees) :  Z = f.B / d      X = (u - cx) Z / fx      Y = (v - cy) Z / fy
Erreur de profondeur pour une erreur de disparite dd : dZ = Z^2 / (f.B) . dd
(f.B = 102.4 px.m sur le SUV : 1 m d'erreur a 20 m pour 0.25 px).

Pixels invalides (pas de texture, occultation, ciel, hors plage) : NaN dans la disparite et la profondeur.
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class StereoParams:
    downscale: int = 1                 # 1 : pleine resolution ; 2 : moitie (4x plus rapide)
    num_disparities: int = 128         # a pleine resolution (multiple de 16) -> profondeur min f.B/128
    block_size: int = 5
    uniqueness_ratio: int = 10
    speckle_window_size: int = 100
    speckle_range: int = 2
    disp12_max_diff: int = 1
    pre_filter_cap: int = 63
    mode: str = '3way'                 # 'sgbm' | 'hh' | '3way' (le plus rapide) | 'hh4'
    # Filtre WLS : joli pour l'affichage mais il "aplatit" les surfaces inclinees (route : biais de
    # 15 % mesure avec lambda=8000, 0.9 % avec 500). Desactive par defaut : la mesure brute SGBM +
    # controle gauche-droite donne la route a +-1 % (hauteur camera retrouvee de 2 a 37 m).
    use_wls: bool = False
    wls_lambda: float = 500.0
    wls_sigma: float = 1.5
    wls_min_confidence: float = 0.5    # 0..1 : sous ce seuil (confiance WLS) -> invalide
    # controle gauche-droite EXTERNE (2e passe SGBM) : inutile en pratique, SGBM en fait deja un
    # (disp12_max_diff) -> meme precision mesuree, 2x plus rapide (38 ms au lieu de 69 ms).
    lr_check: bool = False
    lr_max_diff: float = 1.0           # px
    min_depth: float = 0.8
    max_depth: float = 80.0            # la VO verifie et exploite les points lointains (rotation)


_MODES = {'sgbm': cv2.STEREO_SGBM_MODE_SGBM, 'hh': cv2.STEREO_SGBM_MODE_HH,
          '3way': cv2.STEREO_SGBM_MODE_SGBM_3WAY, 'hh4': cv2.STEREO_SGBM_MODE_HH4}


class StereoMatcher:
    """Calcule disparite / profondeur / nuage pour un banc decrit par une StereoCalibration."""

    def __init__(self, calib, params=None):
        self.calib = calib
        self.p = params or StereoParams()
        s = int(self.p.downscale)
        if s not in (1, 2, 4):
            raise ValueError('downscale doit valoir 1, 2 ou 4')
        nd = max(16, int(round(self.p.num_disparities / s / 16.0)) * 16)
        bs = self.p.block_size | 1
        self.num_disp_scaled = nd
        self.left_matcher = cv2.StereoSGBM_create(
            minDisparity=0, numDisparities=nd, blockSize=bs,
            P1=8 * bs * bs, P2=32 * bs * bs,
            disp12MaxDiff=self.p.disp12_max_diff, preFilterCap=self.p.pre_filter_cap,
            uniquenessRatio=self.p.uniqueness_ratio, speckleWindowSize=self.p.speckle_window_size,
            speckleRange=self.p.speckle_range, mode=_MODES[self.p.mode])
        need_right = self.p.use_wls or self.p.lr_check
        self.right_matcher = cv2.ximgproc.createRightMatcher(self.left_matcher) if need_right else None
        self.wls = None
        if self.p.use_wls:
            self.wls = cv2.ximgproc.createDisparityWLSFilter(self.left_matcher)
            self.wls.setLambda(self.p.wls_lambda)
            self.wls.setSigmaColor(self.p.wls_sigma)
        # rectification (uniquement si les images ne le sont pas deja)
        self.maps = None
        if not calib.input_rectified:
            size = (calib.width, calib.height)
            self.maps = [cv2.initUndistortRectifyMap(K, D, Rr, P, size, cv2.CV_16SC2)
                         for K, D, Rr, P in ((calib.K1, calib.D1, calib.R1, calib.P1),
                                             (calib.K2, calib.D2, calib.R2, calib.P2))]
        self.last_confidence = None

    # ------------------------------------------------------------------ etapes
    def rectify(self, left, right):
        if self.maps is None:
            return left, right
        (m1l, m2l), (m1r, m2r) = self.maps
        return (cv2.remap(left, m1l, m2l, cv2.INTER_LINEAR), cv2.remap(right, m1r, m2r, cv2.INTER_LINEAR))

    @staticmethod
    def to_gray(img):
        if img.ndim == 2:
            return img
        return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    def compute_disparity(self, left, right):
        """Images rectifiees (gris ou RGB) pleine resolution -> disparite float32 en px PLEINE
        resolution, NaN = invalide."""
        gl, gr = self.to_gray(left), self.to_gray(right)
        s = int(self.p.downscale)
        if s > 1:
            gl = cv2.resize(gl, None, fx=1.0 / s, fy=1.0 / s, interpolation=cv2.INTER_AREA)
            gr = cv2.resize(gr, None, fx=1.0 / s, fy=1.0 / s, interpolation=cv2.INTER_AREA)
        dl16 = self.left_matcher.compute(gl, gr)                       # int16, disparite * 16
        invalid_raw = dl16 < 0                     # SGBM : (minDisparity-1)*16 = -16 si invalide
        if self.p.use_wls:
            dr16 = self.right_matcher.compute(gr, gl)
            filt = self.wls.filter(dl16, gl, disparity_map_right=dr16)
            conf = self.wls.getConfidenceMap() / 255.0
            self.last_confidence = conf
            disp = filt.astype(np.float32) / 16.0
            bad = (conf < self.p.wls_min_confidence) | invalid_raw | (disp <= 0)
        else:
            disp = dl16.astype(np.float32) / 16.0
            bad = invalid_raw | (disp <= 0)
            if self.p.lr_check:
                dr = -self.right_matcher.compute(gr, gl).astype(np.float32) / 16.0
                bad |= self._lr_inconsistent(disp, dr)
        disp[bad] = np.nan
        if s > 1:
            disp = cv2.resize(disp, (self.calib.width, self.calib.height),
                              interpolation=cv2.INTER_NEAREST) * s
        # plage de profondeur utile
        fb = self.calib.f_times_baseline
        d_min, d_max = fb / self.p.max_depth, fb / self.p.min_depth
        with np.errstate(invalid='ignore'):
            disp[(disp < d_min) | (disp > d_max)] = np.nan
        return disp

    def _lr_inconsistent(self, dl, dr):
        h, w = dl.shape
        xs = np.arange(w, dtype=np.float32)[None, :].repeat(h, 0)
        xr = np.round(xs - np.nan_to_num(dl, nan=0.0)).astype(np.int32)
        valid = (xr >= 0) & (xr < w)
        xr = np.clip(xr, 0, w - 1)
        dr_at = np.take_along_axis(dr, xr, axis=1)
        return ~valid | ~(np.abs(dl - dr_at) <= self.p.lr_max_diff)

    def depth_from_disparity(self, disp):
        with np.errstate(divide='ignore', invalid='ignore'):
            return (self.calib.f_times_baseline / disp).astype(np.float32)

    def point_cloud(self, depth, color=None, step=2, max_depth=None):
        """Profondeur (m) -> points (N,3) dans le repere optique gauche (+ couleurs (N,3) uint8)."""
        c = self.calib
        z = depth[::step, ::step]
        vs, us = np.mgrid[0:depth.shape[0]:step, 0:depth.shape[1]:step]
        ok = np.isfinite(z)
        if max_depth:
            ok &= z <= max_depth
        z = z[ok]
        x = (us[ok] - c.cx) * z / c.fx
        y = (vs[ok] - c.cy) * z / c.fy
        pts = np.stack([x, y, z], axis=1).astype(np.float32)
        cols = color[::step, ::step][ok] if color is not None else None
        return pts, cols

    def process(self, left_rgb, right_rgb):
        """Pipeline complet -> (disparite, profondeur, image gauche rectifiee).
        L'image droite rectifiee reste disponible dans self.last_right_rect."""
        lr, rr = self.rectify(left_rgb, right_rgb)
        self.last_right_rect = rr
        disp = self.compute_disparity(lr, rr)
        return disp, self.depth_from_disparity(disp), lr


# ---------------------------------------------------------------------------------------------
# visualisation
# ---------------------------------------------------------------------------------------------
def colorize(values, vmin, vmax, invert=False, colormap=cv2.COLORMAP_TURBO):
    """Carte float (NaN = invalide) -> image BGR (invalide = noir)."""
    v = np.nan_to_num(values, nan=vmin)
    n = np.clip((v - vmin) / max(vmax - vmin, 1e-9), 0.0, 1.0)
    if invert:
        n = 1.0 - n
    img = cv2.applyColorMap((n * 255).astype(np.uint8), colormap)
    img[~np.isfinite(values)] = 0
    return img
