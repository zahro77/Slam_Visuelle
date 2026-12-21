"""Verification stereo ponctuelle (sans ROS) : correlation NCC le long de l'epipolaire (images rectifiees).

Rejette les points dont la disparite (SGBM) n'est pas confirmee, ou ambigue : texture periodique (facades a
fenetres) ou SGBM se trompe d'une periode. Utilisee par l'odometrie visuelle et le SLAM."""
import cv2
import numpy as np


def stereo_verify(left, right, px, disp, window=11, max_disparity=128, min_ncc=0.8, peak_margin=0.1,
                  max_disp_error=1.0, return_disparity=False):
    """left/right : images rectifiees en niveaux de gris ; px (N, 2) ; disp (N,) disparite attendue (px).
    -> masque (N,) [, disparite NCC sous-pixel (N,), NaN si rejetee]."""
    h, w = left.shape[:2]
    r = window // 2
    ok = np.zeros(len(px), bool)
    d_out = np.full(len(px), np.nan)
    for i, ((u, v), d) in enumerate(zip(px, disp)):
        ui, vi = int(round(u)), int(round(v))
        if vi - r < 0 or vi + r >= h or ui - r < 0 or ui + r >= w:
            continue
        lo = max(0, ui - max_disparity - r)
        if ui + r + 1 - lo < 2 * r + 2:
            continue
        tpl = left[vi - r:vi + r + 1, ui - r:ui + r + 1]
        strip = right[vi - r:vi + r + 1, lo:ui + r + 1]
        sc = cv2.matchTemplate(strip, tpl, cv2.TM_CCOEFF_NORMED).ravel()   # sc[j] <-> disparite ui - lo - j - r
        j = int(np.argmax(sc))
        s1 = sc[j]
        if not np.isfinite(s1) or s1 < min_ncc:
            continue
        d_best = ui - lo - j - r                                           # centre de la fenetre
        if 0 < j < len(sc) - 1:                                            # sous-pixel (parabole)
            den = sc[j - 1] - 2 * s1 + sc[j + 1]
            if den < 0:
                d_best -= 0.5 * (sc[j - 1] - sc[j + 1]) / den
        far = np.abs(np.arange(len(sc)) - j) > 2
        s2 = sc[far].max() if far.any() else -1.0
        if s2 < s1 - peak_margin and abs(d_best - d) <= max_disp_error:
            ok[i] = True
            d_out[i] = d_best + (u - ui)                                   # disparite au point sous-pixel
    return (ok, d_out) if return_disparity else ok
