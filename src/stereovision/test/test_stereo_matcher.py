"""Tests de stereovision.stereo_matcher sur des paires synthetiques (geometrie exacte connue)."""
import cv2
import numpy as np
import pytest

from stereovision.calibration import StereoCalibration, make_K
from stereovision.stereo_matcher import StereoMatcher, StereoParams, colorize

W, H, F, B = 640, 360, 320.0, 0.20
FB = F * B


def _calib():
    K = make_K(F, F, W / 2, H / 2)
    return StereoCalibration(W, H, K, np.zeros(5), K, np.zeros(5), np.eye(3), [-B, 0, 0])


def _texture(seed=0, w=W + 200, h=H):
    rng = np.random.default_rng(seed)
    t = rng.integers(0, 255, (h // 4, w // 4)).astype(np.uint8)
    t = cv2.resize(t, (w, h), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(t, (3, 3), 0)


def _fronto_parallel_pair(disparity_px):
    """Plan fronto-parallele : l'image droite = image gauche decalee de d px vers la gauche."""
    tex = _texture()
    left = tex[:, 100:100 + W]                       # left(x) = tex(100 + x)
    # un point vu en x a gauche est vu en x - d a droite : right(x) = left(x + d) = tex(100 + x + d)
    right = cv2.warpAffine(tex, np.float32([[1, 0, -(100 + disparity_px)], [0, 1, 0]]), (W, H),
                           flags=cv2.INTER_CUBIC)
    return left.copy(), right


@pytest.mark.parametrize('d', [8.0, 20.0, 33.5, 51.25])
def test_constant_disparity_and_depth(d):
    m = StereoMatcher(_calib(), StereoParams(num_disparities=64, min_depth=0.5, max_depth=100.0))
    left, right = _fronto_parallel_pair(d)
    disp, depth, _ = m.process(left, right)
    roi = disp[40:-40, 120:-40]                      # hors bords (zone non vue a gauche)
    assert np.isfinite(roi).mean() > 0.9
    assert np.nanmedian(roi) == pytest.approx(d, abs=0.25)
    assert np.nanmedian(depth[40:-40, 120:-40]) == pytest.approx(FB / d, rel=0.02)


def test_invalid_regions_are_nan():
    m = StereoMatcher(_calib(), StereoParams(num_disparities=64, min_depth=0.5, max_depth=100.0))
    left, right = _fronto_parallel_pair(20.0)
    left[:100, :] = 128                               # zone sans texture (ciel)
    right[:100, :] = 128
    disp, _, _ = m.process(left, right)
    assert np.isfinite(disp[10:90, 100:-20]).mean() < 0.2


def test_depth_range_filter():
    m = StereoMatcher(_calib(), StereoParams(num_disparities=64, min_depth=0.5, max_depth=2.0))
    left, right = _fronto_parallel_pair(20.0)        # Z = 64/20 = 3.2 m > 2 m -> invalide
    disp, _, _ = m.process(left, right)
    assert np.isfinite(disp).mean() < 0.01


def test_point_cloud_geometry():
    c = _calib()
    m = StereoMatcher(c)
    depth = np.full((H, W), np.nan, np.float32)
    depth[100, 200] = 5.0
    depth[300, 500] = 10.0
    pts, _ = m.point_cloud(depth, step=1)
    assert len(pts) == 2
    p = pts[np.argmin(pts[:, 2])]
    assert p == pytest.approx([(200 - W / 2) * 5 / F, (100 - H / 2) * 5 / F, 5.0])


def test_downscale_keeps_full_resolution_units():
    m = StereoMatcher(_calib(), StereoParams(downscale=2, num_disparities=64, min_depth=0.5, max_depth=100.0))
    left, right = _fronto_parallel_pair(30.0)
    disp, _, _ = m.process(left, right)
    assert disp.shape == (H, W)
    assert np.nanmedian(disp[40:-40, 120:-40]) == pytest.approx(30.0, abs=0.75)


def test_colorize_marks_invalid_black():
    v = np.array([[1.0, np.nan]], np.float32)
    img = colorize(v, 0.0, 2.0)
    assert img.shape == (1, 2, 3) and not img[0, 1].any() and img[0, 0].any()
