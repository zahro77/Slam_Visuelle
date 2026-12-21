"""Tests de stereovision.visual_odometry sur une scene synthetique a mouvement exactement connu.

Scene : mur texture (plan z = D dans le repere de la 1re camera). Pour chaque pose de camera, l'image
est generee exactement par homographie et la profondeur par intersection rayon/plan.
"""
import cv2
import numpy as np
import pytest

from stereovision.lie import inv_T, make_T, so3_exp, so3_log
from stereovision.visual_odometry import VisualOdometry, VOParams, rel_cov_to_body

W, H, F = 640, 360, 320.0
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])
D = 8.0                    # distance du mur (m)
S = 100.0                  # texels par metre
TW, TH = 3200, 2000        # texture 32 m x 20 m


@pytest.fixture(scope='module')
def texture():
    rng = np.random.default_rng(1)
    t = rng.integers(0, 255, (TH // 6, TW // 6)).astype(np.uint8)
    t = cv2.resize(t, (TW, TH), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(t, (5, 5), 0)


def render(texture, T_0_k):
    """Image + profondeur vues par la camera k (pose T_0_k dans le repere camera 0)."""
    T_k_0 = inv_T(T_0_k)
    R, t = T_k_0[:3, :3], T_k_0[:3, 3]
    A = np.array([[1 / S, 0, -TW / (2 * S)], [0, 1 / S, -TH / (2 * S)], [0, 0, D]])
    Hk = K @ (R @ A + np.outer(t, [0, 0, 1]))
    img = cv2.warpPerspective(texture, Hk, (W, H), flags=cv2.INTER_LINEAR)
    n_k = R @ np.array([0, 0, 1.0])
    d_k = D + n_k @ t
    us, vs = np.meshgrid(np.arange(W), np.arange(H))
    rays = np.stack([(us - K[0, 2]) / F, (vs - K[1, 2]) / F, np.ones_like(us, float)], axis=-1)
    depth = (d_k / (rays @ n_k)).astype(np.float32)
    return img, depth


def trajectory(n, step=0.25, yaw_deg=0.4, lateral=0.02):
    """Camera avancant vers le mur (z) avec un leger lacet et un deplacement lateral."""
    poses = []
    for k in range(n):
        R = so3_exp(np.array([0.0, np.radians(yaw_deg * k), 0.0]))      # lacet camera = autour de y
        poses.append(make_T(R, np.array([lateral * k, 0.0, step * k])))
    return poses


def test_vo_recovers_known_motion(texture):
    vo = VisualOdometry(K, W, H, VOParams(min_depth=0.5, max_depth=50.0, kf_min_tracked=60))
    poses = trajectory(16)
    for k, T in enumerate(poses):
        img, depth = render(texture, T)
        r = vo.process(0.1 * k, img, depth)
        assert r.ok, r.status
        dt = np.linalg.norm(r.T_w_c[:3, 3] - T[:3, 3])
        dr = np.degrees(np.linalg.norm(so3_log(T[:3, :3].T @ r.T_w_c[:3, :3])))
        # derive cumulee (changements d'image-cle) : < 1 cm et 0.2 deg sur 3.75 m
        assert dt < 0.01 and dr < 0.2, f'image {k} : {dt * 1000:.1f} mm, {dr:.3f} deg'
    assert vo.n_fail == 0


def test_relative_motion_and_covariance(texture):
    vo = VisualOdometry(K, W, H, VOParams(min_depth=0.5, max_depth=50.0))
    poses = trajectory(3)
    res = [vo.process(0.1 * k, *render(texture, T)) for k, T in enumerate(poses)]
    r = res[2]
    T_true = inv_T(poses[1]) @ poses[2]
    assert np.allclose(r.T_rel[:3, 3], T_true[:3, 3], atol=5e-3)
    assert r.cov_rel.shape == (6, 6)
    assert np.all(np.linalg.eigvalsh(r.cov_rel) > 0)                 # definie positive
    sig = np.sqrt(np.diag(r.cov_rel))
    assert sig[2] < 0.05 and sig[5] < np.radians(0.5)                # cm et dixiemes de degre
    cb = rel_cov_to_body(r.cov_rel, make_T(np.eye(3), [1.5, 0.1, 1.0]))
    assert np.allclose(cb, cb.T) and np.all(np.linalg.eigvalsh(cb) > 0)


def test_failure_on_blank_image_then_recovery(texture):
    vo = VisualOdometry(K, W, H, VOParams(min_depth=0.5, max_depth=50.0))
    poses = trajectory(6)
    for k in range(3):
        assert vo.process(0.1 * k, *render(texture, poses[k])).ok
    blank = np.full((H, W), 128, np.uint8)
    r = vo.process(0.3, blank, np.full((H, W), np.nan, np.float32))
    assert not r.ok                                                    # pas de texture : echec signale
    # retour d'images normales : la VO repart (la pose suit la prediction pendant l'echec)
    r = vo.process(0.4, *render(texture, poses[4]))
    r = vo.process(0.5, *render(texture, poses[5]))
    assert r.ok


def test_stereo_verify_rejects_wrong_and_ambiguous_disparity():
    """Verification NCC : vraie disparite acceptee, fausse rejetee, texture periodique rejetee (ambigue)."""
    rng = np.random.default_rng(3)
    left = cv2.GaussianBlur(cv2.resize(rng.integers(0, 255, (H // 4, W // 4)).astype(np.uint8), (W, H),
                                       interpolation=cv2.INTER_CUBIC), (3, 3), 0)
    d_true = 12
    right = np.roll(left, -d_true, axis=1)               # x_droite = x_gauche - d
    vo = VisualOdometry(K, W, H, VOParams(), baseline=0.2)
    px = np.array([[300.0, 150.0], [400.0, 200.0], [250.0, 250.0]], np.float32)
    assert vo.stereo_verify(left, right, px, np.full(3, float(d_true))).all()
    assert not vo.stereo_verify(left, right, px, np.full(3, d_true + 5.0)).any()
    # facade periodique (fenetres tous les 6 px) : plusieurs pics NCC equivalents -> rejet
    xs = np.arange(W)
    stripes = (127 + 100 * np.sin(2 * np.pi * xs / 6.0))[None, :].repeat(H, 0)
    stripes = (stripes * (1 + 0.3 * np.sin(np.arange(H) / 3.0))[:, None]).clip(0, 255).astype(np.uint8)
    r_stripes = np.roll(stripes, -d_true, axis=1)
    assert not vo.stereo_verify(stripes, r_stripes, px, np.full(3, float(d_true))).any()
