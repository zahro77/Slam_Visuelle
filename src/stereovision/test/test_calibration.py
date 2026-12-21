"""Tests de stereovision.calibration (sans ROS ni simulation)."""
import json
import math

import cv2
import numpy as np
import pytest

from stereovision.calibration import (StereoCalibration, compute_rectification, inv_T, make_K,
                                      rotation_angle_deg, transform_error)

W, H, F, B = 1024, 576, 512.0, 0.20
K = make_K(F, F, W / 2, H / 2)


def _rot_z(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _T(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


# repere optique dans base_link (x avant, y gauche, z haut) : z_opt = x_base, x_opt = -y_base, y_opt = -z_base
R_BASE_OPT = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0.0]])


def _isaac_json(tmp_path, yaw_deg=30.0, offset=(-24.5, 3.0, -0.17)):
    """JSON brut tel que le produit extract_isaac_calibration.py, vehicule tourne de yaw_deg."""
    T_w_base = _T(_rot_z(yaw_deg), offset)
    T_base_l = _T(R_BASE_OPT, (1.5, B / 2, 1.06))
    T_base_r = _T(R_BASE_OPT, (1.5, -B / 2, 1.06))
    T_base_imu = _T(np.eye(3), (0.033, 0.005, 0.532))
    T_w_l, T_w_r = T_w_base @ T_base_l, T_w_base @ T_base_r
    cam = dict(width=W, height=H, fx=F, fy=F, cx=W / 2, cy=H / 2, focal_length=4.32,
               horizontal_aperture=8.64, vertical_aperture=4.86, projection='pinhole')
    d = dict(stage='test.usd', extracted='now', warnings=[],
             cameras=dict(left=dict(cam, prim='/cam_gauche', T_world_cam=T_w_l.tolist()),
                          right=dict(cam, prim='/cam_droite', T_world_cam=T_w_r.tolist())),
             frames=dict(base_link=dict(T_world_frame=T_w_base.tolist()),
                         imu_link=dict(T_world_frame=(T_w_base @ T_base_imu).tolist()),
                         chassis=dict(T_world_frame=(T_w_base @ _T(_rot_z(-90), (0, 0, 0))).tolist()),
                         camera_left_optical_frame=dict(T_world_frame=T_w_l.tolist()),
                         camera_right_optical_frame=dict(T_world_frame=T_w_r.tolist())))
    p = tmp_path / 'raw.json'
    p.write_text(json.dumps(d))
    return p


def test_isaac_json_rectified_pair(tmp_path):
    c = StereoCalibration.from_isaac_json(_isaac_json(tmp_path))
    assert c.input_rectified
    assert np.allclose(c.R, np.eye(3), atol=1e-9)
    assert np.allclose(c.T, [-B, 0, 0], atol=1e-9)
    assert np.allclose(c.R1, np.eye(3)) and np.allclose(c.R2, np.eye(3))
    assert c.P2[0, 3] == pytest.approx(-F * B)
    assert c.baseline == pytest.approx(B)
    assert c.f_times_baseline == pytest.approx(102.4)
    assert c.warnings == []
    t = c.extrinsics['T_imu_left'][:3, 3]
    assert np.allclose(t, [1.467, 0.095, 0.528], atol=1e-9)
    assert np.allclose(c.extrinsics['T_base_left'][:3, :3], R_BASE_OPT, atol=1e-9)


def test_q_reprojects_points(tmp_path):
    c = StereoCalibration.from_isaac_json(_isaac_json(tmp_path))
    for X in ([0.0, 0.0, 5.0], [2.0, -1.0, 12.0], [-3.0, 0.5, 30.0]):
        X = np.array(X)
        u, v = (c.P1 @ np.append(X, 1))[:2] / X[2]
        ur = (c.P2 @ np.append(X, 1))[0] / X[2]
        d = u - ur
        assert d == pytest.approx(c.f_times_baseline / X[2])
        p = c.Q @ np.array([u, v, d, 1.0])
        assert np.allclose(p[:3] / p[3], X, atol=1e-9)


def test_yaml_roundtrip(tmp_path):
    c = StereoCalibration.from_isaac_json(_isaac_json(tmp_path))
    path = tmp_path / 'calib.yaml'
    c.to_yaml(str(path))
    c2 = StereoCalibration.from_yaml(str(path))
    for a in ('K1', 'K2', 'R', 'T', 'P1', 'P2', 'Q', 'R1', 'R2'):
        assert np.allclose(getattr(c, a), getattr(c2, a), atol=1e-8), a
    for k, v in c.extrinsics.items():
        assert np.allclose(v, c2.extrinsics[k], atol=1e-8), k
    assert c2.input_rectified


def test_tf_frame_mismatch_is_reported(tmp_path):
    p = _isaac_json(tmp_path)
    d = json.loads(p.read_text())
    T = np.array(d['frames']['camera_left_optical_frame']['T_world_frame'])
    T[0, 3] += 0.01                                                  # 1 cm d'erreur sur le repere TF
    d['frames']['camera_left_optical_frame']['T_world_frame'] = T.tolist()
    p.write_text(json.dumps(d))
    c = StereoCalibration.from_isaac_json(p)
    assert any('camera_left_optical_frame' in w for w in c.warnings)


def test_general_rectification_aligns_rows():
    """Cameras non paralleles : la rectification OpenCV doit remettre les points sur la meme ligne."""
    R = cv2.Rodrigues(np.array([0.01, -0.02, 0.005]))[0]
    T = np.array([-B, 0.003, -0.002])
    R1, R2, P1, P2, Q, rectified = compute_rectification(K, np.zeros(5), K, np.zeros(5), R, T, (W, H))
    assert not rectified
    rng = np.random.default_rng(0)
    for _ in range(20):
        X = np.array([rng.uniform(-5, 5), rng.uniform(-2, 2), rng.uniform(4, 40)])
        xr = R @ X + T                                   # point dans le repere de la camera droite
        pl = P1[:, :3] @ (R1 @ X)                         # pixel rectifie gauche
        pr = P2[:, :3] @ (R2 @ xr)                        # pixel rectifie droit
        assert pl[1] / pl[2] == pytest.approx(pr[1] / pr[2], abs=1e-6)   # meme ligne
        assert pl[0] / pl[2] - pr[0] / pr[2] > 0                         # disparite positive


def test_check_camera_info_and_extrinsic(tmp_path):
    c = StereoCalibration.from_isaac_json(_isaac_json(tmp_path))
    res = c.check_camera_info('right', W, H, K.ravel(), [0.0] * 5, c.P2.ravel())
    assert all(ok for ok, _ in res)
    bad = c.P2.copy()
    bad[0, 3] = -F * 0.19
    res = c.check_camera_info('right', W, H, K.ravel(), [0.0] * 5, bad.ravel())
    assert not all(ok for ok, _ in res)
    T = c.extrinsics['T_chassis_left'].copy()
    assert c.check_extrinsic('T_chassis_left', T)[0]
    T[:3, 3] += [0.0, 0.02, 0.0]
    assert not c.check_extrinsic('T_chassis_left', T)[0]


def test_geometry_helpers():
    T = _T(_rot_z(37.0), (1.0, -2.0, 3.0))
    assert np.allclose(T @ inv_T(T), np.eye(4))
    assert rotation_angle_deg(_rot_z(37.0)) == pytest.approx(37.0)
    dt, dr = transform_error(T, T @ _T(_rot_z(1.0), (0.1, 0, 0)))
    assert dt == pytest.approx(0.1) and dr == pytest.approx(1.0)
