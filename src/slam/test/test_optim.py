"""Optimiseurs du SLAM sur donnees synthetiques a verite connue."""
import numpy as np

from slam.optim import bundle_adjust, pose_graph_optimize
from stereovision.lie import inv_T, make_T, so3_exp, so3_log

K = np.array([[512.0, 0, 512], [0, 512.0, 288], [0, 0, 1]])
B = 0.2


def _scene(seed=0, n_kf=6, n_pts=300):
    rng = np.random.default_rng(seed)
    pts = np.c_[rng.uniform(-10, 10, n_pts), rng.uniform(-3, 1.5, n_pts), rng.uniform(4, 30, n_pts)]
    poses_wc = [make_T(so3_exp([0, 0.02 * k, 0]), [0.05 * k, 0, 1.0 * k]) for k in range(n_kf)]
    obs = []
    for i, T in enumerate(poses_wc):
        Tcw = inv_T(T)
        Xc = pts @ Tcw[:3, :3].T + Tcw[:3, 3]
        for j, (x, y, z) in enumerate(Xc):
            if z < 1:
                continue
            u, v = 512 * x / z + 512, 512 * y / z + 288
            if 0 <= u < 1024 and 0 <= v < 576:
                obs.append([i, j, u + rng.normal(0, 0.5), v + rng.normal(0, 0.5), u - 512 * B / z + rng.normal(0, 0.5)])
    return pts, np.array([inv_T(T) for T in poses_wc]), np.array(obs)


def test_bundle_adjust_recovers_perturbed_poses_and_points():
    pts, poses_cw, obs = _scene()
    rng = np.random.default_rng(1)
    noisy = poses_cw.copy()
    for i in range(1, len(noisy)):
        noisy[i] = make_T(so3_exp(rng.normal(0, 0.005, 3)), rng.normal(0, 0.05, 3)) @ noisy[i]
    pts_n = pts + rng.normal(0, 0.1, pts.shape)
    fixed = np.zeros(len(noisy), bool)
    fixed[0] = True
    out, X, chi2 = bundle_adjust(noisy, fixed, pts_n, obs, K, B, np.full(len(obs), 0.5), iterations=20)
    for i in range(len(out)):
        assert np.linalg.norm(inv_T(out[i])[:3, 3] - inv_T(poses_cw[i])[:3, 3]) < 0.02
    near = pts[:, 2] < 8.0                     # au-dela, la profondeur stereo bruitee domine
    assert np.median(np.linalg.norm(X[near] - pts[near], axis=1)) < np.median(
        np.linalg.norm(pts_n[near] - pts[near], axis=1))
    assert np.median(chi2) < 3.0               # residus revenus au niveau du bruit (3 ddl)


def test_pose_graph_closes_loop():
    """Carre de 4 x 25 m parcouru avec une derive de lacet ; la boucle (retour au depart) corrige tout."""
    n = 100
    true = []
    T = np.eye(4)
    for k in range(n):
        true.append(T.copy())
        step = make_T(so3_exp([0, 0, np.pi / 2 if k % 25 == 24 else 0.0]), [1.0, 0, 0])
        T = T @ step
    rng = np.random.default_rng(2)
    est = [true[0].copy()]
    edges = []
    for k in range(1, n):
        Z = inv_T(true[k - 1]) @ true[k]
        Zn = make_T(Z[:3, :3] @ so3_exp([0, 0, 0.004 + rng.normal(0, 1e-3)]), Z[:3, 3] * 1.01)
        est.append(est[-1] @ Zn)
        edges.append((k - 1, k, Zn, 0.02, np.radians(0.2)))
    Zloop = inv_T(true[n - 1]) @ true[0]
    edges.append((n - 1, 0, Zloop, 0.05, np.radians(0.2)))
    est = np.array(est)
    err0 = max(np.linalg.norm(est[k][:3, 3] - true[k][:3, 3]) for k in range(n))
    opt, _ = pose_graph_optimize(est, edges)
    err1 = max(np.linalg.norm(opt[k][:3, 3] - true[k][:3, 3]) for k in range(n))
    assert err0 > 3.0
    assert err1 < 0.3 * err0, (err0, err1)
    assert np.degrees(np.linalg.norm(so3_log(opt[-1][:3, :3].T @ true[-1][:3, :3]))) < 0.5


def test_bundle_adjust_odometry_factors_fix_gauge_and_drift():
    """Facteurs relatifs (odometrie) : une pose libre sans observation reste tenue par l'odometrie, et une
    pose observee combine vision et odometrie."""
    pts, poses_cw, obs = _scene(seed=3, n_kf=4)
    true_wc = [inv_T(T) for T in poses_cw]
    # pose 3 sans aucune observation : seule l'odometrie la contraint
    obs = obs[obs[:, 0] != 3]
    rel = [(k - 1, k, inv_T(true_wc[k - 1]) @ true_wc[k], 0.01, np.radians(0.05)) for k in range(1, 4)]
    init = poses_cw.copy()
    init[2] = inv_T(true_wc[2] @ make_T(so3_exp([0, 0.01, 0]), [0.3, 0, 0]))
    init[3] = inv_T(true_wc[3] @ make_T(so3_exp([0, -0.02, 0]), [-0.5, 0.1, 0.2]))
    fixed = np.array([True, False, False, False])
    out, _, _ = bundle_adjust(init, fixed, pts.copy(), obs, K, B, np.full(len(obs), 0.5), 15, rel=rel)
    for k in (2, 3):
        E = inv_T(true_wc[k]) @ inv_T(out[k])
        assert np.linalg.norm(E[:3, 3]) < 0.05, k
        assert np.degrees(np.linalg.norm(so3_log(E[:3, :3]))) < 0.2, k


def test_refine_pose_stereo_and_information():
    from slam.optim import refine_pose_stereo
    pts, poses_cw, obs = _scene(seed=4, n_kf=2)
    o = obs[obs[:, 0] == 1]
    X = pts[o[:, 1].astype(int)]
    T0 = make_T(so3_exp([0.01, -0.02, 0.005]), [0.2, -0.1, 0.3]) @ poses_cw[1]
    T, chi2, info = refine_pose_stereo(T0, X, o[:, 2:5], K, B, np.full(len(o), 0.5), 15)
    E = T @ inv_T(poses_cw[1])
    assert np.linalg.norm(E[:3, 3]) < 0.02
    assert np.degrees(np.linalg.norm(so3_log(E[:3, :3]))) < 0.05
    assert np.median(chi2) < 3.0
    sig = np.sqrt(np.diag(np.linalg.inv(info)))
    assert np.all(sig > 0) and sig[2] < 0.1                     # profondeur contrainte par u_droite


def test_pose_graph_full_information_edge():
    """Arete de boucle a information complete (6x6) : la correction suit la direction bien mesuree."""
    n = 10
    true = [make_T(so3_exp([0, 0, 0.1 * k]), [k * 2.0, 0, 0]) for k in range(n)]
    drift = make_T(so3_exp([0, 0, 0.002]), [0.0, 0.05, 0])
    odo = [true[0]]
    for k in range(1, n):
        odo.append(odo[-1] @ drift @ inv_T(true[k - 1]) @ true[k])
    edges = [(k - 1, k, inv_T(odo[k - 1]) @ odo[k], 0.05, np.radians(0.5)) for k in range(1, n)]
    L = np.diag([1 / 0.01] * 3 + [1 / np.radians(0.05)] * 3)
    edges.append((0, n - 1, inv_T(true[0]) @ true[n - 1], L))
    out, _ = pose_graph_optimize(np.array(odo), edges, fixed=(0,))
    before = np.linalg.norm(odo[-1][:3, 3] - true[-1][:3, 3])
    after = np.linalg.norm(out[-1][:3, 3] - true[-1][:3, 3])
    assert before > 0.3 and after < 0.03
