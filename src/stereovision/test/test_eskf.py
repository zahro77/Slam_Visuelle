"""Tests de stereovision.eskf sur trajectoires simulees (IMU bruitee + biais, VO relative bruitee)."""
import numpy as np
import pytest

from stereovision.eskf import ESKF, ImuNoise
from stereovision.lie import make_T, inv_T, so3_exp, so3_log, yaw_of

G = 9.81
RATE = 240.0
NOISE = ImuNoise()


def simulate(duration, speed_fn, yawrate_fn, seed=0, ba=(0.04, -0.03, 0.05), bg=(0.004, -0.003, 0.005),
             isaac_imu=False, lat_fn=None):
    """Vehicule plan (IMU au point non holonome). -> temps, IMU (acc, gyro), poses vraies (T 4x4).
    isaac_imu : accelerometre facon Isaac Sim 5.1, d(v_corps)/dt + gravite (sans le terme w x v)."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / RATE
    n = int(duration * RATE)
    psi, pos = 0.0, np.zeros(3)
    ts, acc, gyro, poses = [], [], [], []
    for k in range(n):
        t = k * dt
        v, dv = speed_fn(t), (speed_fn(t + 1e-4) - speed_fn(t - 1e-4)) / 2e-4
        w = yawrate_fn(t)
        vy = lat_fn(t) if lat_fn else 0.0                     # derapage : vitesse laterale (repere corps)
        dvy = (lat_fn(t + 1e-4) - lat_fn(t - 1e-4)) / 2e-4 if lat_fn else 0.0
        f = np.array([dv - w * vy, dvy + (0.0 if isaac_imu else w * v), G])   # force specifique (repere corps)
        sa = NOISE.acc_noise_density * np.sqrt(RATE)
        sg = NOISE.gyro_noise_density * np.sqrt(RATE)
        acc.append(f + np.array(ba) + rng.normal(0, sa, 3))
        gyro.append(np.array([0.0, 0.0, w]) + np.array(bg) + rng.normal(0, sg, 3))
        ts.append(t)
        poses.append(make_T(so3_exp([0, 0, psi]), pos.copy()))
        # integration exacte fine (sous-pas)
        for _ in range(10):
            h = dt / 10
            tt = t + _ * h
            vv, ww = speed_fn(tt), yawrate_fn(tt)
            vl = lat_fn(tt) if lat_fn else 0.0
            c, sn = np.cos(psi), np.sin(psi)
            pos = pos + h * (vv * np.array([c, sn, 0.0]) + vl * np.array([-sn, c, 0.0]))
            psi += h * ww
    return np.array(ts), np.array(acc), np.array(gyro), poses


def run_filter(ts, acc, gyro, poses, vo_period=0.1, vo_sigma_t=0.01, vo_sigma_r=np.radians(0.02),
               use_vo=True, use_nhc=True, seed=1, body_derivative=False):
    rng = np.random.default_rng(seed)
    f = ESKF(ImuNoise(), G, body_derivative)
    T_vo = None
    n0 = int(RATE)                                            # 1 s a l'arret pour l'initialisation
    f.initialize(ts[n0 - 1], acc[:n0].mean(0), gyro[:n0].mean(0))
    T0 = poses[n0 - 1]
    T_vo = T0.copy()                                          # VO seule (composition des mesures)
    last_vo = n0 - 1
    step = int(vo_period * RATE)
    for k in range(n0, len(ts)):
        f.propagate(acc[k], gyro[k], ts[k] - ts[k - 1])
        if use_nhc and k % 12 == 0:
            f.update_nonholonomic(np.zeros(3), 0.05, 0.05)
        if use_vo and (k - last_vo) >= step:
            T_rel = inv_T(poses[last_vo]) @ poses[k]
            Rm = T_rel[:3, :3] @ so3_exp(rng.normal(0, vo_sigma_r, 3))
            tm = T_rel[:3, 3] + rng.normal(0, vo_sigma_t, 3)
            cov = np.diag([vo_sigma_t ** 2] * 3 + [vo_sigma_r ** 2] * 3)
            T_vo = T_vo @ make_T(Rm, tm)
            f.update_relative_pose(Rm, tm, cov)
            f.clone()
            last_vo = k
    T_est = T0 @ make_T(f.R, f.p)                             # filtre : origine = pose a l'init
    run_filter.T_vo = T_vo
    return f, T_est, poses[-1]


def test_static_no_drift_and_gyro_bias():
    ts, acc, gyro, poses = simulate(12.0, lambda t: 0.0, lambda t: 0.0)
    f = ESKF(ImuNoise(), G)
    f.initialize(0.0, acc[:240].mean(0), gyro[:240].mean(0))
    for k in range(240, len(ts)):
        f.propagate(acc[k], gyro[k], 1 / RATE)
        if k % 24 == 0:
            f.update_zero_velocity(gyro[k - 24:k].mean(0))
    assert np.linalg.norm(f.p) < 0.01
    assert np.linalg.norm(f.v) < 0.01
    assert np.allclose(f.bg, [0.004, -0.003, 0.005], atol=5e-4)
    # roulis / tangage initiaux : le biais acc horizontal se confond avec une inclinaison -> < 0.5 deg
    assert np.degrees(np.linalg.norm(so3_log(f.R)[:2])) < 0.5


def _drive(t):
    if t < 1.0:
        return 0.0
    return min(2.0 * (t - 1.0), 15.0)                          # 0 -> 54 km/h


def _turns(t):
    return 0.15 * np.sin(0.25 * t) if t > 3.0 else 0.0


def test_fusion_tracks_trajectory():
    ts, acc, gyro, poses = simulate(40.0, _drive, _turns)
    dist = sum(np.linalg.norm(poses[k][:3, 3] - poses[k - 1][:3, 3]) for k in range(1, len(poses)))
    f, T_est, T_true = run_filter(ts, acc, gyro, poses)
    err = np.linalg.norm(T_est[:3, 3] - T_true[:3, 3])
    yaw_err = np.degrees(abs(yaw_of(T_est[:3, :3]) - yaw_of(T_true[:3, :3])))
    assert dist > 400
    assert err / dist < 0.01, f'derive {100 * err / dist:.2f} % sur {dist:.0f} m'
    assert yaw_err < 1.0
    assert np.allclose(f.bg, [0.004, -0.003, 0.005], atol=1.5e-3)


def test_imu_only_drifts_much_more():
    ts, acc, gyro, poses = simulate(30.0, _drive, _turns)
    _, T_imu, T_true = run_filter(ts, acc, gyro, poses, use_vo=False, use_nhc=False)
    _, T_fus, _ = run_filter(ts, acc, gyro, poses)
    e_imu = np.linalg.norm(T_imu[:3, 3] - T_true[:3, 3])
    e_fus = np.linalg.norm(T_fus[:3, 3] - T_true[:3, 3])
    assert e_imu > 10 * e_fus


def test_outlier_vo_measurement_rejected():
    ts, acc, gyro, poses = simulate(6.0, _drive, lambda t: 0.0)
    f = ESKF(ImuNoise(), G)
    f.initialize(ts[239], acc[:240].mean(0), gyro[:240].mean(0))
    for k in range(240, 480):
        f.propagate(acc[k], gyro[k], 1 / RATE)
    f.clone()
    for k in range(480, 504):
        f.propagate(acc[k], gyro[k], 1 / RATE)
    T_rel = inv_T(poses[480]) @ poses[503]
    cov = np.diag([1e-4] * 3 + [1e-6] * 3)
    ok, _ = f.update_relative_pose(T_rel[:3, :3], T_rel[:3, 3] + np.array([2.0, 0.0, 0.0]), cov)
    assert not ok                                            # saut de 2 m : rejete
    ok, _ = f.update_relative_pose(T_rel[:3, :3], T_rel[:3, 3], cov)
    assert ok


@pytest.mark.parametrize('sigma_r_deg, factor', [(0.02, 0.9), (0.1, 0.5)])
def test_fusion_beats_vo_alone(sigma_r_deg, factor):
    """VO precise : la fusion reste meilleure ; VO bruitee en rotation : le gyro corrige fortement."""
    ts, acc, gyro, poses = simulate(30.0, _drive, _turns, seed=3)
    _, T_fus, T_true = run_filter(ts, acc, gyro, poses, vo_sigma_r=np.radians(sigma_r_deg), seed=4)
    e_vo = np.linalg.norm(run_filter.T_vo[:3, 3] - T_true[:3, 3])
    e_fus = np.linalg.norm(T_fus[:3, 3] - T_true[:3, 3])
    assert e_fus < factor * e_vo, f'fusion {e_fus:.2f} m, VO seule {e_vo:.2f} m'


@pytest.mark.parametrize('use_nhc', [True, False])
def test_vo_dropout_bridged_by_imu(use_nhc):
    """VO absente 2 s en pleine vitesse : l'IMU (+ contrainte voiture) assure la continuite."""
    ts, acc, gyro, poses = simulate(14.0, _drive, _turns)
    f = ESKF(ImuNoise(), G)
    f.initialize(ts[239], acc[:240].mean(0), gyro[:240].mean(0))
    T0, last = poses[239], 239
    for k in range(240, len(ts)):
        f.propagate(acc[k], gyro[k], 1 / RATE)
        if use_nhc and k % 12 == 0:
            f.update_nonholonomic(np.zeros(3), 0.05, 0.05)
        dropout = 10.0 <= ts[k] < 12.0
        if not dropout and k - last >= 24:
            T_rel = inv_T(poses[last]) @ poses[k]
            f.update_relative_pose(T_rel[:3, :3], T_rel[:3, 3], np.diag([1e-4] * 3 + [3e-6] * 3))
            f.clone()
            last = k
        elif dropout:
            last = k
            f.clone()
        if ts[k] >= 11.99 and ts[k] < 12.0 + 1 / RATE:
            T_est = T0 @ make_T(f.R, f.p)
            err = np.linalg.norm(T_est[:3, 3] - poses[k][:3, 3])
            assert err < (0.5 if use_nhc else 1.5), f'erreur apres 2 s sans VO : {err:.2f} m'


def test_isaac_body_derivative_accelerometer():
    """IMU Isaac (sans terme centripete) : avec le bon modele, la fusion est aussi bonne qu'avec un vrai
    accelerometre ; avec le modele standard, l'acceleration centripete manquante degrade nettement."""
    ts, acc, gyro, poses = simulate(30.0, _drive, _turns, seed=5, isaac_imu=True)
    _, T_ok, T_true = run_filter(ts, acc, gyro, poses, body_derivative=True)
    _, T_bad, _ = run_filter(ts, acc, gyro, poses, body_derivative=False)
    e_ok = np.linalg.norm(T_ok[:3, 3] - T_true[:3, 3])
    e_bad = np.linalg.norm(T_bad[:3, 3] - T_true[:3, 3])
    ts2, acc2, gyro2, poses2 = simulate(30.0, _drive, _turns, seed=5)
    _, T_ref, T_true2 = run_filter(ts2, acc2, gyro2, poses2)
    e_ref = np.linalg.norm(T_ref[:3, 3] - T_true2[:3, 3])
    assert e_ok < 1.5 * e_ref + 0.05, f'modele Isaac {e_ok:.3f} m, vrai capteur {e_ref:.3f} m'
    assert e_bad > 2 * e_ok, f'modele standard {e_bad:.3f} m vs modele Isaac {e_ok:.3f} m'
    # IMU seule (sans VO ni contrainte) : le bon modele suit le cercle, le modele standard derive
    _, T_ok_imu, _ = run_filter(ts[:2400], acc[:2400], gyro[:2400], poses[:2400], use_vo=False, use_nhc=False,
                                body_derivative=True)
    _, T_bad_imu, T_true_imu = run_filter(ts[:2400], acc[:2400], gyro[:2400], poses[:2400], use_vo=False,
                                          use_nhc=False)
    assert (np.linalg.norm(T_bad_imu[:3, 3] - T_true_imu[:3, 3])
            > 3 * np.linalg.norm(T_ok_imu[:3, 3] - T_true_imu[:3, 3]))


def test_imm_detects_skid():
    """IMM adherence / derapage : 1.5 s de glissade laterale a 2.5 m/s -> le mode derapage prend la main
    pendant la glissade et la rend ensuite ; l'IMM reste au moins aussi precis que l'ESKF seul."""
    from stereovision.imm import IMMFilter

    def lat(t):
        return 2.5 * np.sin(np.pi * (t - 12.0) / 1.5) ** 2 if 12.0 < t < 13.5 else 0.0
    ts, acc, gyro, poses = simulate(20.0, _drive, lambda t: 0.0, seed=7, lat_fn=lat)
    res = {}
    for name in ('eskf', 'imm'):
        f = IMMFilter(ImuNoise(), G) if name == 'imm' else ESKF(ImuNoise(), G)
        f.initialize(ts[239], acc[:240].mean(0), gyro[:240].mean(0))
        last_vo, mu_skid = 239, []
        for k in range(240, len(ts)):
            f.propagate(acc[k], gyro[k], ts[k] - ts[k - 1])
            if k % 12 == 0:
                f.update_vehicle(np.zeros(3))
            if k - last_vo >= 24:
                T_rel = inv_T(poses[last_vo]) @ poses[k]
                f.update_relative_pose(T_rel[:3, :3], T_rel[:3, 3], np.diag([1e-4] * 3 + [1e-6] * 3))
                f.clone()
                last_vo = k
                if name == 'imm':
                    f.cycle()
                    mu_skid.append((ts[k], f.mu[1]))
        T_est = poses[239] @ make_T(f.R, f.p)
        res[name] = np.linalg.norm(T_est[:3, 3] - poses[-1][:3, 3])
    mu = np.array(mu_skid)
    assert mu[(mu[:, 0] > 12.5) & (mu[:, 0] < 13.3), 1].max() > 0.8      # glissade detectee
    assert mu[(mu[:, 0] > 5.0) & (mu[:, 0] < 11.5), 1].max() < 0.2       # pas de fausse alarme avant
    assert mu[mu[:, 0] > 16.0, 1].max() < 0.2                             # retour a l'adherence
    assert res['imm'] <= 1.1 * res['eskf'] + 0.02, res
