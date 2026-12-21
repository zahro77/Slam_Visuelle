"""
Calibration du banc stereo : modele, rectification, lecture/ecriture YAML, comparaisons.

Module sans ROS (testable hors simulation). Conventions :
  * Reperes optiques des cameras (REP 103) : x droite, y bas, z avant. Unites : metres, pixels.
  * Stereo (convention OpenCV) : x_droite = R . x_gauche + T   (T[0] = -baseline < 0).
  * Extrinseques T_A_B : pose du repere B exprimee dans A  (p_A = T_A_B . p_B), matrices 4x4.
  * Rectification : R1, R2, P1, P2, Q au sens de cv2.stereoRectify. Si les images sont deja
    rectifiees (cas d'Isaac : cameras paralleles, meme K, sans distorsion) : R1 = R2 = I exactement,
    P1 = [K|0], P2 = [K|K.T] -> identiques a camera_info d'Isaac, et aucune reprojection d'image.

Utilisation en ligne de commande (appelee par scripts/extract_calibration.sh) :
  python3 -m stereovision.calibration --from-isaac-json brut.json --out config/stereo_calibration.yaml
"""
import argparse
import datetime
import json
import os

import cv2
import numpy as np
import yaml

DEFAULT_FRAMES = dict(left='camera_left_optical_frame', right='camera_right_optical_frame',
                      base='base_link', imu='imu_link', chassis='chassis')
DEFAULT_TOPICS = dict(left_image='/suv/stereo/left/image_raw', right_image='/suv/stereo/right/image_raw',
                      left_info='/suv/stereo/left/camera_info', right_info='/suv/stereo/right/camera_info',
                      imu='/suv/imu/data_raw', ground_truth_odom='/suv/odom')


# ---------------------------------------------------------------------------------------------
# outils geometriques
# ---------------------------------------------------------------------------------------------
def make_K(fx, fy, cx, cy):
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])


def inv_T(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def rotation_angle_deg(R):
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(c)))


def transform_error(Ta, Tb):
    """(ecart de translation en m, ecart de rotation en degres) entre deux poses 4x4."""
    d = inv_T(Ta) @ Tb
    return float(np.linalg.norm(d[:3, 3])), rotation_angle_deg(d[:3, :3])


def quat_to_matrix(x, y, z, w):
    n = np.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pose_to_T(translation, quat_xyzw):
    T = np.eye(4)
    T[:3, :3] = quat_to_matrix(*quat_xyzw)
    T[:3, 3] = translation
    return T


# ---------------------------------------------------------------------------------------------
# rectification
# ---------------------------------------------------------------------------------------------
def is_rectified_pair(K1, D1, K2, D2, R, T, tol_deg=1e-4, tol_rel=1e-6):
    """Vrai si les images sont DEJA rectifiees : meme K, pas de distorsion, axes paralleles,
    camera droite decalee uniquement selon +x (T = (-B, 0, 0))."""
    b = abs(T[0])
    return (np.allclose(K1, K2, rtol=0.0, atol=tol_rel * K1[0, 0])
            and not np.any(np.abs(D1) > 1e-12) and not np.any(np.abs(D2) > 1e-12)
            and rotation_angle_deg(R) < tol_deg
            and T[0] < 0.0 and abs(T[1]) < tol_rel * b + 1e-9 and abs(T[2]) < tol_rel * b + 1e-9)


def q_from_projections(P1, P2):
    """Matrice de reprojection Q (OpenCV) : [x y z w]^T = Q [u v d 1]^T, point = (x,y,z)/w."""
    f, cx, cy, cx2 = P1[0, 0], P1[0, 2], P1[1, 2], P2[0, 2]
    tx = P2[0, 3] / P2[0, 0]                     # = -baseline
    return np.array([[1.0, 0.0, 0.0, -cx],
                     [0.0, 1.0, 0.0, -cy],
                     [0.0, 0.0, 0.0, f],
                     [0.0, 0.0, -1.0 / tx, (cx - cx2) / tx]])


def compute_rectification(K1, D1, K2, D2, R, T, size):
    """-> R1, R2, P1, P2, Q, input_rectified."""
    if is_rectified_pair(K1, D1, K2, D2, R, T):
        R1 = R2 = np.eye(3)
        P1 = np.hstack([K1, np.zeros((3, 1))])
        P2 = np.hstack([K1, (K1 @ np.array([T[0], 0.0, 0.0])).reshape(3, 1)])
        return R1, R2, P1, P2, q_from_projections(P1, P2), True
    R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(
        K1, D1, K2, D2, tuple(size), R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    return R1, R2, P1, P2, q_from_projections(P1, P2), False


# ---------------------------------------------------------------------------------------------
# modele
# ---------------------------------------------------------------------------------------------
class StereoCalibration:
    """Calibration complete du banc stereo (+ extrinseques vers base_link / imu_link / chassis)."""

    def __init__(self, width, height, K1, D1, K2, D2, R, T, extrinsics=None, frames=None,
                 topics=None, source=None, warnings=None):
        self.width, self.height = int(width), int(height)
        self.K1, self.K2 = np.asarray(K1, float), np.asarray(K2, float)
        self.D1 = np.asarray(D1, float).reshape(-1)
        self.D2 = np.asarray(D2, float).reshape(-1)
        self.R, self.T = np.asarray(R, float), np.asarray(T, float).reshape(3)
        (self.R1, self.R2, self.P1, self.P2, self.Q,
         self.input_rectified) = compute_rectification(self.K1, self.D1, self.K2, self.D2,
                                                       self.R, self.T, (self.width, self.height))
        self.extrinsics = {k: np.asarray(v, float) for k, v in (extrinsics or {}).items()}
        self.frames = dict(DEFAULT_FRAMES, **(frames or {}))
        self.topics = dict(DEFAULT_TOPICS, **(topics or {}))
        self.source = dict(source or {})
        self.warnings = list(warnings or [])

    # grandeurs derivees (images rectifiees)
    @property
    def fx(self):
        return float(self.P1[0, 0])

    @property
    def fy(self):
        return float(self.P1[1, 1])

    @property
    def cx(self):
        return float(self.P1[0, 2])

    @property
    def cy(self):
        return float(self.P1[1, 2])

    @property
    def baseline(self):
        return float(-self.P2[0, 3] / self.P2[0, 0])

    @property
    def f_times_baseline(self):
        return self.fx * self.baseline

    @property
    def K_rect(self):
        return self.P1[:3, :3].copy()

    def depth_for_disparity(self, d_px):
        return self.f_times_baseline / d_px

    def disparity_for_depth(self, z_m):
        return self.f_times_baseline / z_m

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_isaac_json(cls, path):
        """Depuis le JSON brut de scripts/extract_isaac_calibration.py (lecture du stage USD)."""
        with open(path) as f:
            d = json.load(f)
        cl, cr = d['cameras']['left'], d['cameras']['right']
        if (cl['width'], cl['height']) != (cr['width'], cr['height']):
            raise ValueError(f"resolutions differentes : {cl['width']}x{cl['height']} / {cr['width']}x{cr['height']}")
        K1 = make_K(cl['fx'], cl['fy'], cl['cx'], cl['cy'])
        K2 = make_K(cr['fx'], cr['fy'], cr['cx'], cr['cy'])
        Tw_l = np.array(cl['T_world_cam'])
        Tw_r = np.array(cr['T_world_cam'])
        T_r_l = inv_T(Tw_r) @ Tw_l                       # x_R = R x_L + T
        warnings = list(d.get('warnings', []))
        fr = {k: np.array(v['T_world_frame']) for k, v in d.get('frames', {}).items()}
        ext = {}
        for name, key in (('base', 'base_link'), ('imu', 'imu_link'), ('chassis', 'chassis')):
            if key in fr:
                ext[f'T_{name}_left'] = inv_T(fr[key]) @ Tw_l
                ext[f'T_{name}_right'] = inv_T(fr[key]) @ Tw_r
        if 'base_link' in fr and 'imu_link' in fr:
            ext['T_base_imu'] = inv_T(fr['base_link']) @ fr['imu_link']
        if 'chassis' in fr and 'base_link' in fr:
            ext['T_chassis_base'] = inv_T(fr['chassis']) @ fr['base_link']
        # les reperes TF publies par Isaac doivent coincider avec les vraies cameras
        for side, Tw in (('left', Tw_l), ('right', Tw_r)):
            name = DEFAULT_FRAMES[side]
            if name in fr:
                dt, dr = transform_error(fr[name], Tw)
                if dt > 1e-3 or dr > 0.01:
                    warnings.append(f'le repere TF {name} differe de la camera reelle : '
                                    f'{dt * 1000:.1f} mm, {dr:.3f} deg')
        source = dict(type='isaac_stage', stage=d.get('stage'), extracted=d.get('extracted'),
                      left_camera_prim=cl['prim'], right_camera_prim=cr['prim'],
                      left_render_product=cl.get('render_product'), right_render_product=cr.get('render_product'),
                      usd_camera=dict(focal_length=cl['focal_length'], horizontal_aperture=cl['horizontal_aperture'],
                                      vertical_aperture=cl['vertical_aperture'], projection=cl['projection']))
        return cls(cl['width'], cl['height'], K1, np.zeros(5), K2, np.zeros(5), T_r_l[:3, :3], T_r_l[:3, 3],
                   extrinsics=ext, source=source, warnings=warnings)

    @classmethod
    def from_camera_infos(cls, width, height, K1, D1, P1, K2, D2, P2, extrinsics=None, source=None):
        """Depuis camera_info (cas d'images deja rectifiees : R = I, T = (P2[0,3]/fx, 0, 0))."""
        T = np.array([P2[0][3] / P2[0][0], 0.0, 0.0])
        return cls(width, height, K1, D1 if len(D1) else np.zeros(5), K2, D2 if len(D2) else np.zeros(5),
                   np.eye(3), T, extrinsics=extrinsics, source=source)

    # ------------------------------------------------------------------ YAML
    def to_dict(self):
        def m(a):
            a = np.where(np.abs(np.asarray(a, float)) < 1e-12, 0.0, np.asarray(a, float))
            return np.round(a, 9).tolist()

        def cam(K, D, Rr, P):
            return dict(camera_matrix=m(K), distortion_model='plumb_bob', distortion_coefficients=m(D),
                        rectification_matrix=m(Rr), projection_matrix=m(P))
        return dict(
            image_width=self.width, image_height=self.height, input_rectified=bool(self.input_rectified),
            frames=dict(self.frames), topics=dict(self.topics),
            left=cam(self.K1, self.D1, self.R1, self.P1),
            right=cam(self.K2, self.D2, self.R2, self.P2),
            stereo=dict(R=m(self.R), T=m(self.T), baseline_m=round(self.baseline, 9),
                        fx_times_baseline=round(self.f_times_baseline, 6), Q=m(self.Q)),
            extrinsics={k: m(v) for k, v in sorted(self.extrinsics.items())},
            source=self.source, warnings=self.warnings)

    def to_yaml(self, path):
        header = (
            "# Calibration stereo du SUV - generee automatiquement, NE PAS EDITER A LA MAIN.\n"
            "# Regenerer : ~/slam_ws/src/stereovision/scripts/extract_calibration.sh (lit Slam_City.usd)\n"
            "# puis colcon build --packages-select stereovision.\n"
            "# Reperes optiques : x droite, y bas, z avant ; unites m / px.\n"
            "# stereo.R, stereo.T : x_droite = R x_gauche + T.   Q : [x y z w] = Q [u v d 1] (OpenCV).\n"
            "# extrinsics.T_A_B : pose du repere B dans le repere A (p_A = T_A_B p_B), A/B parmi\n"
            "#   base (base_link), imu (imu_link), chassis, left/right (reperes optiques des cameras).\n"
            f"# Ecrit le {datetime.datetime.now().isoformat(timespec='seconds')}\n")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, 'w') as f:
            f.write(header)
            yaml.safe_dump(self.to_dict(), f, default_flow_style=None, sort_keys=False, width=120)

    @classmethod
    def from_yaml(cls, path):
        with open(path) as f:
            d = yaml.safe_load(f)
        L, Rt = d['left'], d['right']
        return cls(d['image_width'], d['image_height'], L['camera_matrix'], L['distortion_coefficients'],
                   Rt['camera_matrix'], Rt['distortion_coefficients'], d['stereo']['R'], d['stereo']['T'],
                   extrinsics=d.get('extrinsics'), frames=d.get('frames'), topics=d.get('topics'),
                   source=d.get('source'), warnings=d.get('warnings'))

    # ------------------------------------------------------------------ verification
    def check_camera_info(self, side, width, height, K, D, P, tol_px=0.5):
        """Compare a un camera_info (listes ROS a plat). -> liste de (ok, texte)."""
        Kc, Dc = (self.K1, self.D1) if side == 'left' else (self.K2, self.D2)
        Pc = self.P1 if side == 'left' else self.P2
        K = np.asarray(K, float).reshape(3, 3)
        P = np.asarray(P, float).reshape(3, 4)
        D = np.asarray(D, float).reshape(-1)
        out = [((width, height) == (self.width, self.height),
                f'resolution {width}x{height} (YAML {self.width}x{self.height})')]
        dk = float(np.max(np.abs(K - Kc)))
        out.append((dk <= tol_px, f'K : ecart max {dk:.3f} px'))
        dp = float(np.max(np.abs(P[:, :3] - Pc[:, :3])))
        out.append((dp <= tol_px, f'P (3x3) : ecart max {dp:.3f} px'))
        if side == 'right':
            b_ros = -P[0, 3] / P[0, 0]
            out.append((abs(b_ros - self.baseline) <= 1e-3,
                        f'baseline camera_info {b_ros:.4f} m (YAML {self.baseline:.4f} m)'))
        dd = float(np.max(np.abs(D))) if D.size else 0.0
        dref = float(np.max(np.abs(Dc))) if Dc.size else 0.0
        out.append((abs(dd - dref) < 1e-6, f'distorsion max |D| = {dd:.2e} (YAML {dref:.2e})'))
        return out

    def check_extrinsic(self, name, T_measured, tol_m=0.005, tol_deg=0.1):
        if name not in self.extrinsics:
            return (False, f'{name} absent du YAML')
        dt, dr = transform_error(self.extrinsics[name], T_measured)
        return (dt <= tol_m and dr <= tol_deg, f'{name} : ecart {dt * 1000:.2f} mm, {dr:.4f} deg')

    def summary(self):
        lines = [
            f'images {self.width}x{self.height}, entree deja rectifiee : {"oui" if self.input_rectified else "non"}',
            f'fx={self.fx:.3f} fy={self.fy:.3f} cx={self.cx:.3f} cy={self.cy:.3f} px',
            f'baseline={self.baseline:.4f} m   f*B={self.f_times_baseline:.3f} px.m   '
            f'rotation gauche->droite={rotation_angle_deg(self.R):.4f} deg',
            f'profondeur : 1 px de disparite = {self.depth_for_disparity(1.0):.1f} m ; '
            f'128 px = {self.depth_for_disparity(128.0):.2f} m',
        ]
        for k in ('T_base_left', 'T_imu_left', 'T_base_imu'):
            if k in self.extrinsics:
                t = self.extrinsics[k][:3, 3]
                lines.append(f'{k} : t = ({t[0]:.4f}, {t[1]:.4f}, {t[2]:.4f}) m')
        return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description='Construit config/stereo_calibration.yaml')
    ap.add_argument('--from-isaac-json', required=True, help='JSON brut de extract_isaac_calibration.py')
    ap.add_argument('--out', required=True)
    args = ap.parse_args(argv)
    calib = StereoCalibration.from_isaac_json(args.from_isaac_json)
    calib.to_yaml(args.out)
    for line in calib.summary():
        print('  ' + line)
    for w in calib.warnings:
        print('  ATTENTION : ' + w)
    print(f'  -> {args.out}')


if __name__ == '__main__':
    main()
