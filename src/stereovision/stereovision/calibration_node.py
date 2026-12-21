"""
calibration_node : verifie que la calibration extraite du stage Isaac (config/stereo_calibration.yaml)
correspond a ce qu'Isaac publie reellement sur ROS :
  * camera_info gauche / droite (resolution, K, P, baseline, distorsion),
  * TF statiques chassis / base_link / imu_link -> reperes optiques des cameras.
Affiche un rapport puis s'arrete (once:=false pour re-verifier en continu toutes les 5 s).

Secours (USD inaccessible) : write_from_ros:=true ecrit une calibration construite a partir de
camera_info + TF seuls dans output_file.
"""
import os
import time

import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo
from tf2_ros import Buffer, TransformException, TransformListener

from stereovision.calibration import DEFAULT_FRAMES, DEFAULT_TOPICS, StereoCalibration
from stereovision.ros_utils import camera_info_arrays, resolve_calibration_file, transform_to_T

# extrinseque du YAML -> (repere parent, repere enfant) dans l'arbre TF
EXTRINSIC_FRAMES = {
    'T_chassis_left': ('chassis', 'left'), 'T_chassis_right': ('chassis', 'right'),
    'T_base_left': ('base', 'left'), 'T_base_right': ('base', 'right'),
    'T_imu_left': ('imu', 'left'), 'T_imu_right': ('imu', 'right'),
    'T_base_imu': ('base', 'imu'), 'T_chassis_base': ('chassis', 'base'),
}


class CalibrationNode(Node):

    def __init__(self):
        super().__init__('calibration_node')
        self.declare_parameter('calibration_file', '')
        self.declare_parameter('timeout_s', 20.0)
        self.declare_parameter('tol_px', 0.5)
        self.declare_parameter('tol_m', 0.005)
        self.declare_parameter('tol_deg', 0.1)
        self.declare_parameter('once', True)
        self.declare_parameter('write_from_ros', False)
        self.declare_parameter('output_file', '~/slam_ws/src/stereovision/config/stereo_calibration_ros.yaml')
        gp = self.get_parameter
        self.write_from_ros = gp('write_from_ros').value
        self.once = gp('once').value
        self.timeout = gp('timeout_s').value

        self.calib = None
        path = resolve_calibration_file(gp('calibration_file').value)
        if os.path.isfile(path):
            self.calib = StereoCalibration.from_yaml(path)
            self.get_logger().info(f'calibration : {path}')
        elif not self.write_from_ros:
            raise RuntimeError(f'{path} introuvable : lancer scripts/extract_calibration.sh '
                               '(ou write_from_ros:=true)')
        self.calib_path = path
        self.frames = self.calib.frames if self.calib else dict(DEFAULT_FRAMES)
        topics = self.calib.topics if self.calib else dict(DEFAULT_TOPICS)

        self.infos = {}
        for side in ('left', 'right'):
            self.create_subscription(CameraInfo, topics[f'{side}_info'],
                                     lambda m, s=side: self.infos.__setitem__(s, m), qos_profile_sensor_data)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.t0 = time.monotonic()                     # horloge murale : marche aussi sim en pause
        self.hold_until = 0.0
        self.done = False
        self.ok = None
        # horloge murale : le rapport sort meme si la sim est en pause (temps sim fige)
        self.timer = self.create_timer(0.5, self._tick, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.get_logger().info(f'attente de camera_info ({topics["left_info"]}, {topics["right_info"]}) et des TF...')

    # ------------------------------------------------------------------
    def _lookup_all(self):
        out = {}
        for name, (parent, child) in EXTRINSIC_FRAMES.items():
            try:
                out[name] = transform_to_T(self.tf_buffer.lookup_transform(
                    self.frames[parent], self.frames[child], Time()))
            except TransformException:
                pass
        return out

    def _tick(self):
        if self.done or time.monotonic() < self.hold_until:
            return
        tfs = self._lookup_all()
        ready = len(self.infos) == 2 and len(tfs) == len(EXTRINSIC_FRAMES)
        waited = time.monotonic() - self.t0
        if not ready and waited < self.timeout:
            return
        if not ready:
            missing = [s for s in ('left', 'right') if s not in self.infos]
            missing += [n for n in EXTRINSIC_FRAMES if n not in tfs]
            self.get_logger().warn(f'apres {waited:.0f} s, toujours absent : {missing} '
                                   '(la simulation est-elle en Play ?)')
        if self.write_from_ros:
            self._write_from_ros(tfs)
        else:
            self._report(tfs)
        if self.once:
            self.done = True
        else:
            self.infos = {}
            self.t0 = time.monotonic()
            self.hold_until = self.t0 + 5.0

    def _report(self, tfs):
        log = self.get_logger()
        c, tol = self.calib, self.get_parameter('tol_px').value
        all_ok = True
        log.info('=' * 70)
        for line in c.summary():
            log.info(line)
        for side in ('left', 'right'):
            if side not in self.infos:
                log.warn(f'[{side}] camera_info non recu')
                all_ok = False
                continue
            w, h, K, D, P = camera_info_arrays(self.infos[side])
            fid = self.infos[side].header.frame_id
            res = [(fid == c.frames[side], f'frame_id "{fid}" (YAML "{c.frames[side]}")')]
            res += c.check_camera_info(side, w, h, K, D, P, tol_px=tol)
            for ok, txt in res:
                (log.info if ok else log.warn)(f'[camera_info {side:5s}] {"OK " if ok else "ECART"} {txt}')
                all_ok &= ok
        tol_m, tol_deg = self.get_parameter('tol_m').value, self.get_parameter('tol_deg').value
        for name in EXTRINSIC_FRAMES:
            if name not in tfs:
                p, ch = EXTRINSIC_FRAMES[name]
                log.warn(f'[TF] {name} : transformation {self.frames[p]} -> {self.frames[ch]} indisponible')
                all_ok = False
                continue
            ok, txt = c.check_extrinsic(name, tfs[name], tol_m, tol_deg)
            (log.info if ok else log.warn)(f'[TF] {"OK " if ok else "ECART"} {txt}')
            all_ok &= ok
        for w in c.warnings:
            log.warn(f'[YAML] {w}')
        if len(self.infos) < 2 or len(tfs) < len(EXTRINSIC_FRAMES):
            log.warn('==> VERIFICATION INCOMPLETE : donnees ROS manquantes (simulation en Play ?)')
        elif all_ok:
            log.info('==> CALIBRATION COHERENTE : stage Isaac = camera_info = TF')
        else:
            log.warn('==> ECARTS DETECTES : relancer scripts/extract_calibration.sh apres avoir sauve le stage, '
                     'puis colcon build')
        log.info('=' * 70)
        self.ok = all_ok

    def _write_from_ros(self, tfs):
        if len(self.infos) < 2:
            self.get_logger().error('camera_info gauche/droite requis pour write_from_ros')
            self.ok = False
            return
        wl, hl, K1, D1, P1 = camera_info_arrays(self.infos['left'])
        _, _, K2, D2, P2 = camera_info_arrays(self.infos['right'])
        calib = StereoCalibration.from_camera_infos(wl, hl, K1, D1, P1, K2, D2, P2, extrinsics=tfs,
                                                    source=dict(type='ros_camera_info_tf'))
        out = os.path.expanduser(self.get_parameter('output_file').value)
        calib.to_yaml(out)
        for line in calib.summary():
            self.get_logger().info(line)
        self.get_logger().info(f'calibration ecrite (depuis ROS) : {out}')
        self.ok = True


def main(args=None):
    rclpy.init(args=args)
    node = CalibrationNode()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    ok = node.ok
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
    return 0 if ok else 1


if __name__ == '__main__':
    main()
