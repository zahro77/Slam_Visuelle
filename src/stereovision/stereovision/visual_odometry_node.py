"""
visual_odometry_node : odometrie par stereo seule (sans IMU).

Entrees  : /stereo/left/image_rect + /stereo/depth (+ /stereo/right/image_rect si stereo_check : chaque
           point d'image-cle est re-verifie par correlation le long de l'epipolaire, ce qui elimine les
           fausses profondeurs SGBM sur les facades periodiques) ; publies par stereo_node, meme horodatage
Sorties  :
  /stereo/odom  nav_msgs/Odometry, repere "stereo_odom" (= base_link a l'instant de demarrage),
                child base_link.
                twist = mouvement depuis l'image precedente / dt (repere base_link courant) ;
                twist.covariance = covariance de ce mouvement / dt^2 (l'ESKF la reconvertit).
                Mesure invalide (suivi perdu) : twist.covariance[0] = -1.
  /stereo/path  nav_msgs/Path (meme repere)
"""
import threading
import time
from dataclasses import fields

import message_filters
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

from stereovision.calibration import StereoCalibration
from stereovision.lie import adjoint, inv_T, rot_to_quat, so3_log
from stereovision.ros_utils import resolve_calibration_file
from stereovision.visual_odometry import VisualOdometry, VOParams

QOS = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)


def fill_pose(msg_pose, T):
    q = rot_to_quat(T[:3, :3])
    msg_pose.position.x, msg_pose.position.y, msg_pose.position.z = (float(x) for x in T[:3, 3])
    msg_pose.orientation.x, msg_pose.orientation.y, msg_pose.orientation.z, msg_pose.orientation.w = (
        float(x) for x in q)


class VisualOdometryNode(Node):

    def __init__(self):
        super().__init__('visual_odometry_node')
        self.declare_parameter('calibration_file', '')
        self.declare_parameter('odom_frame', 'stereo_odom')
        self.declare_parameter('input_namespace', '/stereo')
        self.declare_parameter('output_topic', '/stereo/odom')
        self.declare_parameter('path_topic', '/stereo/path')
        self.declare_parameter('path_min_step', 0.2)
        d = VOParams()
        for f in fields(VOParams):
            self.declare_parameter(f.name, getattr(d, f.name))
        self.calib = StereoCalibration.from_yaml(resolve_calibration_file(self.get_parameter('calibration_file').value))
        params = VOParams(**{f.name: self.get_parameter(f.name).value for f in fields(VOParams)})
        self.vo = VisualOdometry(self.calib.K_rect, self.calib.width, self.calib.height, params,
                                 baseline=self.calib.baseline)
        self.T_b_c = self.calib.extrinsics['T_base_left']
        self.T_c_b = inv_T(self.T_b_c)
        self.Ad_bc = adjoint(self.T_b_c)
        self.odom_frame = self.get_parameter('odom_frame').value
        self.base_frame = self.calib.frames['base']
        self.bridge = CvBridge()

        ns = self.get_parameter('input_namespace').value.rstrip('/')
        sub_img = message_filters.Subscriber(self, Image, f'{ns}/left/image_rect', qos_profile=QOS)
        sub_depth = message_filters.Subscriber(self, Image, f'{ns}/depth', qos_profile=QOS)
        subs = [sub_img, sub_depth]
        if params.stereo_check:
            subs.append(message_filters.Subscriber(self, Image, f'{ns}/right/image_rect', qos_profile=QOS))
        self.inputs = ' + '.join(sb.topic for sb in subs)
        self.sync = message_filters.TimeSynchronizer(subs, 10)
        self.sync.registerCallback(self._pair)
        self.pub_odom = self.create_publisher(Odometry, self.get_parameter('output_topic').value, 20)
        self.pub_path = self.create_publisher(Path, self.get_parameter('path_topic').value, 2)
        self.path = Path()
        self.path.header.frame_id = self.odom_frame
        self.path_step = float(self.get_parameter('path_min_step').value)
        self.cov_pose = np.zeros((6, 6))

        self.lock = threading.Lock()
        self.pending = None
        self.event = threading.Event()
        self.running = True
        self.stats = dict(frames=0, ok=0, inliers=0, ms=0.0, kf=0, fails=[])
        threading.Thread(target=self._loop, daemon=True).start()
        self.create_timer(10.0, self._report)
        self.get_logger().info(f'odometrie visuelle : repere "{self.odom_frame}" = {self.base_frame} au demarrage ; '
                               f'camera gauche dans {self.base_frame} : t={np.round(self.T_b_c[:3, 3], 3)} m')

    def _pair(self, img, depth, right=None):
        with self.lock:
            self.pending = (img, depth, right)
        self.event.set()

    def _loop(self):
        while self.running:
            if not self.event.wait(timeout=0.5):
                continue
            with self.lock:
                pair, self.pending = self.pending, None
                self.event.clear()
            if pair is None:
                continue
            try:
                self._process(*pair)
            except Exception as e:
                if self.running and rclpy.ok():
                    self.get_logger().error(f'erreur VO : {e!r}')

    def _process(self, img_msg, depth_msg, right_msg=None):
        t0 = time.perf_counter()
        stamp = img_msg.header.stamp
        t = stamp.sec + stamp.nanosec * 1e-9
        gray = self.bridge.imgmsg_to_cv2(img_msg, 'mono8')
        depth = self.bridge.imgmsg_to_cv2(depth_msg, '32FC1')
        right = self.bridge.imgmsg_to_cv2(right_msg, 'mono8') if right_msg is not None else None
        r = self.vo.process(t, gray, depth, right)
        if r is None:
            return
        # camera -> base_link : T_odom_b = T_b_c T_c0_c T_c_b  (odom = base_link initial)
        T_odom_b = self.T_b_c @ r.T_w_c @ self.T_c_b
        T_rel_b = self.T_b_c @ r.T_rel @ self.T_c_b
        msg = Odometry()
        msg.header.stamp = stamp
        msg.header.frame_id = self.odom_frame
        msg.child_frame_id = self.base_frame
        fill_pose(msg.pose.pose, T_odom_b)
        cov_twist = np.zeros((6, 6))
        if r.ok and r.cov_rel is not None and r.dt > 0:
            cov_b = self.Ad_bc @ r.cov_rel @ self.Ad_bc.T
            A = adjoint(T_odom_b)
            self.cov_pose = self.cov_pose + A @ cov_b @ A.T          # incertitude cumulee (indicative)
            v = T_rel_b[:3, 3] / r.dt
            w = so3_log(T_rel_b[:3, :3]) / r.dt
            msg.twist.twist.linear.x, msg.twist.twist.linear.y, msg.twist.twist.linear.z = (float(x) for x in v)
            msg.twist.twist.angular.x, msg.twist.twist.angular.y, msg.twist.twist.angular.z = (float(x) for x in w)
            cov_twist = cov_b / r.dt ** 2
            msg.twist.covariance = [float(x) for x in cov_twist.ravel()]
        else:
            cov = [0.0] * 36
            cov[0] = -1.0                                              # mesure relative invalide
            msg.twist.covariance = cov
        msg.pose.covariance = [float(x) for x in self.cov_pose.ravel()]
        self.pub_odom.publish(msg)
        self._update_path(stamp, msg.pose.pose, T_odom_b)

        s = self.stats
        s['frames'] += 1
        s['ok'] += int(r.ok)
        s['inliers'] += r.n_inliers
        s['kf'] += int(r.keyframe)
        s['ms'] += (time.perf_counter() - t0) * 1000.0
        if not r.ok:
            s['fails'].append(r.status)

    def _update_path(self, stamp, pose, T):
        last = self.path.poses[-1].pose.position if self.path.poses else None
        if last is not None and np.linalg.norm(T[:3, 3] - [last.x, last.y, last.z]) < self.path_step:
            return
        ps = PoseStamped()
        ps.header.stamp = stamp
        ps.header.frame_id = self.odom_frame
        ps.pose = pose
        self.path.poses.append(ps)
        if len(self.path.poses) > 20000:
            self.path.poses = self.path.poses[::2]
        self.path.header.stamp = stamp
        self.pub_path.publish(self.path)

    def _report(self):
        s = self.stats
        if not s['frames']:
            self.get_logger().info(f'en attente de {self.inputs} (stereo_node lance ?)')
            return
        n = s['frames']
        p = self.path.poses[-1].pose.position if self.path.poses else None
        pos = f'({p.x:.1f}, {p.y:.1f}, {p.z:.1f}) m' if p else '-'
        msg = (f'10 s : {n} images ({s["ms"] / n:.0f} ms), {100 * s["ok"] / n:.0f} % reussies, '
               f'{s["inliers"] / max(s["ok"], 1):.0f} inliers, {s["kf"]} images-cles, position {pos}')
        if s['fails']:
            msg += f' ; echecs : {s["fails"][:3]}'
            self.get_logger().warn(msg)
        else:
            self.get_logger().info(msg)
        self.stats = dict(frames=0, ok=0, inliers=0, ms=0.0, kf=0, fails=[])

    def destroy_node(self):
        self.running = False
        self.event.set()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = VisualOdometryNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
