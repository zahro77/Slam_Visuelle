"""
trajectory_evaluator_node : mesure la qualite des odometries par rapport a la verite terrain d'Isaac.

Verite : TF world -> chassis publiee par Isaac (pose exacte dans le vrai repere world ; /suv/odom est
relatif au point de depart) -> base_link via l'extrinseque T_chassis_base. ground_truth:=odom pour
utiliser /suv/odom a la place.
Estimations (parametre `estimates` = "nom:topic") : alignees sur la verite a leur premier message
(meme pose de depart), puis comparees en continu :
  ATE   erreur de position RMS (m)            derive  erreur finale / distance parcourue (%)
  RPE   erreur relative sur 10 m de trajet (%) lacet   erreur de cap actuelle (deg)
Publie en repere world : /ground_truth/path et /<nom>/path_world (superposables dans RViz).
display_anchor:=<nom> (+ display_frame:=slam_map) : affichage dans le repere de cette estimation a la place :
sa trajectoire y est tracee telle quelle et c'est la verite qui est ramenee sur son point de depart. La
verite ne sert alors qu'a la comparaison ; le repere affiche est celui de l'estimation.
Affiche un bilan toutes les 10 s et un bilan final a l'arret (Ctrl+C).
"""
import bisect

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from tf2_msgs.msg import TFMessage

from stereovision.calibration import StereoCalibration, pose_to_T
from stereovision.lie import inv_T, so3_exp, so3_log, yaw_of
from stereovision.ros_utils import resolve_calibration_file
from stereovision.visual_odometry_node import fill_pose

QOS = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)


def odom_to_T(msg):
    p, q = msg.pose.pose.position, msg.pose.pose.orientation
    return pose_to_T((p.x, p.y, p.z), (q.x, q.y, q.z, q.w))


class Track:
    def __init__(self, name, frame='world'):
        self.name = name
        self.align = None
        self.pending = []
        self.samples = []          # (t, T_gt, T_est_aligne, distance cumulee)
        self.sq_err = 0.0
        self.rpe = []
        self.path = Path()
        self.path.header.frame_id = frame


class TrajectoryEvaluator(Node):

    def __init__(self):
        super().__init__('trajectory_evaluator_node')
        self.declare_parameter('calibration_file', '')
        self.declare_parameter('ground_truth', 'tf')            # 'tf' (world->chassis) ou 'odom'
        self.declare_parameter('ground_truth_topic', '')
        self.declare_parameter('estimates', ['stereo:/stereo/odom', 'imu_stereo:/imu_stereo/odom'])
        self.declare_parameter('rpe_distance', 10.0)
        self.declare_parameter('world_frame', 'world')
        self.declare_parameter('display_frame', '')             # vide : world_frame
        self.declare_parameter('display_anchor', '')            # nom d'estimation : affichage dans son repere
        calib = StereoCalibration.from_yaml(resolve_calibration_file(self.get_parameter('calibration_file').value))
        self.T_ch_b = calib.extrinsics['T_chassis_base']
        self.rpe_d = float(self.get_parameter('rpe_distance').value)
        self.world = self.get_parameter('world_frame').value
        self.anchor = self.get_parameter('display_anchor').value
        self.frame = self.get_parameter('display_frame').value or self.world
        self.D = None if self.anchor else np.eye(4)              # repere affiche <- world
        self.gt_t, self.gt_T, self.gt_dist = [], [], []
        self.gt_path = Path()
        self.gt_path.header.frame_id = self.frame
        self.chassis_frame = calib.frames['chassis']
        if self.get_parameter('ground_truth').value == 'odom':
            gt_topic = self.get_parameter('ground_truth_topic').value or calib.topics['ground_truth_odom']
            self.create_subscription(Odometry, gt_topic, lambda m: self._gt(m.header.stamp, odom_to_T(m)), QOS)
        else:
            gt_topic = f'/tf ({self.world} -> {self.chassis_frame})'
            self.create_subscription(TFMessage, '/tf', self._tf_cb,
                                     QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE))
        self.pub_gt_path = self.create_publisher(Path, '/ground_truth/path', 2)
        self.tracks = {}
        self.pubs = {}
        for spec in self.get_parameter('estimates').value:
            name, topic = spec.split(':', 1)
            self.tracks[name] = Track(name, self.frame)
            self.pubs[name] = self.create_publisher(Path, f'/{name}/path_world', 2)
            self.create_subscription(Odometry, topic, lambda m, n=name: self._est_cb(n, m), QOS)
        self.create_timer(10.0, self._report)
        self.get_logger().info(f'verite terrain {gt_topic} ; estimations {list(self.tracks)}')

    # ------------------------------------------------------------------ verite
    def _tf_cb(self, msg):
        for tf in msg.transforms:
            if tf.header.frame_id == self.world and tf.child_frame_id == self.chassis_frame:
                tr, q = tf.transform.translation, tf.transform.rotation
                self._gt(tf.header.stamp, pose_to_T((tr.x, tr.y, tr.z), (q.x, q.y, q.z, q.w)))

    def _gt(self, stamp, T_world_chassis):
        t = stamp.sec + stamp.nanosec * 1e-9
        if self.gt_t and t <= self.gt_t[-1]:
            if t < self.gt_t[-1] - 1.0:
                self.get_logger().warn('temps simule revenu en arriere : remise a zero de l\'evaluation')
                self._reset()
            return
        T = T_world_chassis @ self.T_ch_b
        d = self.gt_dist[-1] + np.linalg.norm(T[:3, 3] - self.gt_T[-1][:3, 3]) if self.gt_T else 0.0
        self.gt_t.append(t)
        self.gt_T.append(T)
        self.gt_dist.append(d)
        if self.D is not None:
            self._append_path(self.gt_path, stamp, T, self.pub_gt_path)
        for tr in self.tracks.values():
            self._flush(tr)

    def _reset(self):
        self.gt_t, self.gt_T, self.gt_dist = [], [], []
        self.gt_path.poses = []
        for name in self.tracks:
            self.tracks[name] = Track(name, self.frame)
        self.D = None if self.anchor else np.eye(4)

    def _gt_at(self, t):
        i = bisect.bisect_left(self.gt_t, t)
        if i <= 0 or i >= len(self.gt_t):
            return None
        t0, t1 = self.gt_t[i - 1], self.gt_t[i]
        s = (t - t0) / (t1 - t0)
        A, B = self.gt_T[i - 1], self.gt_T[i]
        T = np.eye(4)
        T[:3, :3] = A[:3, :3] @ so3_exp(s * so3_log(A[:3, :3].T @ B[:3, :3]))
        T[:3, 3] = (1 - s) * A[:3, 3] + s * B[:3, 3]
        d = (1 - s) * self.gt_dist[i - 1] + s * self.gt_dist[i]
        return T, d

    # ------------------------------------------------------------------ estimations
    def _est_cb(self, name, msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        tr = self.tracks[name]
        tr.pending.append((t, odom_to_T(msg), msg.header.stamp))
        self._flush(tr)

    def _flush(self, tr):
        while tr.pending and self.gt_t and tr.pending[0][0] <= self.gt_t[-1]:
            t, T_est, stamp = tr.pending.pop(0)
            g = self._gt_at(t)
            if g is None:
                continue
            T_gt, d = g
            if tr.align is None:
                tr.align = T_gt @ inv_T(T_est)
                if tr.name == self.anchor:
                    self._set_anchor(tr.align)
            Ta = tr.align @ T_est
            tr.samples.append((t, T_gt, Ta, d))
            tr.sq_err += float(np.sum((Ta[:3, 3] - T_gt[:3, 3]) ** 2))
            self._rpe(tr)
            if self.D is not None:
                self._append_path(tr.path, stamp, Ta, self.pubs[tr.name])
        if len(tr.pending) > 2000:
            tr.pending = tr.pending[-2000:]

    def _rpe(self, tr):
        t, Tg, Te, d = tr.samples[-1]
        target = d - self.rpe_d
        if target < 0:
            return
        ds = [s[3] for s in tr.samples[-4000:]]
        j = bisect.bisect_left(ds, target)
        if j >= len(ds):
            return
        _, Tg0, Te0, d0 = tr.samples[len(tr.samples) - len(ds) + j]
        if d - d0 < 0.5 * self.rpe_d:
            return
        rel_g = inv_T(Tg0) @ Tg
        rel_e = inv_T(Te0) @ Te
        tr.rpe.append(np.linalg.norm(rel_e[:3, 3] - rel_g[:3, 3]) / (d - d0))

    def _set_anchor(self, align):
        """Repere affiche = repere de l'estimation d'ancrage : D = align^-1 (D @ T_aligne = T_estime).
        La verite et les estimations deja recues sont retracees dans ce repere."""
        self.D = inv_T(align)
        self.gt_path.poses = []
        for t, T in zip(self.gt_t, self.gt_T):
            self._append_path(self.gt_path, rclpy.time.Time(seconds=t).to_msg(), T, None)
        if self.gt_path.poses:
            self.pub_gt_path.publish(self.gt_path)
        for tr in self.tracks.values():                    # estimations deja alignees avant l'ancre
            tr.path.poses = []
            for t, _, Ta, _ in tr.samples:
                self._append_path(tr.path, rclpy.time.Time(seconds=t).to_msg(), Ta, None)
            if tr.path.poses:
                self.pubs[tr.name].publish(tr.path)
        self.get_logger().info(f'affichage dans le repere de "{self.anchor}" ({self.frame})')

    def _append_path(self, path, stamp, T, pub):
        T = self.D @ T
        if path.poses:
            last = path.poses[-1].pose.position
            if np.linalg.norm(T[:3, 3] - [last.x, last.y, last.z]) < 0.2:
                return
        ps = PoseStamped()
        ps.header.stamp = stamp
        ps.header.frame_id = self.frame
        fill_pose(ps.pose, T)
        path.poses.append(ps)
        if len(path.poses) > 20000:
            path.poses = path.poses[::2]
        path.header.stamp = stamp
        if pub is not None:
            pub.publish(path)

    # ------------------------------------------------------------------ bilans
    def metrics(self, tr):
        if len(tr.samples) < 2:
            return None
        t, Tg, Te, d = tr.samples[-1]
        n = len(tr.samples)
        err = float(np.linalg.norm(Te[:3, 3] - Tg[:3, 3]))
        yaw = np.degrees(np.angle(np.exp(1j * (yaw_of(Te[:3, :3]) - yaw_of(Tg[:3, :3])))))
        return dict(n=n, dist=d - tr.samples[0][3], ate=np.sqrt(tr.sq_err / n), err=err,
                    drift=100 * err / max(d - tr.samples[0][3], 1e-6),
                    rpe=100 * float(np.mean(tr.rpe[-500:])) if tr.rpe else float('nan'), yaw=yaw)

    def summary_lines(self):
        lines = []
        for tr in self.tracks.values():
            m = self.metrics(tr)
            if m is None:
                lines.append(f'{tr.name:11s} : pas encore de donnees')
                continue
            lines.append(f'{tr.name:11s} : {m["dist"]:7.1f} m parcourus | erreur actuelle {m["err"]:6.2f} m '
                         f'(derive {m["drift"]:5.2f} %) | ATE {m["ate"]:6.2f} m | RPE{self.rpe_d:.0f}m '
                         f'{m["rpe"]:5.2f} % | lacet {m["yaw"]:+6.2f} deg')
        return lines

    def _report(self):
        if not self.gt_t:
            self.get_logger().info('en attente de la verite terrain')
            return
        for line in self.summary_lines():
            self.get_logger().info(line)


def main(args=None):
    rclpy.init(args=args)
    node = TrajectoryEvaluator()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        print('\n===== BILAN FINAL (odometrie vs verite terrain Isaac) =====')
        for line in node.summary_lines():
            print(line)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
