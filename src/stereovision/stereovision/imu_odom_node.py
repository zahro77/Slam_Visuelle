"""
imu_odom_node : fusion IMU + odometrie visuelle stereo par ESKF (voir eskf.py).

Entrees : /suv/imu/data_raw (240 Hz, repere imu_link)  +  /stereo/odom (visual_odometry_node)
Sorties :
  /imu_stereo/odom        nav_msgs/Odometry a 50 Hz, repere "imu_stereo_odom" (= base_link a
                          l'initialisation), child base_link ; twist dans base_link
  /imu_stereo/path        nav_msgs/Path
  /imu_stereo/accel_bias, /imu_stereo/gyro_bias   geometry_msgs/Vector3Stamped (diagnostic)

Gestion du temps : la VO arrive avec ~0.1 s de retard. Le filtre "coeur" n'avance qu'avec les
echantillons IMU anterieurs a la mesure VO a traiter (ou plus vieux que `max_latency`), puis la
sortie est extrapolee jusqu'au dernier echantillon IMU (propagation nominale). Les mesures sont
donc toujours appliquees a leur instant exact, sans re-calcul.

Initialisation : vehicule immobile pendant `init_duration` (roulis/tangage par l'accelerometre,
biais gyro par la moyenne). Si le vehicule roule deja, initialisation degradee apres `init_timeout`.

Pre-filtre IMU : l'accelerometre simule contient une gigue du solveur physique a 120 Hz (Nyquist
du pas de 240 Hz, signe alterne a chaque pas, ~0.5 m/s2). On moyenne `imu_average` echantillons
(4 -> increments a 60 Hz) : la gigue s'annule, la dynamique d'une voiture (< 10 Hz) est intacte.
L'arret (ZUPT) exige IMU immobile ET vitesse visuelle ~0 : l'IMU seule confond arret et vitesse
constante.
"""
import collections

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped, Vector3Stamped
from nav_msgs.msg import Odometry, Path
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu
from tf2_ros import TransformBroadcaster

from stereovision.calibration import StereoCalibration, pose_to_T
from stereovision.eskf import ESKF, ImuNoise, VehicleMode
from stereovision.imm import IMMFilter
from stereovision.lie import adjoint, inv_T, make_T, rot_to_quat
from stereovision.ros_utils import resolve_calibration_file
from stereovision.visual_odometry_node import fill_pose

IMU_QOS = QoSProfile(depth=400, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
VO_QOS = QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)


def stamp_s(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class ImuOdomNode(Node):

    def __init__(self):
        super().__init__('imu_odom_node')
        P = self.declare_parameter
        P('calibration_file', '')
        P('imu_topic', '')
        P('vo_topic', '/stereo/odom')
        P('odom_frame', 'imu_stereo_odom')
        P('imu_average', 4)
        P('gravity', 9.81)
        P('accel_body_derivative', True)            # IMU Isaac Sim : terme centripete w x v absent (voir eskf.py)
        P('acc_noise_density', 0.015)               # mesure (gigue physique), spec capteur 1.7e-3
        P('gyro_noise_density', 3.0e-4)
        P('acc_random_walk', 3.0e-4)
        P('gyro_random_walk', 2.0e-5)
        P('noise_inflation', 1.5)
        P('init_duration', 1.0)
        P('init_timeout', 5.0)
        P('max_latency', 0.4)
        P('vo_max_gap', 0.5)
        P('vo_cov_scale', 1.0)
        P('vo_min_sigma_t', 0.005)
        P('vo_min_sigma_r_deg', 0.5)
        P('zupt_max_vo_speed', 0.05)
        P('use_nhc', True)                       # modele de vehicule (contrainte a l'essieu arriere)
        P('nhc_point', [-1.25, 0.0, 0.33])       # centre de l'essieu arriere dans base_link (m)
        P('nhc_rate', 20.0)
        # mode "adherence" : bicyclette cinematique, v_lat = slip_coef * a_y, sigma = lat + lat_per_ay |a_y|
        P('grip_sigma_lat', 0.1)
        P('grip_sigma_lat_per_ay', 0.0)
        P('grip_sigma_vert', 0.03)
        P('grip_slip_coef', 0.0)
        # IMM : 2e mode "derapage" (contrainte relachee, dynamique non modelisee)
        P('use_imm', False)
        P('skid_sigma_lat', 2.0)
        P('skid_sigma_vert', 0.3)
        P('skid_extra_acc_std', 3.0)
        P('imm_p_grip_to_skid', 0.01)            # par cycle IMM (= par mesure VO)
        P('imm_p_skid_to_grip', 0.10)
        P('use_zupt', True)
        P('shock_baseline_std', 8.0)   # m/s^2 : au-dela de la dispersion normale (freinage, gigue) = choc
        P('shock_gain', 1.0)           # au-dela : choc / vibration non modelises -> bruit de vitesse ajoute
        P('vo_reject_recovery', 3)     # rejets VO consecutifs -> le filtre se declare incertain (reprise)
        P('recovery_sigma_v', 1.0)     # m/s
        P('recovery_sigma_att_deg', 2.0)
        P('publish_tf', False)
        g = lambda n: self.get_parameter(n).value          # noqa: E731

        self.calib = StereoCalibration.from_yaml(resolve_calibration_file(g('calibration_file')))
        self.T_b_i = self.calib.extrinsics['T_base_imu']
        self.T_i_b = inv_T(self.T_b_i)
        self.Ad_ib = adjoint(self.T_i_b)
        self.r_nhc_i = (self.T_i_b @ np.append(np.array(g('nhc_point'), float), 1.0))[:3]
        self.base_frame = self.calib.frames['base']
        self.odom_frame = g('odom_frame')
        noise = ImuNoise(g('acc_noise_density'), g('gyro_noise_density'), g('acc_random_walk'),
                         g('gyro_random_walk'), g('noise_inflation'))
        self.grip = VehicleMode('adherence', g('grip_sigma_lat'), g('grip_sigma_lat_per_ay'), g('grip_sigma_vert'),
                                g('grip_slip_coef'), 0.0)
        self.skid = VehicleMode('derapage', g('skid_sigma_lat'), 0.0, g('skid_sigma_vert'), 0.0,
                                g('skid_extra_acc_std'))
        self.use_imm = g('use_imm')
        p01, p10 = g('imm_p_grip_to_skid'), g('imm_p_skid_to_grip')
        self.imm_transition = ((1.0 - p01, p01), (p10, 1.0 - p10))
        self.filter_args = (noise, g('gravity'), g('accel_body_derivative'))
        self.f = self._make_filter()
        self.max_latency = g('max_latency')
        self.vo_max_gap = g('vo_max_gap')
        self.vo_cov_scale = g('vo_cov_scale')
        self.vo_min_var = np.array([g('vo_min_sigma_t') ** 2] * 3 + [np.radians(g('vo_min_sigma_r_deg')) ** 2] * 3)
        self.use_nhc, self.use_zupt = g('use_nhc'), g('use_zupt')
        self.nhc_period = 1.0 / g('nhc_rate')
        self.init_duration, self.init_timeout = g('init_duration'), g('init_timeout')
        self.n_avg = max(1, int(g('imu_average')))
        self.zupt_vo_speed = g('zupt_max_vo_speed')
        self.shock_base_var = g('shock_baseline_std') ** 2
        self.shock_gain = g('shock_gain')
        self.vo_reject_recovery = int(g('vo_reject_recovery'))
        self.recovery_sig = (g('recovery_sigma_v'), np.radians(g('recovery_sigma_att_deg')))
        self.vo_rej_streak = 0
        self.acc_sum = None

        self.imu_buf = collections.deque()                  # (t, acc, gyro, var) non encore integres au coeur
        self.init_buf = []
        self.first_imu_t = None
        self.vo_queue = collections.deque()
        self.last_vo = None                                 # (t, T_odom_b) de la mesure VO precedente
        self.last_imu = None
        self.vo_speed = None                                # derniere vitesse visuelle (instant coeur)
        self.vo_speed_t = -1e9
        self.last_nhc_t = -1.0
        self.T_n_b0_inv = None
        self.core_recent = collections.deque(maxlen=60)     # derniers echantillons integres (detection d'arret)
        self.stats = dict(vo_ok=0, vo_rej=0, vo_skip=0, nhc=0, nhc_rej=0, zupt=0, shocks=0, recoveries=0, skid=0)

        imu_topic = g('imu_topic') or self.calib.topics['imu']
        self.create_subscription(Imu, imu_topic, self._imu_cb, IMU_QOS)
        self.create_subscription(Odometry, g('vo_topic'), self._vo_cb, VO_QOS)
        self.pub_odom = self.create_publisher(Odometry, '/imu_stereo/odom', 20)
        self.pub_path = self.create_publisher(Path, '/imu_stereo/path', 2)
        self.pub_ba = self.create_publisher(Vector3Stamped, '/imu_stereo/accel_bias', 5)
        self.pub_bg = self.create_publisher(Vector3Stamped, '/imu_stereo/gyro_bias', 5)
        self.tf_pub = TransformBroadcaster(self) if g('publish_tf') else None
        self.path = Path()
        self.path.header.frame_id = self.odom_frame
        self.create_timer(10.0, self._report)
        self.get_logger().info(f'fusion IMU ({imu_topic}) + VO ({g("vo_topic")}) ; IMU dans {self.base_frame} : '
                               f't={np.round(self.T_b_i[:3, 3], 3)} m ; contrainte voiture au point '
                               f'{g("nhc_point")} m ; attente de {self.init_duration:.1f} s a l\'arret...')

    def _make_filter(self):
        if self.use_imm:
            return IMMFilter(*self.filter_args, modes=(self.grip, self.skid), transition=self.imm_transition)
        return ESKF(*self.filter_args, mode=self.grip)

    # ------------------------------------------------------------------ IMU
    def _imu_cb(self, msg):
        a = np.array([msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z])
        w = np.array([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z])
        if self.acc_sum is None:
            self.acc_sum, self.acc_sq, self.gyro_sum, self.n_sum = np.zeros(3), np.zeros(3), np.zeros(3), 0
        self.acc_sum += a
        self.acc_sq += a * a
        self.gyro_sum += w
        self.n_sum += 1
        if self.n_sum < self.n_avg:
            return
        a, w = self.acc_sum / self.n_sum, self.gyro_sum / self.n_sum
        # dispersion des echantillons bruts dans la fenetre : choc / vibration que la moyenne ne decrit pas
        var = float(np.max(self.acc_sq / self.n_sum - a * a)) if self.n_sum > 1 else 0.0
        self.acc_sum = None
        self._sample(msg.header.stamp, a, w, var)

    def _sample(self, stamp, a, w, var=0.0):
        """Echantillon IMU moyenne (increment de vitesse / d'angle sur imu_average pas)."""
        t = stamp_s(stamp)
        if self.last_imu is not None and t <= self.last_imu[0]:
            if t < self.last_imu[0] - 1.0:                  # temps revenu en arriere : Stop/Play d'Isaac
                self.get_logger().warn('temps simule revenu en arriere : reinitialisation du filtre')
                self._reset()
            return
        self.last_imu = (t, a, w)
        if not self.f.initialized:
            self._try_init(t, a, w)
            return
        self.imu_buf.append((t, a, w, var))
        self._run_core(t)
        self._publish(stamp)

    def _reset(self):
        self.f = self._make_filter()
        self.imu_buf.clear()
        self.core_recent.clear()
        self.init_buf = []
        self.first_imu_t = None
        self.vo_queue.clear()
        self.last_vo = None
        self.last_imu = None
        self.acc_sum = None
        self.vo_speed = None
        self.T_n_b0_inv = None
        self.path.poses = []

    def _try_init(self, t, a, w):
        if self.first_imu_t is None:
            self.first_imu_t = t
        self.init_buf.append((t, a, w))
        self.init_buf = [s for s in self.init_buf if s[0] >= t - self.init_duration]
        if self.init_buf[-1][0] - self.init_buf[0][0] < 0.9 * self.init_duration:
            return
        A = np.array([s[1] for s in self.init_buf])
        Wg = np.array([s[2] for s in self.init_buf])
        static = self._is_static(A, Wg) and (self.vo_speed is None or self.vo_speed < 0.1)
        if not static and t - self.first_imu_t < self.init_timeout:
            return
        self.f.initialize(t, A.mean(0), Wg.mean(0), static=static)
        T_n_b0 = make_T(self.f.R, self.f.p) @ self.T_i_b
        self.T_n_b0_inv = inv_T(T_n_b0)
        self.last_vo = None
        if static:
            self.get_logger().info(f'filtre initialise (immobile) : biais gyro {np.round(self.f.bg, 4)} rad/s, '
                                   f'|a| = {np.linalg.norm(A.mean(0)):.3f} m/s2')
        else:
            self.get_logger().warn('vehicule en mouvement : initialisation degradee (biais gyro inconnu)')

    def _is_static(self, A, Wg):
        """IMU immobile (seuils = bruit mesure au repos x ~3, apres moyenne de 4 echantillons)."""
        return (np.linalg.norm(Wg.std(0)) < 0.012
                and np.linalg.norm(A.std(0)) < 0.45
                and abs(np.linalg.norm(A.mean(0)) - self.f.gravity) < 0.5)

    # ------------------------------------------------------------------ coeur du filtre
    def _advance(self, t_target):
        """Integre les echantillons IMU jusqu'a t_target (interpolation du dernier pas)."""
        f = self.f
        while self.imu_buf and self.imu_buf[0][0] <= t_target:
            ts, a, w, var = self.imu_buf.popleft()
            f.propagate(a, w, ts - f.t, self._shock_var(var))
            f.t = ts
            self.core_recent.append((ts, a, w))
            self._pseudo_measurements(ts)
        if self.imu_buf and t_target > f.t:
            ts, a, w, var = self.imu_buf[0]
            f.propagate(a, w, t_target - f.t, self._shock_var(var))
            f.t = t_target

    def _shock_var(self, var):
        """Variance d'acceleration non modelisee (m/s^2)^2 : 0 en conduite normale, grande lors d'un choc."""
        excess = var - self.shock_base_var
        if excess <= 0:
            return 0.0
        self.stats['shocks'] += 1
        return self.shock_gain * excess

    def _pseudo_measurements(self, t):
        if t - self.last_nhc_t < self.nhc_period:
            return
        self.last_nhc_t = t
        static = False
        vo_still = (self.vo_speed is not None and self.vo_speed < self.zupt_vo_speed
                    and abs(t - self.vo_speed_t) < 0.5)
        if self.use_zupt and vo_still and len(self.core_recent) >= 15:
            A = np.array([s[1] for s in self.core_recent][-15:])
            Wg = np.array([s[2] for s in self.core_recent][-15:])
            static = self._is_static(A, Wg)
            if static:
                self.f.update_zero_velocity(Wg.mean(0))
                self.stats['zupt'] += 1
        if self.use_nhc and not static:
            ok, _ = self.f.update_vehicle(self.r_nhc_i)
            self.stats['nhc' if ok else 'nhc_rej'] += 1

    def _run_core(self, t_now):
        while self.vo_queue and self.vo_queue[0][0] <= t_now:
            tv, T_odom_b, cov_twist, valid, spd = self.vo_queue.popleft()
            if tv < self.f.t:                               # trop vieille : deja depassee
                self.stats['vo_skip'] += 1
                continue
            self._advance(tv)
            if spd is not None:
                self.vo_speed, self.vo_speed_t = spd, tv
            self._vo_update(tv, T_odom_b, cov_twist, valid)
        self._advance(t_now - self.max_latency)

    def _vo_update(self, tv, T_odom_b, cov_twist, valid):
        prev = self.last_vo
        self.last_vo = (tv, T_odom_b)
        if prev is None or not valid or tv - prev[0] > self.vo_max_gap or tv - prev[0] <= 0:
            if prev is not None:
                self.stats['vo_skip'] += 1
            self.f.clone()
            return
        dt = tv - prev[0]
        T_rel_b = inv_T(prev[1]) @ T_odom_b                  # mouvement de base_link mesure par la VO
        T_rel_i = self.T_i_b @ T_rel_b @ self.T_b_i          # -> mouvement de l'IMU
        cov_b = cov_twist * dt * dt * self.vo_cov_scale
        cov_i = self.Ad_ib @ cov_b @ self.Ad_ib.T
        cov_i = cov_i + np.diag(self.vo_min_var)
        ok, _ = self.f.update_relative_pose(T_rel_i[:3, :3], T_rel_i[:3, 3], cov_i)
        self.stats['vo_ok' if ok else 'vo_rej'] += 1
        if self.use_imm:
            self.f.cycle()
            self.stats['skid'] += int(self.f.mu[1] > 0.5)
        self.vo_rej_streak = 0 if ok else self.vo_rej_streak + 1
        if self.vo_reject_recovery > 0 and self.vo_rej_streak >= self.vo_reject_recovery:
            # la vision contredit durablement le filtre (choc, glissade...) : il se declare incertain
            # en vitesse et en attitude, et la mesure suivante le recale
            self.f.inflate(*self.recovery_sig)
            self.vo_rej_streak = 0
            self.stats['recoveries'] += 1
        self.f.clone()

    def _vo_cb(self, msg):
        t = stamp_s(msg.header.stamp)
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        T = pose_to_T((p.x, p.y, p.z), (q.x, q.y, q.z, q.w))
        cov = np.array(msg.twist.covariance, float).reshape(6, 6)
        valid = cov[0, 0] > 0
        lin = msg.twist.twist.linear
        spd = float(np.linalg.norm([lin.x, lin.y, lin.z])) if valid else None
        if not self.f.initialized:
            self.vo_speed = spd
            return
        self.vo_queue.append((t, T, cov, valid, spd))

    # ------------------------------------------------------------------ sortie
    def _publish(self, stamp):
        f = self.f
        p, v, R = f.p.copy(), f.v.copy(), f.R.copy()
        t = f.t
        for ts, a, w, _ in self.imu_buf:                       # extrapolation jusqu'au dernier echantillon
            p, v, R = ESKF.propagate_nominal(p, v, R, f.ba, f.bg, a, w, ts - t, f.g, f.accel_body_derivative)
            t = ts
        w_i = (self.last_imu[2] - f.bg) if self.last_imu else np.zeros(3)
        T_n_b = make_T(R, p) @ self.T_i_b
        T_o_b = self.T_n_b0_inv @ T_n_b
        r_ib = self.T_i_b[:3, 3]
        v_base_n = v + R @ np.cross(w_i, r_ib)
        R_b = T_n_b[:3, :3]
        msg = Odometry()
        msg.header.stamp = stamp
        msg.header.frame_id = self.odom_frame
        msg.child_frame_id = self.base_frame
        fill_pose(msg.pose.pose, T_o_b)
        vb = R_b.T @ v_base_n
        wb = self.T_b_i[:3, :3] @ w_i
        msg.twist.twist.linear.x, msg.twist.twist.linear.y, msg.twist.twist.linear.z = (float(x) for x in vb)
        msg.twist.twist.angular.x, msg.twist.twist.angular.y, msg.twist.twist.angular.z = (float(x) for x in wb)
        Pc = np.zeros((6, 6))
        Pc[:3, :3] = f.P[0:3, 0:3]
        Pc[3:, 3:] = f.P[6:9, 6:9]
        msg.pose.covariance = [float(x) for x in Pc.ravel()]
        tw = np.zeros((6, 6))
        tw[:3, :3] = f.P[3:6, 3:6]
        tw[3:, 3:] = f.P[12:15, 12:15]
        msg.twist.covariance = [float(x) for x in tw.ravel()]
        self.pub_odom.publish(msg)
        if self.tf_pub is not None:
            tf = TransformStamped()
            tf.header = msg.header
            tf.child_frame_id = self.base_frame + '_imu_stereo'
            tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = (
                float(x) for x in T_o_b[:3, 3])
            q = rot_to_quat(T_o_b[:3, :3])
            tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z, tf.transform.rotation.w = (
                float(x) for x in q)
            self.tf_pub.sendTransform(tf)
        for pub, b in ((self.pub_ba, f.ba), (self.pub_bg, f.bg)):
            m = Vector3Stamped()
            m.header.stamp = stamp
            m.header.frame_id = 'imu_link'
            m.vector.x, m.vector.y, m.vector.z = (float(x) for x in b)
            pub.publish(m)
        self._update_path(msg)

    def _update_path(self, odom):
        pos = odom.pose.pose.position
        if self.path.poses:
            last = self.path.poses[-1].pose.position
            if np.hypot(np.hypot(pos.x - last.x, pos.y - last.y), pos.z - last.z) < 0.2:
                return
        ps = PoseStamped()
        ps.header = odom.header
        ps.pose = odom.pose.pose
        self.path.poses.append(ps)
        if len(self.path.poses) > 20000:
            self.path.poses = self.path.poses[::2]
        self.path.header.stamp = odom.header.stamp
        self.pub_path.publish(self.path)

    def _report(self):
        if not self.f.initialized:
            self.get_logger().info('en attente d\'initialisation (IMU recue ?)')
            return
        s, f = self.stats, self.f
        sd = f.std()
        speed = np.linalg.norm(f.v) * 3.6
        self.get_logger().info(
            f'10 s : VO {s["vo_ok"]} acceptees / {s["vo_rej"]} rejetees / {s["vo_skip"]} ignorees, '
            f'contrainte voiture {s["nhc"]} (+{s["nhc_rej"]} rej.), arret {s["zupt"]}, chocs {s["shocks"]}, '
            f'reprises {s["recoveries"]}, derapage {s["skid"]} ; '
            f'{speed:.1f} km/h ; biais acc {np.round(f.ba, 3)} gyro {np.round(f.bg, 4)} ; '
            f'incertitude pos {np.linalg.norm(sd[0:3]):.2f} m, lacet {np.degrees(sd[8]):.2f} deg')
        self.stats = dict(vo_ok=0, vo_rej=0, vo_skip=0, nhc=0, nhc_rej=0, zupt=0, shocks=0, recoveries=0, skid=0)


def main(args=None):
    rclpy.init(args=args)
    node = ImuOdomNode()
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
