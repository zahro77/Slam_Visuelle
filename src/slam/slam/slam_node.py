"""
slam_node : SLAM stereo du SUV (inspire d'ORB-SLAM3), sur l'odometrie fusionnee IMU + stereo.

Entrees
  /stereo/left/image_rect, /stereo/right/image_rect, /stereo/depth   (stereo_node, meme horodatage)
  /imu_stereo/odom   odometrie fusionnee (ESKF) : prediction de pose et facteurs relatifs du BA local

Traitement (thread de travail ; les images arrivant pendant un calcul sont ignorees sauf la plus recente)
  images-cles (distance / angle / temps parcourus selon l'odometrie) -> ORB + profondeur stereo verifiee ->
  suivi de la carte locale -> creation de points -> BA local (vision + facteurs odometriques) ->
  detection de boucle (sac de mots) + verification geometrique -> graphe de poses.

Sorties (repere map_frame = base_link a la 1re image-cle)
  /slam/odom       nav_msgs/Odometry  T_map_base = T_map_odom (correction SLAM) * T_odom_base, a la cadence
                   de l'odometrie
  /slam/path       nav_msgs/Path      poses optimisees des images-cles (+ pose courante)
  /slam/map        PointCloud2 xyzrgb carte dense en voxels (reconstruite apres une boucle)
  /slam/landmarks  PointCloud2 xyz    points de carte ORB
  /slam/grid       nav_msgs/OccupancyGrid  grille 2D (obstacles 0,3 a 2,5 m au-dessus du sol)
  /slam/loops      visualization_msgs/MarkerArray  aretes de fermeture de boucle
  TF map_frame -> pose_frame ("slam_base_link") : pose estimee du vehicule (suivi de vue dans RViz)
  TF statique world -> map_frame seulement si publish_world_tf (defaut false) : lit la VERITE d'Isaac a la
  1re image-cle pour superposer la carte au monde simule (affichage) ; jamais utilisee par le SLAM
Service
  ~/save_map (std_srvs/Trigger)  ecrit la carte (npz) + la grille (pgm/yaml) dans save_directory
"""
import os
import threading
import time
from bisect import bisect_left
from collections import deque
from dataclasses import fields

import cv2
import message_filters
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Point, PoseStamped, TransformStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, PointCloud2
from std_msgs.msg import Header
from std_srvs.srv import Trigger
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformBroadcaster, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from slam.keyframe import SlamParams
from slam.mapping import OccupancyGrid2D, VoxelMap
from slam.slam_system import SlamSystem
from slam.vocabulary import Vocabulary
from stereovision.calibration import StereoCalibration, pose_to_T
from stereovision.lie import inv_T, rot_to_quat, so3_exp, so3_log
from stereovision.ros_utils import make_point_cloud, resolve_calibration_file, transform_to_T

QOS = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
LATCHED = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)


def fill_pose(msg_pose, T):
    q = rot_to_quat(T[:3, :3])
    msg_pose.position.x, msg_pose.position.y, msg_pose.position.z = (float(x) for x in T[:3, 3])
    msg_pose.orientation.x, msg_pose.orientation.y, msg_pose.orientation.z, msg_pose.orientation.w = (
        float(x) for x in q)


def interpolate_T(Ta, Tb, a):
    """Interpolation de pose (lineaire en translation, geodesique en rotation), a dans [0, 1]."""
    T = np.eye(4)
    T[:3, :3] = Ta[:3, :3] @ so3_exp(a * so3_log(Ta[:3, :3].T @ Tb[:3, :3]))
    T[:3, 3] = (1 - a) * Ta[:3, 3] + a * Tb[:3, 3]
    return T


class SlamNode(Node):

    def __init__(self):
        super().__init__('slam_node')
        self.declare_parameter('calibration_file', '')
        self.declare_parameter('vocabulary_file', '')
        self.declare_parameter('input_namespace', '/stereo')
        self.declare_parameter('odom_topic', '/imu_stereo/odom')
        self.declare_parameter('map_frame', 'slam_map')
        self.declare_parameter('world_frame', 'world')
        self.declare_parameter('publish_world_tf', False)      # True : calage world <- verite (affichage)
        self.declare_parameter('pose_frame', 'slam_base_link')  # TF map -> pose estimee ('' : aucune)
        # TF map -> world qui accroche l'arbre d'Isaac (capteurs, nuages) a la pose ESTIMEE : voir _attach_tree
        self.declare_parameter('attach_sensor_tree', True)
        self.declare_parameter('odom_max_gap', 0.05)            # s : ecart max image <-> odometrie interpolee
        self.declare_parameter('map_period', 3.0)               # s : publication carte / grille
        self.declare_parameter('publish_grid', True)
        self.declare_parameter('grid_period', 6.0)
        self.declare_parameter('save_directory', '')
        d = SlamParams()
        for f in fields(SlamParams):
            self.declare_parameter(f.name, getattr(d, f.name))
        gp = self.get_parameter
        self.calib = StereoCalibration.from_yaml(resolve_calibration_file(gp('calibration_file').value))
        self.params = SlamParams(**{f.name: gp(f.name).value for f in fields(SlamParams)})
        voc_file = gp('vocabulary_file').value or self._default_vocabulary()
        voc = None
        if voc_file and os.path.exists(voc_file):
            voc = Vocabulary.load(voc_file)
        else:
            self.get_logger().warn(f'vocabulaire introuvable ({voc_file!r}) : fermeture de boucle desactivee')
        self.T_b_c = self.calib.extrinsics['T_base_left']
        self.base_frame = self.calib.frames['base']
        self.map_frame = gp('map_frame').value
        self.world_frame = gp('world_frame').value
        self.slam = SlamSystem(self.calib.K_rect, self.calib.baseline, self.params, voc, self.T_b_c,
                               log=self.get_logger().info)
        self.voxels = VoxelMap(self.params.voxel_size)
        self.grid_builder = OccupancyGrid2D(self.params.grid_resolution, self.params.grid_min_height,
                                            self.params.grid_max_height, self.params.cloud_max_depth)
        self.bridge = CvBridge()
        self.odom_gap = float(gp('odom_max_gap').value)
        self.save_dir = os.path.expanduser(gp('save_directory').value or '~/slam_ws/maps')

        # odometrie : tampon (t, T_odom_base)
        self.odom_lock = threading.Lock()
        self.odom_t = deque(maxlen=2000)
        self.odom_T = deque(maxlen=2000)
        self.create_subscription(Odometry, gp('odom_topic').value, self._on_odom, 50)

        ns = gp('input_namespace').value.rstrip('/')
        subs = [message_filters.Subscriber(self, Image, f'{ns}/left/image_rect', qos_profile=QOS),
                message_filters.Subscriber(self, Image, f'{ns}/right/image_rect', qos_profile=QOS),
                message_filters.Subscriber(self, Image, f'{ns}/depth', qos_profile=QOS)]
        self.inputs = ' + '.join(s.topic for s in subs) + ' + ' + gp('odom_topic').value
        self.sync = message_filters.TimeSynchronizer(subs, 10)
        self.sync.registerCallback(self._on_images)

        self.pub_odom = self.create_publisher(Odometry, '/slam/odom', 20)
        self.pub_path = self.create_publisher(Path, '/slam/path', 2)
        self.pub_map = self.create_publisher(PointCloud2, '/slam/map', LATCHED)
        self.pub_lm = self.create_publisher(PointCloud2, '/slam/landmarks', LATCHED)
        self.pub_grid = self.create_publisher(OccupancyGrid, '/slam/grid', LATCHED)
        self.pub_loops = self.create_publisher(MarkerArray, '/slam/loops', LATCHED)
        self.create_service(Trigger, '~/save_map', self._on_save)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.static_tf = StaticTransformBroadcaster(self)
        self.publish_world_tf = bool(gp('publish_world_tf').value)
        self.world_tf_done = False
        self.pose_frame = gp('pose_frame').value
        self.attach_tree = bool(gp('attach_sensor_tree').value) and not self.publish_world_tf
        self.tf_pub = TransformBroadcaster(self) if (self.pose_frame or self.attach_tree) else None

        self.lock = threading.Lock()
        self.pending = None
        self.event = threading.Event()
        self.running = True
        self.map_dirty = False
        self.map_version_built = 0
        self.kf_in_voxels = 0
        self.stats = dict(frames=0, kf=0, skipped_no_odom=0)
        self.last_loop = None
        threading.Thread(target=self._worker, daemon=True).start()
        threading.Thread(target=self._map_worker, args=(float(gp('map_period').value),
                                                        float(gp('grid_period').value),
                                                        bool(gp('publish_grid').value)), daemon=True).start()
        self.create_timer(10.0, self._report)
        self.get_logger().info(
            f'SLAM : repere "{self.map_frame}" = {self.base_frame} a la 1re image-cle ; images-cles tous les '
            f'{self.params.kf_min_distance} m / {self.params.kf_min_angle_deg} deg ; BA local '
            f'{self.params.ba_window} images-cles (facteurs odometriques '
            f'{"oui" if self.params.odom_factors else "non"})'
            f' ; boucles {"oui" if voc is not None else "non"}')

    @staticmethod
    def _default_vocabulary():
        try:
            from ament_index_python.packages import get_package_share_directory
            return os.path.join(get_package_share_directory('slam'), 'config', 'orb_vocabulary.npz')
        except Exception:
            return os.path.join(os.path.dirname(__file__), '..', 'config', 'orb_vocabulary.npz')

    # ------------------------------------------------------------------ odometrie
    def _on_odom(self, msg):
        st = msg.header.stamp
        t = st.sec + st.nanosec * 1e-9
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        T = pose_to_T((p.x, p.y, p.z), (q.x, q.y, q.z, q.w))
        with self.odom_lock:
            if self.odom_t and t <= self.odom_t[-1]:
                if t < self.odom_t[-1] - 1.0:                  # retour en arriere (rejeu) : on repart
                    self.odom_t.clear()
                    self.odom_T.clear()
                else:
                    return
            self.odom_t.append(t)
            self.odom_T.append(T)
        T_mo = self.slam.T_map_odom
        if T_mo is None:
            return
        out = Odometry()
        out.header.stamp = st
        out.header.frame_id = self.map_frame
        out.child_frame_id = self.base_frame
        fill_pose(out.pose.pose, T_mo @ T)
        out.twist = msg.twist
        self.pub_odom.publish(out)
        if self.attach_tree:
            self._attach_tree(st, T_mo @ T)
        if self.pose_frame:
            tf = TransformStamped()
            tf.header.stamp = st
            tf.header.frame_id = self.map_frame
            tf.child_frame_id = self.pose_frame
            p = out.pose.pose.position
            tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = p.x, p.y, p.z
            tf.transform.rotation = out.pose.pose.orientation
            self.tf_pub.sendTransform(tf)

    def _attach_tree(self, stamp, T_map_base):
        """TF map -> world = T_map_base(estimee) * T_world_base^-1, au meme instant. Un point capteur affiche
        dans map passe par world -> base_link puis par ce lien : T_map_base(estimee) * T_base_capteur * p. La
        pose d'Isaac s'annule : nuages, grille et camera sont places par l'ESTIMATION, comme sur un vrai robot
        (lien map -> odom). Rien de ceci n'entre dans le SLAM."""
        try:
            tf = self.tf_buffer.lookup_transform(self.world_frame, self.base_frame,
                                                 rclpy.time.Time.from_msg(stamp))
        except Exception:
            return
        T = T_map_base @ inv_T(transform_to_T(tf))
        msg = TransformStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = self.map_frame
        msg.child_frame_id = self.world_frame
        msg.transform.translation.x, msg.transform.translation.y, msg.transform.translation.z = (
            float(x) for x in T[:3, 3])
        r = msg.transform.rotation
        r.x, r.y, r.z, r.w = (float(x) for x in rot_to_quat(T[:3, :3]))
        self.tf_pub.sendTransform(msg)

    def _odom_at(self, t):
        with self.odom_lock:
            ts = list(self.odom_t)
            if not ts or t > ts[-1] or t < ts[0]:
                return None, (t - ts[-1]) if ts else None
            k = bisect_left(ts, t)
            if ts[k] == t:
                return self.odom_T[k].copy(), 0.0
            ta, tb = ts[k - 1], ts[k]
            gap = min(t - ta, tb - t)
            if tb - ta > 2 * self.odom_gap:
                return None, gap
            return interpolate_T(self.odom_T[k - 1], self.odom_T[k], (t - ta) / (tb - ta)), gap

    # ------------------------------------------------------------------ images
    def _on_images(self, left, right, depth):
        with self.lock:
            self.pending = (left, right, depth)
        self.event.set()

    def _worker(self):
        while self.running:
            if not self.event.wait(timeout=0.5):
                continue
            with self.lock:
                item, self.pending = self.pending, None
                self.event.clear()
            if item is None:
                continue
            try:
                self._process(*item)
            except Exception as e:
                if self.running and rclpy.ok():
                    self.get_logger().error(f'erreur SLAM : {e!r}')

    def _process(self, left_msg, right_msg, depth_msg):
        st = left_msg.header.stamp
        t = st.sec + st.nanosec * 1e-9
        self.stats['frames'] += 1
        T_ob = None
        for _ in range(10):                                 # l'odometrie peut arriver un peu apres l'image
            T_ob, lag = self._odom_at(t)
            if T_ob is not None or lag is None or lag < 0:
                break
            time.sleep(0.02)
        if T_ob is None:
            self.stats['skipped_no_odom'] += 1
            return
        T_oc = T_ob @ self.T_b_c
        if not self.slam.need_keyframe(t, T_oc):
            return
        rgb = self.bridge.imgmsg_to_cv2(left_msg, 'rgb8')
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        right = self.bridge.imgmsg_to_cv2(right_msg, 'mono8')
        depth = self.bridge.imgmsg_to_cv2(depth_msg, '32FC1')
        if self.publish_world_tf and not self.world_tf_done:
            self._publish_world_tf(st)
        kf, loop = self.slam.add_keyframe(t, gray, right, depth, rgb, T_oc)
        self.stats['kf'] += 1
        if loop is not None:
            self.last_loop = (kf.id, loop, time.time())
        self.map_dirty = True
        self._publish_path(st)

    def _publish_world_tf(self, stamp):
        try:
            tf = self.tf_buffer.lookup_transform(self.world_frame, self.base_frame, rclpy.time.Time.from_msg(stamp),
                                                 timeout=rclpy.duration.Duration(seconds=0.2))
        except Exception:
            try:
                tf = self.tf_buffer.lookup_transform(self.world_frame, self.base_frame, rclpy.time.Time())
            except Exception as e:
                self.get_logger().warn(f'TF {self.world_frame}->{self.base_frame} indisponible ({e}) : '
                                       f'pas de TF statique {self.world_frame}->{self.map_frame}',
                                       throttle_duration_sec=10.0)
                return
        T = transform_to_T(tf)
        msg = TransformStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = self.world_frame
        msg.child_frame_id = self.map_frame
        msg.transform.translation.x, msg.transform.translation.y, msg.transform.translation.z = (
            float(x) for x in T[:3, 3])
        q = rot_to_quat(T[:3, :3])
        r = msg.transform.rotation
        r.x, r.y, r.z, r.w = (float(x) for x in q)
        self.static_tf.sendTransform(msg)
        self.world_tf_done = True
        self.get_logger().info(f'TF statique {self.world_frame} -> {self.map_frame} : t={np.round(T[:3, 3], 2)} m')

    def _publish_path(self, stamp):
        path = Path()
        path.header.stamp = stamp
        path.header.frame_id = self.map_frame
        for t, T in self.slam.trajectory():
            ps = PoseStamped()
            ps.header.frame_id = self.map_frame
            ps.header.stamp.sec = int(t)
            ps.header.stamp.nanosec = int((t - int(t)) * 1e9)
            fill_pose(ps.pose, T)
            path.poses.append(ps)
        self.pub_path.publish(path)

    # ------------------------------------------------------------------ cartes
    def _map_worker(self, period, grid_period, grid_on):
        last_grid = 0.0
        while self.running:
            time.sleep(period)
            if not self.map_dirty or not rclpy.ok():
                continue
            self.map_dirty = False
            try:
                t0 = time.perf_counter()
                clouds = self.slam.snapshot_clouds()
                version = self.slam.map_version
                if version != self.map_version_built:        # boucle : poses corrigees -> reconstruction
                    self.voxels.rebuild(clouds)
                    self.map_version_built = version
                else:
                    for T, pts, rgb in clouds[self.kf_in_voxels:]:
                        self.voxels.add(T, pts, rgb)
                self.kf_in_voxels = len(clouds)
                P, C = self.voxels.arrays()
                now = self.get_clock().now().to_msg()
                header = self._header(now)
                self.pub_map.publish(make_point_cloud(header, P, C))
                with self.slam.lock:
                    L = np.array([lm.X for lm in self.slam.landmarks.values()], np.float32).reshape(-1, 3)
                self.pub_lm.publish(make_point_cloud(header, L))
                self._publish_loops(header)
                if grid_on and time.time() - last_grid > grid_period:
                    last_grid = time.time()
                    g, origin, res = self.grid_builder.build(clouds)
                    if g is not None:
                        self.pub_grid.publish(self._grid_msg(header, g, origin, res))
                self.get_logger().debug(f'carte : {len(P)} voxels en {1000 * (time.perf_counter() - t0):.0f} ms')
            except Exception as e:
                if self.running and rclpy.ok():
                    self.get_logger().error(f'erreur carte : {e!r}')

    def _header(self, stamp):
        h = Header()
        h.stamp = stamp
        h.frame_id = self.map_frame
        return h

    @staticmethod
    def _grid_msg(header, g, origin, res):
        m = OccupancyGrid()
        m.header = header
        m.info.resolution = float(res)
        m.info.height, m.info.width = g.shape
        m.info.origin.position.x, m.info.origin.position.y = float(origin[0]), float(origin[1])
        m.info.origin.orientation.w = 1.0
        m.data = g.astype(np.int8).ravel().tolist()
        return m

    def _publish_loops(self, header):
        ma = MarkerArray()
        mk = Marker()
        mk.header = header
        mk.ns = 'boucles'
        mk.id = 0
        mk.type = Marker.LINE_LIST
        mk.action = Marker.ADD
        mk.scale.x = 0.3
        mk.color.r, mk.color.g, mk.color.b, mk.color.a = 1.0, 0.1, 0.9, 1.0
        mk.pose.orientation.w = 1.0
        with self.slam.lock:
            for i, j, *_ in self.slam.loop_edges:
                for k in (i, j):
                    p = self.slam.kfs[k].T_map_cam[:3, 3]
                    mk.points.append(Point(x=float(p[0]), y=float(p[1]), z=float(p[2])))
        if not mk.points:
            mk.action = Marker.DELETE
        ma.markers.append(mk)
        self.pub_loops.publish(ma)

    # ------------------------------------------------------------------ service
    def _on_save(self, req, resp):
        try:
            os.makedirs(self.save_dir, exist_ok=True)
            stamp = time.strftime('%Y%m%d_%H%M%S')
            base = os.path.join(self.save_dir, f'slam_{stamp}')
            self.slam.save(base + '.npz')
            clouds = self.slam.snapshot_clouds()
            g, origin, res = self.grid_builder.build(clouds)
            files = [base + '.npz']
            if g is not None:
                img = np.where(g < 0, 205, np.where(g > 50, 0, 254)).astype(np.uint8)[::-1]
                cv2.imwrite(base + '_grid.pgm', img)
                with open(base + '_grid.yaml', 'w') as f:
                    f.write(f'image: {os.path.basename(base)}_grid.pgm\nresolution: {res}\n'
                            f'origin: [{origin[0]:.3f}, {origin[1]:.3f}, 0.0]\nnegate: 0\n'
                            f'occupied_thresh: 0.65\nfree_thresh: 0.196\nmode: trinary\n')
                files += [base + '_grid.pgm', base + '_grid.yaml']
            P, C = self.voxels.arrays()
            np.savez_compressed(base + '_cloud.npz', points=P, rgb=C)
            files.append(base + '_cloud.npz')
            resp.success = True
            resp.message = 'carte enregistree : ' + ', '.join(files)
        except Exception as e:
            resp.success = False
            resp.message = f'echec : {e!r}'
        self.get_logger().info(resp.message)
        return resp

    def _report(self):
        s, S = self.stats, self.slam.stats
        if not s['frames']:
            self.get_logger().info(f'en attente de {self.inputs}')
            return
        n = max(S['kf'], 1)
        msg = (f'10 s : {s["frames"]} images, {s["kf"]} images-cles (total {len(self.slam.kfs)}) ; '
               f'{len(self.slam.landmarks)} points de carte ; suivi visuel {100 * S["tracked_ok"] / n:.0f} % ; '
               f'suivi {S["ms_track"] / n:.0f} ms, BA {S["ms_ba"] / n:.0f} ms, boucle {S["ms_loop"] / n:.0f} ms ; '
               f'boucles {int(S["loops"])}')
        if s['skipped_no_odom']:
            msg += f' ; {s["skipped_no_odom"]} images sans odometrie ({self.inputs.split(" + ")[-1]} publie ?)'
        self.get_logger().info(msg)
        self.stats = dict(frames=0, kf=0, skipped_no_odom=0)

    def destroy_node(self):
        self.running = False
        self.event.set()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = SlamNode()
    ex = MultiThreadedExecutor(num_threads=2)
    ex.add_node(node)
    try:
        ex.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
