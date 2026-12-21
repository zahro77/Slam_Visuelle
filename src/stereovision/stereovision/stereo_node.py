"""
stereo_node : images stereo -> disparite, profondeur, nuage de points.

Entrees  : /suv/stereo/{left,right}/image_raw (synchronisees sur l'horodatage)
Sorties  (repere camera_left_optical_frame, horodatage de l'image) :
  /stereo/disparity          stereo_msgs/DisparityImage (px ; invalide = -1)
  /stereo/depth              sensor_msgs/Image 32FC1 (m ; invalide = NaN)
  /stereo/camera_info        camera_info de l'image gauche rectifiee (pour depth / VO)
  /stereo/left/image_rect    image gauche rectifiee (= image_raw si deja rectifiee), meme horodatage
  /stereo/right/image_rect   image droite rectifiee (meme horodatage) : verification stereo de la VO
  /stereo/points             PointCloud2 xyz+rgb            (calcule seulement s'il y a un abonne)
  /stereo/disparity_color, /stereo/depth_color  (bgr8, RViz) (idem)

Le calcul tourne dans un fil separe et traite toujours la paire LA PLUS RECENTE : pas de retard
qui s'accumule si la stereo est plus lente que les cameras.
"""
import threading
import time
from dataclasses import fields

import message_filters
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from stereo_msgs.msg import DisparityImage

from stereovision.calibration import StereoCalibration
from stereovision.ros_utils import (IMAGE_QOS, CameraInfoChecker, make_point_cloud, rectified_camera_info,
                                    resolve_calibration_file)
from stereovision.stereo_matcher import StereoMatcher, StereoParams, colorize


class StereoNode(Node):

    def __init__(self):
        super().__init__('stereo_node')
        self.declare_parameter('calibration_file', '')
        defaults = StereoParams()
        for f in fields(StereoParams):
            self.declare_parameter(f.name, getattr(defaults, f.name))
        self.declare_parameter('cloud_step', 2)
        self.declare_parameter('cloud_max_depth', 30.0)
        self.declare_parameter('sync_slop', 0.002)
        self.declare_parameter('output_namespace', '/stereo')
        self.declare_parameter('max_rate', 0.0)          # Hz (temps des images) ; 0 = autant que possible

        path = resolve_calibration_file(self.get_parameter('calibration_file').value)
        self.calib = StereoCalibration.from_yaml(path)
        params = StereoParams(**{f.name: self.get_parameter(f.name).value for f in fields(StereoParams)})
        self.matcher = StereoMatcher(self.calib, params)
        self.cloud_step = int(self.get_parameter('cloud_step').value)
        self.cloud_max_depth = float(self.get_parameter('cloud_max_depth').value)
        self.bridge = CvBridge()
        self.checker = CameraInfoChecker(self, self.calib)

        ns = self.get_parameter('output_namespace').value.rstrip('/')
        self.pub_disp = self.create_publisher(DisparityImage, f'{ns}/disparity', 5)
        self.pub_depth = self.create_publisher(Image, f'{ns}/depth', 5)
        self.pub_info = self.create_publisher(CameraInfo, f'{ns}/camera_info', 5)
        self.pub_rect = self.create_publisher(Image, f'{ns}/left/image_rect', 5)
        self.pub_rect_r = self.create_publisher(Image, f'{ns}/right/image_rect', 5)
        self.pub_cloud = self.create_publisher(PointCloud2, f'{ns}/points', 2)
        self.pub_disp_color = self.create_publisher(Image, f'{ns}/disparity_color', 2)
        self.pub_depth_color = self.create_publisher(Image, f'{ns}/depth_color', 2)

        t = self.calib.topics
        sub_l = message_filters.Subscriber(self, Image, t['left_image'], qos_profile=IMAGE_QOS)
        sub_r = message_filters.Subscriber(self, Image, t['right_image'], qos_profile=IMAGE_QOS)
        self.last_stamp = {'left': None, 'right': None}
        sub_l.registerCallback(lambda m: self._seen('left', m))
        sub_r.registerCallback(lambda m: self._seen('right', m))
        self.sync = message_filters.ApproximateTimeSynchronizer(
            [sub_l, sub_r], queue_size=6, slop=float(self.get_parameter('sync_slop').value))
        self.sync.registerCallback(self._pair)

        mr = float(self.get_parameter('max_rate').value)
        self.min_period = 1.0 / mr if mr > 0 else 0.0
        self.last_accepted = -1e9
        self.lock = threading.Lock()
        self.pending = None
        self.event = threading.Event()
        self.running = True
        self.stats = dict(images=0, pairs=0, processed=0, ms=0.0, valid=0.0, skew_ms=[])
        self.worker = threading.Thread(target=self._loop, daemon=True)
        self.worker.start()
        self.create_timer(10.0, self._report)
        self.get_logger().info(
            f'calibration {path} : {self.calib.width}x{self.calib.height}, B={self.calib.baseline:.3f} m, '
            f'f={self.calib.fx:.1f} px ; SGBM {params.mode} {self.matcher.num_disp_scaled} disparites '
            f'(echelle 1/{params.downscale}), WLS {"oui" if params.use_wls else "non"}, '
            f'profondeur {params.min_depth}-{params.max_depth} m')

    # ------------------------------------------------------------------ reception
    def _seen(self, side, msg):
        self.stats['images'] += 1
        st = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.last_stamp[side] = st
        other = self.last_stamp['right' if side == 'left' else 'left']
        if other is not None:
            self.stats['skew_ms'].append(abs(st - other) * 1000.0)

    def _pair(self, left, right):
        self.stats['pairs'] += 1
        st = left.header.stamp.sec + left.header.stamp.nanosec * 1e-9
        if st - self.last_accepted < self.min_period - 1e-3:     # cadence limitee (reproductible)
            return
        self.last_accepted = st
        with self.lock:
            self.pending = (left, right)          # on ecrase : seule la plus recente compte
        self.event.set()

    # ------------------------------------------------------------------ calcul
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
            except Exception as e:                # ne jamais tuer le fil de calcul
                if self.running and rclpy.ok():   # (a l'arret, ROS est deja ferme : silence)
                    self.get_logger().error(f'erreur stereo : {e!r}')

    def _process(self, lmsg, rmsg):
        t0 = time.perf_counter()
        left = self.bridge.imgmsg_to_cv2(lmsg, 'rgb8')
        right = self.bridge.imgmsg_to_cv2(rmsg, 'rgb8')
        disp, depth, left_rect = self.matcher.process(left, right)
        header = lmsg.header
        header.frame_id = self.calib.frames['left']
        c, p = self.calib, self.matcher.p

        # image gauche rectifiee + camera_info (meme horodatage que la profondeur)
        if self.calib.input_rectified:
            rect_msg, rect_r_msg = lmsg, rmsg
            rect_r_msg.header = header
        else:
            rect_msg = self.bridge.cv2_to_imgmsg(left_rect, 'rgb8')
            rect_msg.header = header
            rect_r_msg = self.bridge.cv2_to_imgmsg(self.matcher.last_right_rect, 'rgb8')
            rect_r_msg.header = header
        self.pub_rect.publish(rect_msg)
        if self.pub_rect_r.get_subscription_count():
            self.pub_rect_r.publish(rect_r_msg)
        self.pub_info.publish(rectified_camera_info(c, header))

        depth_msg = self.bridge.cv2_to_imgmsg(depth, '32FC1')
        depth_msg.header = header
        self.pub_depth.publish(depth_msg)

        dmsg = DisparityImage()
        dmsg.header = header
        dmsg.image = self.bridge.cv2_to_imgmsg(np.nan_to_num(disp, nan=-1.0).astype(np.float32), '32FC1')
        dmsg.image.header = header
        dmsg.f = float(c.fx)
        dmsg.t = float(c.baseline)
        dmsg.min_disparity = float(c.f_times_baseline / p.max_depth)
        dmsg.max_disparity = float(c.f_times_baseline / p.min_depth)
        dmsg.delta_d = 1.0 / 16.0 * p.downscale
        self.pub_disp.publish(dmsg)

        if self.pub_cloud.get_subscription_count():
            pts, cols = self.matcher.point_cloud(depth, left_rect, self.cloud_step, self.cloud_max_depth)
            self.pub_cloud.publish(make_point_cloud(header, pts, cols))
        if self.pub_disp_color.get_subscription_count():
            m = self.bridge.cv2_to_imgmsg(colorize(disp, 0.0, dmsg.max_disparity / 2), 'bgr8')
            m.header = header
            self.pub_disp_color.publish(m)
        if self.pub_depth_color.get_subscription_count():
            m = self.bridge.cv2_to_imgmsg(colorize(depth, 0.0, self.cloud_max_depth, invert=True), 'bgr8')
            m.header = header
            self.pub_depth_color.publish(m)

        self.stats['processed'] += 1
        self.stats['ms'] += (time.perf_counter() - t0) * 1000.0
        self.stats['valid'] += float(np.isfinite(disp).mean())

    def _report(self):
        s = self.stats
        n = max(s['processed'], 1)
        log = self.get_logger()
        if s['images'] and not s['pairs']:
            skew = np.median(s['skew_ms']) if s['skew_ms'] else float('nan')
            log.warn(f'{s["images"]} images recues mais AUCUNE paire gauche/droite synchronisee '
                     f'(ecart median {skew:.1f} ms) : frameSkipCount des cameras doit etre 0 dans Slam_City.usd')
        elif s['processed']:
            log.info(f'10 s : {s["pairs"]} paires recues, {s["processed"]} traitees '
                     f'({s["ms"] / n:.0f} ms/paire), pixels valides {100 * s["valid"] / n:.0f} %')
        self.stats = dict(images=0, pairs=0, processed=0, ms=0.0, valid=0.0, skew_ms=[])

    def destroy_node(self):
        self.running = False
        self.event.set()
        self.worker.join(timeout=2.0)
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = StereoNode()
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
