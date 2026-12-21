"""Outils ROS communs aux nodes du package (conversions de messages, chemins par defaut, QoS)."""
import os

import numpy as np
from ament_index_python.packages import get_package_share_directory
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, PointCloud2, PointField

from stereovision.calibration import pose_to_T

# Isaac publie les images en RELIABLE : un abonne BEST_EFFORT perd ~30 % des images de 1.7 Mo
# (fragmentation UDP). RELIABLE + profondeur 2 : aucune perte, et toujours des images recentes.
IMAGE_QOS = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)


def default_calibration_file():
    return os.path.join(get_package_share_directory('stereovision'), 'config', 'stereo_calibration.yaml')


def resolve_calibration_file(path):
    return os.path.expanduser(path) if path else default_calibration_file()


def transform_to_T(tf_msg):
    """geometry_msgs/TransformStamped (ou Transform) -> matrice 4x4 (pose de child dans parent)."""
    tr = tf_msg.transform if hasattr(tf_msg, 'transform') else tf_msg
    t, q = tr.translation, tr.rotation
    return pose_to_T((t.x, t.y, t.z), (q.x, q.y, q.z, q.w))


def camera_info_arrays(msg):
    """sensor_msgs/CameraInfo -> (width, height, K 3x3, D, P 3x4)."""
    return (int(msg.width), int(msg.height), np.array(msg.k, float).reshape(3, 3),
            np.array(msg.d, float), np.array(msg.p, float).reshape(3, 4))


def rectified_camera_info(calib, header):
    """camera_info des images rectifiees gauche (pour la profondeur / disparite)."""
    m = CameraInfo()
    m.header = header
    m.width, m.height = calib.width, calib.height
    m.distortion_model = 'plumb_bob'
    m.d = [0.0] * 5
    m.k = calib.K_rect.ravel().tolist()
    m.r = np.eye(3).ravel().tolist()
    m.p = calib.P1.ravel().tolist()
    return m


_XYZ_FIELDS = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
               for i, n in enumerate(('x', 'y', 'z'))]
_XYZRGB_FIELDS = _XYZ_FIELDS + [PointField(name='rgb', offset=12, datatype=PointField.FLOAT32, count=1)]


def make_point_cloud(header, pts, colors_rgb=None):
    """(N,3) float32 [+ (N,3) uint8 RGB] -> PointCloud2 (non organise, sans NaN)."""
    n = len(pts)
    msg = PointCloud2()
    msg.header = header
    msg.height, msg.width = 1, n
    msg.is_bigendian = False
    msg.is_dense = True
    if colors_rgb is None:
        msg.fields = _XYZ_FIELDS
        msg.point_step = 12
        data = np.ascontiguousarray(pts, dtype=np.float32)
    else:
        msg.fields = _XYZRGB_FIELDS
        msg.point_step = 16
        c = colors_rgb.astype(np.uint32)
        rgb = ((c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]).view(np.float32)
        data = np.empty((n, 4), dtype=np.float32)
        data[:, :3] = pts
        data[:, 3] = rgb
    msg.row_step = msg.point_step * n
    msg.data = data.tobytes()
    return msg


class CameraInfoChecker:
    """Compare une fois le YAML de calibration aux camera_info publies par Isaac (avertit si ecart)."""

    def __init__(self, node, calib, tol_px=0.5):
        self.node, self.calib, self.tol = node, calib, tol_px
        self.subs = {}
        for side in ('left', 'right'):
            self.subs[side] = node.create_subscription(
                CameraInfo, calib.topics[f'{side}_info'], lambda m, s=side: self._cb(s, m), 10)

    def _cb(self, side, msg):
        if self.subs.get(side) is None:
            return
        w, h, K, D, P = camera_info_arrays(msg)
        bad = [txt for ok, txt in self.calib.check_camera_info(side, w, h, K, D, P, self.tol) if not ok]
        log = self.node.get_logger()
        if bad:
            log.warn(f'camera_info {side} != calibration YAML : {"; ".join(bad)} '
                     '-> relancer scripts/extract_calibration.sh')
        else:
            log.info(f'camera_info {side} conforme a la calibration YAML')
        self.node.destroy_subscription(self.subs[side])
        self.subs[side] = None
