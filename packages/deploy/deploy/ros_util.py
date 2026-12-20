"""Message helpers (no cv_bridge: images are converted with numpy) and shared QoS profiles."""
import numpy as np
from geometry_msgs.msg import PoseStamped
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image, JointState, PointCloud2, PointField

# images: drop frames rather than queue them
SENSOR_QOS = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT,
                        history=HistoryPolicy.KEEP_LAST, durability=DurabilityPolicy.VOLATILE)
# state/info topics a late subscriber must still receive
LATCHED_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         history=HistoryPolicy.KEEP_LAST, durability=DurabilityPolicy.TRANSIENT_LOCAL)


def stamp_to_sec(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def joint_state_msg(stamp, names, position, velocity=None):
    msg = JointState()
    msg.header.stamp = stamp
    msg.name = list(names)
    msg.position = [float(x) for x in position]
    if velocity is not None:
        msg.velocity = [float(x) for x in velocity]
    return msg


def pose_msg(stamp, frame, position, quat):
    msg = PoseStamped()
    msg.header.stamp = stamp
    msg.header.frame_id = frame
    p, q = msg.pose.position, msg.pose.orientation
    p.x, p.y, p.z = (float(v) for v in position)
    q.x, q.y, q.z, q.w = (float(v) for v in quat)
    return msg


def pose_from_msg(msg):
    p, q = msg.pose.position, msg.pose.orientation
    return np.array([p.x, p.y, p.z]), np.array([q.x, q.y, q.z, q.w])


_ENCODINGS = {"rgb8": (np.uint8, 3), "bgr8": (np.uint8, 3), "mono8": (np.uint8, 1), "16UC1": (np.uint16, 1)}


def image_msg(stamp, frame, array, encoding):
    dtype, channels = _ENCODINGS[encoding]
    array = np.ascontiguousarray(array, dtype=dtype)
    msg = Image()
    msg.header.stamp = stamp
    msg.header.frame_id = frame
    msg.height, msg.width = array.shape[:2]
    msg.encoding = encoding
    msg.is_bigendian = 0
    msg.step = msg.width * channels * array.itemsize
    msg.data = array.tobytes()
    return msg


def image_to_numpy(msg):
    dtype, channels = _ENCODINGS[msg.encoding]
    a = np.frombuffer(msg.data, dtype=dtype)
    row = msg.step // np.dtype(dtype).itemsize
    a = a.reshape(msg.height, row)[:, : msg.width * channels]
    return a.reshape(msg.height, msg.width, channels) if channels > 1 else a.reshape(msg.height, msg.width)


def camera_info_msg(stamp, frame, width, height, fx, fy, cx, cy, coeffs=(0.0,) * 5, model="plumb_bob"):
    msg = CameraInfo()
    msg.header.stamp = stamp
    msg.header.frame_id = frame
    msg.width, msg.height = int(width), int(height)
    msg.distortion_model = model
    msg.d = [float(c) for c in coeffs]
    msg.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
    msg.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    msg.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
    return msg


# object points (contract.OBJECT_POINTS): x, y, z float32 + obj_id uint8, 16 bytes per point
_POINT_DTYPE = np.dtype({"names": ["x", "y", "z", "obj_id"], "formats": ["<f4", "<f4", "<f4", "u1"],
                         "offsets": [0, 4, 8, 12], "itemsize": 16})


def points_msg(stamp, frame, xyz, obj_id):
    """(N,3) points (NaN = invalid) + (N,) object ids -> PointCloud2 (unorganized, height 1)."""
    xyz = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    a = np.zeros(len(xyz), dtype=_POINT_DTYPE)
    a["x"], a["y"], a["z"], a["obj_id"] = xyz[:, 0], xyz[:, 1], xyz[:, 2], np.asarray(obj_id, dtype=np.uint8)
    msg = PointCloud2()
    msg.header.stamp = stamp
    msg.header.frame_id = frame
    msg.height, msg.width = 1, len(a)
    msg.fields = [PointField(name=n, offset=o, datatype=t, count=1) for n, o, t in
                  (("x", 0, PointField.FLOAT32), ("y", 4, PointField.FLOAT32), ("z", 8, PointField.FLOAT32),
                   ("obj_id", 12, PointField.UINT8))]
    msg.is_bigendian = False
    msg.point_step, msg.row_step = _POINT_DTYPE.itemsize, _POINT_DTYPE.itemsize * len(a)
    msg.is_dense = False
    msg.data = a.tobytes()
    return msg


def points_from_msg(msg):
    """PointCloud2 from points_msg -> (xyz (N,3) float64, obj_id (N,) int)."""
    a = np.frombuffer(msg.data, dtype=_POINT_DTYPE, count=msg.width * msg.height)
    return np.stack([a["x"], a["y"], a["z"]], 1).astype(np.float64), a["obj_id"].astype(np.int64)
