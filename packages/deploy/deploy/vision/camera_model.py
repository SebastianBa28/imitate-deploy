"""A calibrated station camera: intrinsics + distortion at the published size, depth correction, pose in the
robot base frame. Ported from aina's SceneCamera (packages/data/aina/scene_io.py). No ROS, no torch.

Two files (aina branch scripts):
- cam_world_calib.json (scene_calib.py, ChArUco board on the table): per camera T_world_cam (world = the table
  frame), K + 14 OpenCV rational coefficients at the calibrated size (calibrate.live.SIZE) and the depth correction
  1/z_true = a/z_sensor + b.
- world_base_calib.json (scene_handeye.py, AprilTag on the flange): T_base_world, which maps the table frame into
  the robot base frame (contract.ARM_FRAME).
"""
import json
from pathlib import Path

import cv2
import numpy as np


def correct_depth(z, corr):
    """Sensor depth z (m, any shape) -> calibrated depth: 1/z_true = a/z + b. NaN stays NaN."""
    return 1.0 / (corr["a"] / z + corr["b"])


def scale_intrinsics(K, src_size, dst_size):
    """K for an image resized from src_size to dst_size ((W, H)), pixel centres kept aligned."""
    sx, sy = dst_size[0] / src_size[0], dst_size[1] / src_size[1]
    K2 = np.array(K, dtype=np.float64)
    K2[0, 0] *= sx
    K2[1, 1] *= sy
    K2[0, 2] = (K2[0, 2] + 0.5) * sx - 0.5
    K2[1, 2] = (K2[1, 2] + 0.5) * sy - 0.5
    return K2


class CameraModel:
    def __init__(self, name, K, dist, size, T_base_cam, depth_corr=None, z_range=(0.15, 3.0)):
        self.name = name
        self.K = np.asarray(K, dtype=np.float64)
        d = np.asarray(dist, dtype=np.float64)
        self.dist = d if d.size and np.any(d) else np.zeros(5)
        self.size = (int(size[0]), int(size[1]))          # (W, H)
        self.T_base_cam = np.asarray(T_base_cam, dtype=np.float64)
        self.T_cam_base = np.linalg.inv(self.T_base_cam)
        self.depth_corr = depth_corr
        self.z_range = tuple(z_range)
        self._rays = None

    @classmethod
    def from_calib(cls, name, cam_world, T_base_world, size=None, depth_correction=True, z_range=(0.15, 3.0)):
        """cam_world: the parsed cam_world_calib.json. T_base_world: 4x4 from world_base_calib.json.
        size: (W, H) of the frames we get (oak_node's cameras.width/height)."""
        c = cam_world["cameras"][name]
        src = tuple(c["size"])
        size = tuple(size or src)
        if abs(src[0] * size[1] - src[1] * size[0]) > max(src):     # scaling K only works within one aspect ratio
            raise ValueError(f"{name}: calibrated at {src[0]}x{src[1]} but the frames are {size[0]}x{size[1]} (another "
                             "aspect ratio / sensor mode): recalibrate the cameras (pixi run -e hw calib-cams)")
        K = scale_intrinsics(c["K"], src, size)
        T_base_cam = np.asarray(T_base_world, dtype=np.float64) @ np.asarray(c["T_world_cam"], dtype=np.float64)
        corr = c.get("depth_correction") if depth_correction else None
        return cls(name, K, c["dist"], size, T_base_cam, corr, z_range)

    def undistort_px(self, uv):
        """(N,2) distorted pixels -> (N,2) normalized coords (x/z, y/z). NaN stays NaN."""
        uv = np.asarray(uv, np.float64).reshape(-1, 2)
        out = np.full_like(uv, np.nan)
        ok = np.isfinite(uv).all(1)
        if ok.any():
            out[ok] = cv2.undistortPoints(uv[ok].reshape(-1, 1, 2), self.K, self.dist).reshape(-1, 2)
        return out

    def rays(self):
        """(H,W,2) normalized coords of every pixel (cached)."""
        if self._rays is None:
            W, H = self.size
            us, vs = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
            self._rays = self.undistort_px(np.stack([us, vs], -1).reshape(-1, 2)).reshape(H, W, 2)
        return self._rays

    def depth_to_points(self, depth_mm):
        """uint16 depth image (mm, 0 = none) -> (H,W,3) camera-frame points (m), NaN where no depth or out of
        z_range. Applies the depth correction."""
        if depth_mm.shape[1::-1] != self.size:
            raise ValueError(f"{self.name}: depth is {depth_mm.shape[1::-1]}, the camera model is {self.size}")
        z = depth_mm.astype(np.float64) / 1000.0
        z[z <= 0] = np.nan
        if self.depth_corr is not None:
            z = correct_depth(z, self.depth_corr)
        z[(z < self.z_range[0]) | (z > self.z_range[1])] = np.nan
        r = self.rays()
        return np.stack([r[..., 0] * z, r[..., 1] * z, z], -1)

    def project(self, P_cam):
        """(N,3) camera-frame points -> (N,2) distorted pixels; NaN behind the camera or for NaN input."""
        P = np.asarray(P_cam, np.float64).reshape(-1, 3)
        out = np.full((len(P), 2), np.nan)
        ok = np.isfinite(P).all(1) & (P[:, 2] > 1e-6)
        if ok.any():
            uv, _ = cv2.projectPoints(P[ok], np.zeros(3), np.zeros(3), self.K, self.dist)
            out[ok] = uv.reshape(-1, 2)
        return out

    def to_base(self, P_cam):
        return np.asarray(P_cam) @ self.T_base_cam[:3, :3].T + self.T_base_cam[:3, 3]

    def from_base(self, P_base):
        return np.asarray(P_base) @ self.T_cam_base[:3, :3].T + self.T_cam_base[:3, 3]

    def in_image(self, uv, margin=0):
        W, H = self.size
        uv = np.asarray(uv)
        return np.isfinite(uv).all(-1) & (uv[..., 0] >= margin) & (uv[..., 1] >= margin) & \
            (uv[..., 0] <= W - 1 - margin) & (uv[..., 1] <= H - 1 - margin)


def load_cameras(cam_world_path, world_base_path, names, size, depth_correction=True, z_range=(0.15, 3.0)):
    """{name: CameraModel} for the station's cameras, at frame size (W, H)."""
    cam_world = json.loads(Path(cam_world_path).read_text())
    missing = [n for n in names if n not in cam_world.get("cameras", {})]
    if missing:
        raise ValueError(f"{cam_world_path} has no calibration for camera(s) {missing}")
    world_base = json.loads(Path(world_base_path).read_text())
    if "T_base_world" not in world_base:
        raise ValueError(f"{world_base_path} has no T_base_world (run scene_handeye.py): object points need the robot frame")
    return {n: CameraModel.from_calib(n, cam_world, world_base["T_base_world"], size, depth_correction, z_range)
            for n in names}
