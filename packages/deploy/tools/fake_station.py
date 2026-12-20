"""Fake robot station: publishes what the hand, arm controller, cameras and tracker would, without hardware.

For GUI and policy tests (tools/gui_check.py). Refuses to run on ROS domain 0, 7 (the live robot) or with
ROS_DOMAIN_ID unset. It publishes only sensor/state topics and never subscribes to the robot command topics
(/right/hand/command, /right/arm/end_effector_pose_cmd): policy_node treats any such subscriber as an arm
controller, so start/home stay refused here.

    cd packages/deploy
    ROS_DOMAIN_ID=46 pixi run --as-is -e station python tools/fake_station.py                 # everything, until Ctrl-C
    ROS_DOMAIN_ID=46 pixi run --as-is -e station python tools/fake_station.py --hand-motion --arm-motion --duration 60
    ROS_DOMAIN_ID=46 pixi run --as-is -e station python tools/fake_station.py --no-cameras --no-tracker-node

Topics (flags turn each group off):
  --hand         /right/hand/joint_states 100 Hz, kinematics.hand.NEUTRAL_RAD (--hand-motion: fingers curl slowly)
  --arm          /right/arm/end_effector_pose 30 Hz (frame contract.ARM_FRAME) = Panda FK of /paco/joint_states (30 Hz),
                 the measured home joints (--arm-motion: joint 1 swings +-10 deg)
  --cameras      /<cam>/color/image_raw rgb8, /<cam>/depth/image_raw 16UC1 mm, /<cam>/color/camera_info (latched),
                 15 Hz at cameras.width/height, for deploy.components.camera_names(conf). Depth = the table plane
                 (base z = 0) seen through the real calibration (fallback: 0.7 m flat)
  --tracker-node /tracker/object_points 2 Hz (vision.n_points slots per object, in view of the first camera),
                 /tracker/state (latched JSON, answers init/stop on /tracker/command), /tracker/metrics (JSON per tick)
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, JointState, PointCloud2
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String

from deploy import config as cfg
from deploy.components import camera_names
from deploy.ros_util import (LATCHED_QOS, SENSOR_QOS, camera_info_msg, image_msg, joint_state_msg, points_msg,
                             pose_msg)
from kinematics import contract, hand
from kinematics.arm_kinematics import Panda
from kinematics.transforms import matrix_to_quat

HOME_JOINTS_DEG = [-7.7, -44.8, -32.5, -157.9, -12.7, 147.2, 23.3]   # measured at the robot 2026-12-07
FALLBACK_CENTERS = [[0.45, 0.0, 0.05], [0.45, 0.15, 0.02]]          # base frame, when no calibration
BLOB_PX = [(0.42, 0.62), (0.62, 0.60)]       # object centres as fractions of (W, H) in the first camera
BLOB_RADIUS_M = [0.03, 0.06]                 # cube, box
OBJ_COLORS = [(230, 80, 60), (90, 160, 230), (120, 200, 90)]


def domain_guard():
    """Returns the ROS domain; exits on unset, 0 or 7 (7 = the live robot)."""
    dom = os.environ.get("ROS_DOMAIN_ID")
    if dom in (None, "", "0", "7"):
        sys.exit(f"refusing to run on ROS_DOMAIN_ID={dom!r}: set a test domain other than 0 and 7 (7 = the live "
                 "robot), e.g. ROS_DOMAIN_ID=46")
    return dom


def to_stamp(t):
    return Time(nanoseconds=int(t * 1e9)).to_msg()


class FakeStation(Node):
    def __init__(self, args):
        super().__init__("fake_station")
        self.args = args
        self.conf = cfg.load()
        self.t0 = time.time()
        cc = self.conf["cameras"]
        self.size = (int(cc["width"]), int(cc["height"]))
        self.cameras = camera_names(self.conf)
        self.cams = {}
        try:
            from deploy.vision.camera_model import load_cameras
            self.cams = load_cameras(cfg.resolve(cc["cam_world_calib"]), cfg.resolve(cc["world_base_calib"]),
                                     self.cameras, self.size, False)
        except Exception as e:  # noqa: BLE001
            self.get_logger().warning(f"no camera calibration ({e}): flat depth, fixed object positions")

        if args.hand:
            self.hand_pub = self.create_publisher(JointState, contract.HAND_STATE, 10)
            self.create_timer(1 / 100, self.tick_hand)
        if args.arm:
            self.panda = Panda()
            self.q_home = np.deg2rad(HOME_JOINTS_DEG)
            p, q = self.arm_pose(self.q_home)
            self.get_logger().info(f"arm home FK: pos {np.round(p, 4).tolist()} quat {np.round(q, 4).tolist()}")
            self.arm_pub = self.create_publisher(PoseStamped, contract.ARM_POSE, 10)
            self.joints_pub = self.create_publisher(JointState, contract.ARM_JOINT_STATE, 10)
            self.create_timer(1 / 30, self.tick_arm)
        if args.cameras:
            self.setup_cameras()
            self.create_timer(1 / args.camera_hz, self.tick_cameras)
        if args.tracker_node:
            self.setup_objects()
            self.tracking = True
            self.tick_n = 0
            self.points_pub = self.create_publisher(PointCloud2, contract.OBJECT_POINTS, 10)
            self.metrics_pub = self.create_publisher(String, contract.TRACKER_METRICS, 10)
            self.state_pub = self.create_publisher(String, contract.TRACKER_STATE, LATCHED_QOS)
            self.create_subscription(String, contract.TRACKER_COMMAND, self.on_tracker_command, 10)
            self.set_tracker("tracking", "fake tracker (tools/fake_station.py)")
            self.create_timer(1 / 2, self.tick_objects)
            self.create_timer(1.0, self.publish_tracker_state)

    # --- hand ------------------------------------------------------------------------------
    def tick_hand(self):
        q = hand.NEUTRAL_RAD.copy()
        if self.args.hand_motion:
            s = 0.5 * (1 - np.cos(2 * np.pi * 0.1 * (time.time() - self.t0)))        # 0..1, 10 s period
            curl = np.array([j.endswith(("_mcp", "_pip", "_dip")) for j in hand.JOINT_NAMES])
            q[curl] += s * 0.6 * (hand.UPPER_RAD[curl] - q[curl])
        self.hand_pub.publish(joint_state_msg(to_stamp(time.time()), hand.JOINT_NAMES, q, np.zeros(hand.NUM_JOINTS)))

    # --- arm -------------------------------------------------------------------------------
    def arm_pose(self, q):
        T = self.panda.fk(q)
        return T[:3, 3], matrix_to_quat(T[:3, :3])

    def tick_arm(self):
        q = self.q_home.copy()
        if self.args.arm_motion:
            q[0] += np.deg2rad(10) * np.sin(2 * np.pi * 0.05 * (time.time() - self.t0))
        stamp = to_stamp(time.time())
        self.joints_pub.publish(joint_state_msg(stamp, contract.ARM_JOINT_NAMES, q, np.zeros(7)))
        self.arm_pub.publish(pose_msg(stamp, contract.ARM_FRAME, *self.arm_pose(q)))

    # --- cameras ---------------------------------------------------------------------------
    def table_depth_mm(self, cam):
        """Depth (mm) of the base z = 0 plane for every pixel of cam, 0 where the ray misses it."""
        W, H = self.size
        if cam not in self.cams:
            return np.full((H, W), 700, np.uint16)
        m = self.cams[cam]
        r = m.rays()
        rays = np.concatenate([r, np.ones((H, W, 1))], -1)                 # (H,W,3), camera frame, z = 1
        R, t = m.T_base_cam[:3, :3], m.T_base_cam[:3, 3]
        dz = rays @ R[2]                                                    # base z per unit camera z
        with np.errstate(divide="ignore", invalid="ignore"):
            s = -t[2] / dz
        s[~np.isfinite(s) | (s <= 0)] = 0
        return np.clip(s * 1000, 0, 65535).astype(np.uint16)

    def setup_cameras(self):
        W, H = self.size
        self.color_pub, self.depth_pub, self.base_img, self.depth = {}, {}, {}, {}
        for i, cam in enumerate(self.cameras):
            self.color_pub[cam] = self.create_publisher(Image, contract.camera_color(cam), SENSOR_QOS)
            self.depth_pub[cam] = self.create_publisher(Image, contract.camera_depth(cam), SENSOR_QOS)
            info_pub = self.create_publisher(CameraInfo, contract.camera_info(cam), LATCHED_QOS)
            if cam in self.cams:
                K, d = self.cams[cam].K, self.cams[cam].dist
                info = camera_info_msg(to_stamp(time.time()), cam, W, H, K[0, 0], K[1, 1], K[0, 2], K[1, 2],
                                       d, "rational_polynomial" if len(d) > 5 else "plumb_bob")
            else:
                info = camera_info_msg(to_stamp(time.time()), cam, W, H, 0.8 * W, 0.8 * W, W / 2, H / 2)
            info_pub.publish(info)
            setattr(self, f"_info_pub_{i}", info_pub)          # keep the latched publisher alive
            img = np.full((H, W, 3), (40, 44, 52), np.uint8)
            for x in range(0, W, 40):
                cv2.line(img, (x, 0), (x, H - 1), (70, 76, 88) if x % 200 else (110, 120, 140), 1)
            for y in range(0, H, 40):
                cv2.line(img, (0, y), (W - 1, y), (70, 76, 88) if y % 200 else (110, 120, 140), 1)
            cv2.putText(img, f"FAKE {cam}  {W}x{H}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (240, 240, 240), 2)
            self.base_img[cam] = img
            self.depth[cam] = self.table_depth_mm(cam)

    def tick_cameras(self):
        t = time.time()
        stamp = to_stamp(t)
        objs = getattr(self, "obj_xyz", None)
        for i, cam in enumerate(self.cameras):
            img = self.base_img[cam].copy()
            cv2.putText(img, f"t = {t - self.t0:8.2f} s", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 220, 120), 2)
            x = int((0.5 + 0.4 * np.sin(t)) * self.size[0])                  # a moving bar: frames do change
            cv2.rectangle(img, (x - 4, self.size[1] - 30), (x + 4, self.size[1] - 6), (255, 255, 255), -1)
            if objs is not None and cam in self.cams:                         # the fake objects, drawn where they are
                uv = self.cams[cam].project(self.cams[cam].from_base(objs))
                for k in np.unique(self.obj_id):
                    pts = uv[(self.obj_id == k) & np.isfinite(uv).all(1)]
                    if len(pts):
                        hull = cv2.convexHull(pts.astype(np.int32))
                        cv2.fillConvexPoly(img, hull, OBJ_COLORS[k % len(OBJ_COLORS)])
            self.color_pub[cam].publish(image_msg(stamp, cam, img, "rgb8"))
            self.depth_pub[cam].publish(image_msg(stamp, cam, self.depth[cam], "16UC1"))

    # --- tracker ---------------------------------------------------------------------------
    def setup_objects(self):
        vc = self.conf.get("vision") or {}
        self.prompts = list(vc.get("prompts") or ["object 0", "object 1"])
        n_points = list(vc.get("n_points") or [200, 300])
        # vision.backend foundationpose: every slot always valid (mesh slots moved by a pose); cotracker: ~5 % lost
        self.loss = 0.0 if vc.get("backend", "foundationpose") == "foundationpose" else 0.05
        centers = list(FALLBACK_CENTERS)
        cam = next((c for c in self.cameras if c in self.cams), None)
        if cam is not None:                    # lift pixel blobs of the first camera onto the table (base z = 0.03)
            m = self.cams[cam]
            W, H = self.size
            for k, (fu, fv) in enumerate(BLOB_PX[:len(centers)]):
                xy = m.undistort_px([[fu * W, fv * H]])[0]
                ray = m.T_base_cam[:3, :3] @ np.array([xy[0], xy[1], 1.0])
                s = (0.03 - m.T_base_cam[2, 3]) / ray[2]
                if np.isfinite(s) and s > 0:
                    centers[k] = (m.T_base_cam[:3, 3] + s * ray).tolist()
        rng = np.random.default_rng(0)
        xyz, ids = [], []
        for k, n in enumerate(n_points):
            c = np.asarray(centers[k % len(centers)])
            r = BLOB_RADIUS_M[k % len(BLOB_RADIUS_M)]
            p = c + rng.uniform(-r, r, (n, 3)) * [1, 1, 0.5]
            xyz.append(p)
            ids.append(np.full(n, k))
        self.obj_xyz, self.obj_id = np.concatenate(xyz), np.concatenate(ids)
        self.get_logger().info(f"objects {self.prompts} at {np.round(centers, 3).tolist()} (base frame), "
                               f"slots {n_points}" + (f", in view of {cam}" if cam else ""))
        self.tracker_state = {}

    def set_tracker(self, status, message):
        self.tracker_state = {"status": status, "message": message, "cameras": self.cameras,
                              "prompts": self.prompts, "report": None}
        self.publish_tracker_state()

    def publish_tracker_state(self):
        self.state_pub.publish(String(data=json.dumps(self.tracker_state)))

    def on_tracker_command(self, msg):
        cmd = msg.data.strip().lower()
        if cmd == "init":
            self.set_tracker("tracking", "fake tracker: init")
            self.tracking = True
        elif cmd == "stop":
            self.set_tracker("idle", "fake tracker: stopped")
            self.tracking = False

    def tick_objects(self):
        t_start = time.time()
        rng = np.random.default_rng()
        xyz = self.obj_xyz + rng.normal(0, 0.001, self.obj_xyz.shape)       # 1 mm jitter, self.loss lost per tick
        xyz[rng.random(len(xyz)) < self.loss] = np.nan
        published = self.tracking
        if published:
            self.points_pub.publish(points_msg(to_stamp(t_start), contract.ARM_FRAME, xyz, self.obj_id))
        self.tick_n += 1
        valid = np.isfinite(xyz).all(1)
        m = {"tick": self.tick_n, "fps": 2.0, "cameras": self.cameras, "t_start": t_start, "t_end": time.time(),
             "t_frame": {c: t_start for c in self.cameras}, "compute": {c: 0.0 for c in self.cameras},
             "new": {c: published for c in self.cameras}, "published": published, "dropped": 0, "lag": 0.0,
             "stalled": False}
        if published:
            m.update(t_out=t_start, valid={p: int(valid[self.obj_id == k].sum()) for k, p in enumerate(self.prompts)},
                     two_view=0, disagree=0, used=list(self.cameras))
        self.metrics_pub.publish(String(data=json.dumps(m)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n", 1)[1])
    B = argparse.BooleanOptionalAction
    ap.add_argument("--hand", action=B, default=True, help="hand joint states")
    ap.add_argument("--hand-motion", action="store_true", help="curl the fingers slowly")
    ap.add_argument("--arm", action=B, default=True, help="arm pose + arm joint states")
    ap.add_argument("--arm-motion", action="store_true", help="swing arm joint 1 slowly")
    ap.add_argument("--cameras", action=B, default=True, help="colour + depth + camera_info per camera in use")
    ap.add_argument("--camera-hz", type=float, default=15.0)
    ap.add_argument("--tracker-node", action=B, default=True, help="object points + tracker state/metrics "
                    "(--no-tracker-node when a real tracker_node runs)")
    ap.add_argument("--duration", type=float, default=None, help="stop after this many seconds")
    args = ap.parse_args()
    dom = domain_guard()
    print(f"fake_station: ROS_DOMAIN_ID={dom}", flush=True)

    rclpy.init()
    node = FakeStation(args)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    deadline = None if not args.duration else time.monotonic() + args.duration
    try:
        while rclpy.ok() and (deadline is None or time.monotonic() < deadline):
            executor.spin_once(timeout_sec=0.1)
        if deadline is not None:
            print("fake_station: duration reached", flush=True)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
