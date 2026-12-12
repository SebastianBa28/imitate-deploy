"""Read-only snapshots of the scripted pick's grasp (deploy/policies/scripted_pick.py): full camera frames + the robot's
state every DESCEND_EVERY_S during `descend` (the frames before the fingers touch the cube show the aim without
contact), at the end of `descend` (hand open around the cube) and the end of `close` (fingers closed, before the lift).

Publishes nothing. Subscribes to /policy/debug (phase), the colour and depth images, hand joints, arm pose and object
points.

    cd packages/deploy
    ROS_DOMAIN_ID=7 pixi run --as-is -e pose python tools/capture_grasp.py OUT_DIR [seconds]
    touch OUT_DIR/stop        # stop early (also Ctrl-C)

One file per snapshot, OUT_DIR/<time>_<run>_<event>.npz:
    t, event ("descend_<k>" | "descend_end" | "close_end"), arm_pos, arm_quat (measured flange at the oak_1 frame's
    stamp, base frame, quat x y z w),
    hand_q (17, rad, kinematics.hand.JOINT_NAMES), objects_xyz, objects_id, objects_t, debug (JSON of the tick),
    rgb_<cam> (H, W, 3), depth_<cam> (mm), t_<cam> (frame stamp)
Draw them with the station's overlays: deploy/station/overlays.py (robot skeleton, object points).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState, PointCloud2
from std_msgs.msg import String

from deploy import config as cfg
from deploy.components import camera_names
from deploy.policies.scripted_pick import PHASES
from deploy.ros_util import image_to_numpy, points_from_msg, pose_from_msg, stamp_to_sec
from kinematics import contract, hand

EVENTS = {("descend", "close"): "descend_end", ("close", "lift"): "close_end"}
DESCEND_EVERY_S = 0.5


class Capture(Node):
    def __init__(self, out):
        super().__init__("grasp_capture")
        self.out, self.phase, self.n, self.k, self.t_snap = out, None, 0, 0, 0.0
        self.arm_hist = []                   # (stamp, msg): the arm pose at the image's time, not the newest
        self.rgb, self.depth, self.hand_q, self.arm, self.obj = {}, {}, None, None, None
        for cam in camera_names(cfg.load()):
            self.create_subscription(Image, contract.camera_color(cam),
                                     lambda m, c=cam: self.rgb.__setitem__(c, m), qos_profile_sensor_data)
            self.create_subscription(Image, contract.camera_depth(cam),
                                     lambda m, c=cam: self.depth.__setitem__(c, m), qos_profile_sensor_data)
        self.create_subscription(JointState, contract.HAND_STATE, self.on_hand, 10)
        self.create_subscription(PoseStamped, contract.ARM_POSE, self.on_arm, 10)
        self.create_subscription(PointCloud2, contract.OBJECT_POINTS, lambda m: setattr(self, "obj", m), 10)
        self.create_subscription(String, contract.POLICY_DEBUG, self.on_debug, 10)

    def on_arm(self, msg):
        self.arm = msg
        self.arm_hist = self.arm_hist[-120:] + [(stamp_to_sec(msg.header.stamp), msg)]

    def arm_at(self, t):
        if not self.arm_hist:
            return self.arm
        return min(self.arm_hist, key=lambda x: abs(x[0] - t))[1]

    def on_hand(self, msg):
        pos = dict(zip(msg.name, msg.position))
        self.hand_q = np.array([pos.get(j, np.nan) for j in hand.JOINT_NAMES])

    def on_debug(self, msg):
        d = json.loads(msg.data)
        if "phase" not in d:
            return
        ph = PHASES[int(d["phase"])]
        event = EVENTS.get((self.phase, ph))
        if ph == "descend" and self.phase != "descend":
            self.n, self.k, self.t_snap = self.n + 1, 0, 0.0
        self.phase = ph
        if event:
            self.save(event, d)
        elif ph == "descend" and time.time() - self.t_snap >= DESCEND_EVERY_S:
            self.t_snap = time.time()
            self.save(f"descend_{self.k:02d}", d)
            self.k += 1

    def save(self, event, debug):
        rec = {"t": time.time(), "event": event, "debug": json.dumps(debug), "hand_q": self.hand_q}
        cam_t = stamp_to_sec(self.rgb["oak_1"].header.stamp) if "oak_1" in self.rgb else time.time()
        arm = self.arm_at(cam_t)
        if arm is not None:
            rec["arm_pos"], rec["arm_quat"] = pose_from_msg(arm)[:2]
            rec["arm_t"] = stamp_to_sec(arm.header.stamp)
        if self.obj is not None:
            rec["objects_xyz"], rec["objects_id"] = points_from_msg(self.obj)
            rec["objects_t"] = stamp_to_sec(self.obj.header.stamp)
        for cam, m in self.rgb.items():
            rec[f"rgb_{cam}"], rec[f"t_{cam}"] = image_to_numpy(m), stamp_to_sec(m.header.stamp)
        for cam, m in self.depth.items():
            rec[f"depth_{cam}"] = image_to_numpy(m)
        path = self.out / f"{time.strftime('%H%M%S')}_{self.n:02d}_{event}.npz"
        np.savez_compressed(path, **{k: v for k, v in rec.items() if v is not None})
        self.get_logger().info(f"saved {path.name} (cameras: {sorted(self.rgb)})")


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    duration = float(sys.argv[2]) if len(sys.argv) > 2 else 3600.0
    rclpy.init()
    node = Capture(out)
    t0 = time.time()
    try:
        while rclpy.ok() and time.time() - t0 < duration and not (out / "stop").exists():
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
