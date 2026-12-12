"""The station's ROS side: subscribes to everything the dashboard shows and sends its commands."""
import concurrent.futures
import json
import threading
import time
from collections import deque

import numpy as np
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState, PointCloud2
from std_msgs.msg import String
from std_srvs.srv import SetBool

from deploy.ros_util import LATCHED_QOS, SENSOR_QOS, points_from_msg, pose_from_msg, stamp_to_sec
from kinematics import contract, hand

try:   # built from packages/deploy/ros_msgs by `pixi run build-msgs`; without it the GUI shows no arm mode
    from franka_msgs.msg import FrankaState
except ImportError:
    FrankaState = None

POLICY_COMMANDS = ("start", "preview", "stop", "reset", "home")
# FrankaState.robot_mode
ROBOT_MODES = {0: "other", 1: "idle", 2: "move", 3: "guiding", 4: "reflex", 5: "user stopped",
               6: "error recovery"}
# tracker_node's per-tick metrics that are worth a chart (the rest are tick counters and epoch timestamps:
# tick, t_start, t_end, t_frame.<cam>). Keys after flattening one level ("compute.oak_1", "valid.rubiks cube").
TRACKER_CHART_KEYS = ("compute.", "valid.", "fit.", "lag", "dropped", "published", "two_view", "disagree")


class EventLog:
    def __init__(self, maxlen=500):
        self._events = deque(maxlen=maxlen)
        self._next = 0
        self._lock = threading.Lock()

    def add(self, level, source, text):
        with self._lock:
            self._events.append({"id": self._next, "t": time.time(), "level": level, "source": source, "text": text})
            self._next += 1

    def since(self, last_id):
        with self._lock:
            return [e for e in self._events if e["id"] > last_id]


class StationBridge(Node):
    def __init__(self, store, health, events, cameras=contract.CAMERAS):
        super().__init__("station")
        self.store, self.health, self.events = store, health, events
        self.cameras = list(cameras)
        names = list(hand.JOINT_NAMES)
        for key, unit in (("hand.q", "rad"), ("hand.qd", "rad/s"), ("hand.cmd", "rad"), ("policy.hand", "rad")):
            store.define(key, hand.NUM_JOINTS, names, unit)
        store.define("arm.q", len(contract.ARM_JOINT_NAMES), list(contract.ARM_JOINT_NAMES), "rad")
        for key in ("arm.pos", "arm.cmd", "policy.arm"):
            store.define(key, 3, ["x", "y", "z"], "m")
        for key in ("arm.quat", "arm.cmd_quat"):
            store.define(key, 4, ["qx", "qy", "qz", "qw"], "")

        for topic in (contract.HAND_COMMAND, contract.ARM_POSE_CMD, contract.POLICY_ACTION_HAND,
                      contract.POLICY_ACTION_ARM, contract.POLICY_STATE):
            health.watch(topic)

        self.policy_state = {}
        self.tracker_state = {}
        self.robot_state = None   # latest arm controller state: {"t", "mode", "errors", "last_errors"}
        self.objects = None   # latest OBJECT_POINTS: (t received, stamp s, xyz (N, 3) base frame NaN = lost, obj_id (N,))
        self.channels = [f"{cam}.{kind}" for cam in self.cameras for kind in ("color", "depth")]
        self.camera = {ch: None for ch in self.channels}   # channel -> (msg, seq)
        self._seq = {ch: 0 for ch in self.channels}
        self._lock = threading.Lock()

        self.create_subscription(JointState, contract.HAND_STATE, self.on_hand_state, 10)
        self.create_subscription(JointState, contract.HAND_COMMAND, self.joints_to("hand.cmd", contract.HAND_COMMAND), 10)
        self.create_subscription(JointState, contract.POLICY_ACTION_HAND,
                                 self.joints_to("policy.hand", contract.POLICY_ACTION_HAND), 10)
        self.create_subscription(PoseStamped, contract.ARM_POSE, self.on_arm, 10)
        self.create_subscription(JointState, contract.ARM_JOINT_STATE, self.on_arm_joints, 10)
        self.create_subscription(PoseStamped, contract.ARM_POSE_CMD, self.on_arm_cmd, 10)
        self.create_subscription(PoseStamped, contract.POLICY_ACTION_ARM, self.on_policy_arm, 10)
        self.create_subscription(String, contract.POLICY_METRICS, self.on_metrics, 10)
        self.create_subscription(String, contract.TRACKER_METRICS, self.on_tracker_metrics, 10)
        self.create_subscription(String, contract.TRACKER_STATE, self.on_tracker_state, LATCHED_QOS)
        self.create_subscription(PointCloud2, contract.OBJECT_POINTS, self.on_objects, 5)
        if FrankaState is not None:
            self.create_subscription(FrankaState, contract.ARM_ROBOT_STATE, self.on_robot_state, 10)
        else:
            events.add("warn", "station", "franka_msgs not built (pixi run build-msgs): no arm robot mode")
        self.create_subscription(String, contract.POLICY_STATE, self.on_policy_state, LATCHED_QOS)
        self.policy_debug = None      # (t received, the newest /policy/debug dict)
        self.create_subscription(String, contract.POLICY_DEBUG, self.on_policy_debug, 10)
        for cam in self.cameras:
            for kind, topic in (("color", contract.camera_color(cam)), ("depth", contract.camera_depth(cam))):
                self.create_subscription(Image, topic, self.image_to(f"{cam}.{kind}", topic), SENSOR_QOS)

        self.policy_cmd_pub = self.create_publisher(String, contract.POLICY_COMMAND, 10)
        self.tracker_cmd_pub = self.create_publisher(String, contract.TRACKER_COMMAND, 10)
        self.estop_client = self.create_client(SetBool, contract.HAND_ESTOP)
        self.torque_client = self.create_client(SetBool, contract.HAND_TORQUE)

    # --- subscriptions --------------------------------------------------------------------
    def on_hand_state(self, msg):
        t = time.time()
        self.health.tick(contract.HAND_STATE, t)
        self.store.add("hand.q", t, hand.reorder(msg.name, msg.position))
        if len(msg.velocity) == len(msg.name):
            self.store.add("hand.qd", t, hand.reorder(msg.name, msg.velocity))

    def joints_to(self, key, topic):
        def cb(msg):
            t = time.time()
            self.health.tick(topic, t)
            self.store.add(key, t, hand.reorder(msg.name, msg.position))
        return cb

    def on_arm(self, msg):
        t = time.time()
        self.health.tick(contract.ARM_POSE, t)
        pos, quat = pose_from_msg(msg)
        self.store.add("arm.pos", t, pos)
        self.store.add("arm.quat", t, quat)

    def on_arm_joints(self, msg):
        t = time.time()
        self.health.tick(contract.ARM_JOINT_STATE, t)
        pos = dict(zip(msg.name, msg.position))
        self.store.add("arm.q", t, [pos.get(n, np.nan) for n in contract.ARM_JOINT_NAMES])

    def on_arm_cmd(self, msg):
        t = time.time()
        self.health.tick(contract.ARM_POSE_CMD, t)
        pos, quat = pose_from_msg(msg)
        self.store.add("arm.cmd", t, pos)
        self.store.add("arm.cmd_quat", t, quat)

    def on_policy_arm(self, msg):
        t = time.time()
        self.health.tick(contract.POLICY_ACTION_ARM, t)
        self.store.add("policy.arm", t, pose_from_msg(msg)[0])

    def on_metrics(self, msg, topic=contract.POLICY_METRICS, prefix="metric", keep=None):
        t = time.time()
        self.health.tick(topic, t)
        try:
            m = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        flat = {}
        for k, v in m.items():
            if isinstance(v, dict):
                flat.update({f"{k}.{kk}": vv for kk, vv in v.items()})
            else:
                flat[k] = v
        if keep:
            flat = {k: v for k, v in flat.items() if k.startswith(keep)}
        for k, v in flat.items():
            if isinstance(v, bool):
                v = float(v)     # tracker flags (published, two_view) chart as 0/1
            if k != "t" and isinstance(v, (int, float)):
                self.store.add(f"{prefix}.{k}", t, [v])
            elif k != "t" and v is None:
                self.store.add(f"{prefix}.{k}", t, [np.nan])

    def on_tracker_metrics(self, msg):
        self.on_metrics(msg, contract.TRACKER_METRICS, "metric.tracker", keep=TRACKER_CHART_KEYS)

    def on_tracker_state(self, msg):
        try:
            state = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        old = self.tracker_state
        with self._lock:
            self.tracker_state = state
        if state.get("message") and (state.get("message"), state.get("status")) != (old.get("message"), old.get("status")):
            level = "warn" if state.get("status") == "lost" or "failed" in state["message"] else "info"
            self.events.add(level, "tracker", f"{state.get('status')}: {state['message']}")

    def on_policy_state(self, msg):
        self.health.tick(contract.POLICY_STATE)
        try:
            state = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        old = self.policy_state
        with self._lock:
            self.policy_state = state
        if state.get("message") and state.get("message") != old.get("message"):
            msg = state["message"]
            # policy_node reports "<cmd>: ok" on success and "<cmd>: <reason>" when it refuses a command
            refused = ": " in msg and not msg.endswith(": ok") and not msg.startswith("home:")
            level = "error" if state.get("status") == "fault" else "warn" if refused else "info"
            self.events.add(level, "policy", state["message"])
        elif old and state.get("status") != old.get("status"):
            self.events.add("info", "policy", str(state.get("status")))

    def on_robot_state(self, msg):
        t = time.time()
        self.health.tick(contract.ARM_ROBOT_STATE, t)
        errs = lambda e: [k for k in e.get_fields_and_field_types() if getattr(e, k)]  # noqa: E731
        state = {"t": t, "mode": ROBOT_MODES.get(msg.robot_mode, f"mode {msg.robot_mode}"),
                 "errors": errs(msg.current_errors), "last_errors": errs(msg.last_motion_errors)}
        old = self.robot_state
        with self._lock:
            self.robot_state = state
        if old is None or (old["mode"], old["errors"]) != (state["mode"], state["errors"]):
            bad = state["mode"] in ("reflex", "user stopped", "error recovery") or state["errors"]
            text = f"arm {state['mode']}" + (f": {', '.join(state['errors'])}" if state["errors"] else "")
            if state["mode"] == "reflex" and state["last_errors"]:
                text += f" (last motion error: {', '.join(state['last_errors'])})"
            self.events.add("warn" if bad else "info", "arm", text)

    def on_objects(self, msg):
        t = time.time()
        self.health.tick(contract.OBJECT_POINTS, t)
        xyz, obj_id = points_from_msg(msg)
        with self._lock:
            self.objects = (t, stamp_to_sec(msg.header.stamp), xyz, obj_id)

    def on_policy_debug(self, msg):
        try:
            d = json.loads(msg.data)
        except ValueError:
            return
        with self._lock:
            self.policy_debug = (time.time(), d)

    def latest_policy_debug(self):
        """(t received, dict) of the newest /policy/debug, or None."""
        with self._lock:
            return self.policy_debug

    def latest_objects(self):
        """(t received, stamp, xyz, obj_id) of the newest object points, or None."""
        with self._lock:
            return self.objects

    def image_to(self, channel, topic):
        def cb(msg):
            self.health.tick(topic)
            with self._lock:
                self._seq[channel] += 1
                self.camera[channel] = (msg, self._seq[channel])
        return cb

    def latest_image(self, channel):
        with self._lock:
            return self.camera[channel]

    # --- commands -------------------------------------------------------------------------
    def send_tracker(self, cmd):
        if cmd not in ("init", "stop") and not cmd.startswith("profile "):
            raise ValueError(f"unknown tracker command {cmd!r}")
        self.tracker_cmd_pub.publish(String(data=cmd))
        if self.count_subscribers(contract.TRACKER_COMMAND) == 0:
            return False, "no tracker_node is running"
        return True, "sent"

    def send_policy(self, cmd):
        if cmd not in POLICY_COMMANDS and not cmd.startswith(("set {", "profile ")):
            raise ValueError(f"unknown policy command {cmd!r}")
        self.policy_cmd_pub.publish(String(data=cmd))
        if self.count_subscribers(contract.POLICY_COMMAND) == 0:
            return False, "no policy_node is running"
        return True, "sent"

    def call_setbool(self, client, value, timeout_s=3.0):
        """Blocking SetBool call (run it off the event loop). Returns (success, message)."""
        if not client.wait_for_service(timeout_sec=0.5):
            return False, f"service {client.srv_name} not available"
        req = SetBool.Request()
        req.data = bool(value)
        done = concurrent.futures.Future()
        fut = client.call_async(req)
        fut.add_done_callback(lambda f: done.set_result(f.result()))
        try:
            res = done.result(timeout=timeout_s)
        except concurrent.futures.TimeoutError:
            return False, f"{client.srv_name} timed out"
        return bool(res.success), res.message
