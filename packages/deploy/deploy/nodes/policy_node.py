"""Runs a policy at policy.hz and is the only node that sends policy commands to the robot.

Commands (std_msgs/String on POLICY_COMMAND): start, preview, stop, reset, home. While running, every action goes to
HAND_COMMAND / ARM_POSE_CMD (start moves the robot). preview runs the policy the same way on the measured state
but sends nothing to the robot (no arm controller needed): its targets show on the dashboard in green.
"set {json}" changes the policy's live parameters (PointTrackPolicy: window_s, k, lookahead_s, replan_every)
in any status; the values in use are in /policy/state "params" (not saved to station.yaml).
"profile <config>" (idle or fault only; the GUI's object choice, one of station.profiles): load the policy of another
config (its policy and vision sections; arm, rates and limits stay). /policy/state "config" = the one in use.
While running or previewing, every tick is published on POLICY_DEBUG (JSON: the policy's prediction and target,
the flange command after the workspace clip, its step from the measured flange; publish_debug).
Every action goes out as the policy produced it, except: hand targets clamped to the ROMs and arm targets
clipped to arm.workspace. There is no step or lead limit: a far target is sent in one command.
home: with a policy that has home_action (PointTrackPolicy) every tick pushes a chunk of t_out identical home
keypoints (arm.home flange pose + neutral hand) into the policy's ensembler and sends the blended, retargeted
target; otherwise arm.home and the neutral hand go out directly. Reached = arm within 5 mm of the flange target sent
and the hand within 2 deg of its command.
Start/home refuse when no arm controller subscribes to ARM_POSE_CMD or the arm reports its pose in a frame other
than ARM_FRAME. Stale observations (older than *.stale_s; object
points: vision.stale_s, when the policy needs them) or a policy exception stop the run with status "fault".
For the dashboard: POLICY_STATE (latched JSON, 1 Hz and on every change: status, message ("<cmd>: ok|<reason>"),
steps, plugin, uses_arm, home_configured), POLICY_ACTION_HAND / POLICY_ACTION_ARM (the targets after the clamps,
every tick while previewing, running or homing) and POLICY_METRICS (JSON per tick: latency_ms, loop_hz,
obs_age_ms.{hand,arm,objects}, hand_clip_deg, arm_clip_mm, policy.<Action.info keys>).

    python -m deploy.nodes.policy_node
"""
import importlib
import json
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState, PointCloud2
from std_msgs.msg import String

from deploy import config as cfg
from deploy.policies.base import ObjectPoints, Observation
from deploy.ros_util import LATCHED_QOS, joint_state_msg, points_from_msg, pose_from_msg, pose_msg, stamp_to_sec
from kinematics import contract, hand
from kinematics.transforms import quat_normalize, quat_to_matrix


def load_policy(conf):
    module, cls = conf["policy"]["plugin"].split(":")
    return getattr(importlib.import_module(module), cls)(conf["policy"].get("checkpoint"), conf)


class PolicyNode(Node):
    def __init__(self):
        super().__init__("policy_node")
        self.conf = cfg.load()
        self.config = cfg.current_path()
        pc, ac = self.conf["policy"], self.conf["arm"]
        self.policy = load_policy(self.conf)
        self.uses_arm = bool(pc.get("uses_arm", True))
        ws = ac["workspace"]
        self.ws_lo = np.array([ws["x"][0], ws["y"][0], ws["z"][0]])
        self.ws_hi = np.array([ws["x"][1], ws["y"][1], ws["z"][1]])
        self.home = None if ac.get("home") is None else np.asarray(ac["home"], dtype=np.float64)
        self.hand_stale, self.arm_stale = pc["stale_s"], ac["stale_s"]
        self.arm_frame = None

        self.status, self.message, self.steps = "idle", "", 0
        self.last_tick = None
        self.hand_q = self.arm = None
        self.t_hand = self.t_arm = None
        self.needs_objects = bool(getattr(self.policy, "needs_object_points", False))
        self.objects, self.t_objects = None, None
        self.tracker_registered_t = None
        self.obj_stale = float((self.conf.get("vision") or {}).get("stale_s", 2.0))
        self.last_hand = self.last_arm = None

        self.create_subscription(JointState, contract.HAND_STATE, self.on_hand, 10)
        self.create_subscription(PoseStamped, contract.ARM_POSE, self.on_arm, 10)
        if self.needs_objects:
            self.create_subscription(PointCloud2, contract.OBJECT_POINTS, self.on_objects, 5)
            self.create_subscription(String, contract.TRACKER_STATE, self.on_tracker_state, LATCHED_QOS)
        self.create_subscription(String, contract.POLICY_COMMAND, self.on_command, 10)
        self.hand_cmd_pub = self.create_publisher(JointState, contract.HAND_COMMAND, 10)
        self.arm_cmd_pub = self.create_publisher(PoseStamped, contract.ARM_POSE_CMD, 10)
        self.debug_pub = self.create_publisher(String, contract.POLICY_DEBUG, 10)
        self.action_hand_pub = self.create_publisher(JointState, contract.POLICY_ACTION_HAND, 10)
        self.action_arm_pub = self.create_publisher(PoseStamped, contract.POLICY_ACTION_ARM, 10)
        self.metrics_pub = self.create_publisher(String, contract.POLICY_METRICS, 10)
        self.tracker_pub = self.create_publisher(String, contract.TRACKER_COMMAND, 10)
        self.state_pub = self.create_publisher(String, contract.POLICY_STATE, LATCHED_QOS)
        self.create_timer(1.0 / pc["hz"], self.tick)
        self.create_timer(1.0, self.publish_state)
        self.publish_state()
        self.get_logger().info(f"policy {pc['plugin']} at {pc['hz']} Hz, idle")

    # --- inputs ---------------------------------------------------------------------------
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_hand(self, msg):
        self.hand_q, self.t_hand = hand.reorder(msg.name, msg.position), self.now()

    def on_arm(self, msg):
        self.arm, self.t_arm = pose_from_msg(msg), self.now()
        self.arm_frame = msg.header.frame_id

    def on_objects(self, msg):
        xyz, obj_id = points_from_msg(msg)
        t = stamp_to_sec(msg.header.stamp)             # capture time of the newest camera frame used
        self.objects, self.t_objects = ObjectPoints(xyz=xyz, obj_id=obj_id, t=t), t

    def on_tracker_state(self, msg):
        try:
            self.tracker_registered_t = json.loads(msg.data).get("registered_t")
        except (ValueError, AttributeError):
            self.tracker_registered_t = None

    def age(self, t):
        return None if t is None else self.now() - t

    def stale_reason(self):
        a = self.age(self.t_hand)
        if a is None or a > self.hand_stale:
            return "hand state missing or stale"
        if np.isnan(self.hand_q).any():
            return "hand state has unknown joints"
        if self.uses_arm:
            a = self.age(self.t_arm)
            if a is None or a > self.arm_stale:
                return "arm pose missing or stale"
            if self.arm_frame != contract.ARM_FRAME:
                return f"arm pose is in frame {self.arm_frame!r}, commands use {contract.ARM_FRAME!r}"
        if self.needs_objects and not getattr(self.policy, "checks_objects_itself", False):
            a = self.age(self.t_objects)
            if a is None or a > self.obj_stale:
                return "object points missing or stale (is tracker_node tracking?)"
        return None

    def arm_controller_reason(self):
        """Someone other than the dashboard station must listen to arm commands before the arm is driven."""
        if not self.uses_arm:
            return None
        listeners = [i for i in self.get_subscriptions_info_by_topic(contract.ARM_POSE_CMD) if i.node_name != "station"]
        if not listeners:
            return f"no arm controller subscribed to {contract.ARM_POSE_CMD} (is the Franka controller running?)"
        return None

    def observation(self):
        return Observation(t=self.now(), hand_q=self.hand_q.copy(),
                           arm_pos=self.arm[0].copy() if self.uses_arm else None,
                           arm_quat=self.arm[1].copy() if self.uses_arm else None,
                           objects=self.objects, tracker_registered_t=self.tracker_registered_t)

    # --- commands -------------------------------------------------------------------------
    def on_command(self, msg):
        raw = msg.data.strip()
        cmd = raw.lower()
        if cmd.startswith("set "):     # live tuning: "set {json}" -> policy.set_params (any status)
            ok, why = self.set_params(raw[4:])
            cmd = "set " + raw[4:]
        elif cmd.startswith("profile "):
            path = raw.split(None, 1)[1]
            ok, why = self.set_profile(path)
            cmd = "profile " + path
        else:
            ok, why = self.run_command(cmd)
        self.message = f"{cmd}: {'ok' if ok else why}"
        if ok:  # rclpy forbids one call site logging at two severities
            self.get_logger().info(f"{self.message}, status {self.status}")
        else:
            self.get_logger().warning(self.message)
        self.publish_state()

    def set_params(self, text):
        setter = getattr(self.policy, "set_params", None)
        if setter is None:
            return False, "this policy has no live parameters"
        try:
            d = json.loads(text)
            if not isinstance(d, dict):
                raise ValueError("expected a JSON object")
            setter(d)
        except Exception as e:  # noqa: BLE001
            return False, str(e)
        return True, ""

    def set_profile(self, path):
        if self.status not in ("idle", "fault"):
            return False, f"not while {self.status}"
        try:
            conf = cfg.load(path)
            if path not in cfg.profiles(conf).values():
                return False, f"{path} is not one of station.profiles"
            policy = load_policy(conf)
        except Exception as e:  # noqa: BLE001
            return False, f"could not load it: {e}"
        if bool(getattr(policy, "needs_object_points", False)) != self.needs_objects:
            return False, "its policy differs in needing object points: restart the station with it instead"
        self.conf = {**self.conf, "policy": conf["policy"], "vision": conf.get("vision", self.conf.get("vision"))}
        self.policy, self.config, self.status = policy, path, "idle"
        self.obj_stale = float((self.conf.get("vision") or {}).get("stale_s", 2.0))
        self.objects = self.t_objects = None          # the old objects' points: not these
        self.tracker_registered_t = None
        return True, ""

    def run_command(self, cmd):
        if cmd in ("stop", "reset"):
            self.run_ended("stopped by hand")
            self.status = "idle"
            if cmd == "reset":
                self.steps = 0
            return True, ""
        if cmd in ("start", "preview", "home"):
            if self.status not in ("idle", "fault"):
                return False, f"already {self.status}"
            reason = self.stale_reason() or (None if cmd == "preview" else self.arm_controller_reason())
            if reason:
                return False, reason
            self.last_hand = self.hand_q.copy()
            self.last_arm = (self.arm[0].copy(), self.arm[1].copy()) if self.uses_arm else None
            if cmd in ("start", "preview"):
                try:
                    self.policy.previewing = cmd == "preview"
                    self.policy.reset(self.observation())
                except Exception as e:
                    return False, f"policy reset failed: {e}"
                self.steps = 0
            self.status = {"start": "running", "preview": "preview", "home": "homing"}[cmd]
            return True, ""
        return False, "unknown command"

    def run_ended(self, why):
        """Tell a policy that keeps a log of its runs (ScriptedPickPolicy.ended) that this one is over."""
        if self.status == "running" and hasattr(self.policy, "ended"):
            self.policy.ended(why)

    def fault(self, why):
        self.run_ended(why)
        self.status, self.message = "fault", why
        self.get_logger().error(why)
        self.publish_state()

    # --- loop -----------------------------------------------------------------------------
    def tick(self):
        now = time.perf_counter()
        loop_hz = None if self.last_tick is None else 1.0 / max(now - self.last_tick, 1e-6)
        self.last_tick = now
        if self.status not in ("running", "preview", "homing"):
            return
        reason = self.stale_reason()
        if reason:
            return self.fault(reason)

        info, latency_ms = {}, 0.0
        if self.status in ("running", "preview"):
            t0 = time.perf_counter()
            try:
                action = self.policy.act(self.observation())
            except Exception as e:
                return self.fault(f"policy error: {e!r}")
            latency_ms = (time.perf_counter() - t0) * 1e3
            cmd = getattr(self.policy, "tracker_command", None)      # a policy may (re)start the tracker itself
            if cmd:
                self.policy.tracker_command = None
                self.tracker_pub.publish(String(data=cmd))
            hand_t, arm_t = action.hand_q, (None if action.arm_pos is None else (action.arm_pos, action.arm_quat))
            info = {f"policy.{k}": float(v) for k, v in action.info.items()}
            self.steps += 1
        else:  # homing: through the policy's chunk path if it has one (PointTrackPolicy.home_action), else direct
            homer = getattr(self.policy, "home_action", None)
            if homer is not None and self.home is not None and self.uses_arm:
                try:
                    action = homer(self.observation(), self.home[:3], self.home[3:], hand.NEUTRAL_RAD)
                except Exception as e:
                    return self.fault(f"policy home error: {e!r}")
                hand_t = action.hand_q
                arm_t = None if action.arm_pos is None else (action.arm_pos, action.arm_quat)
                info = {f"policy.{k}": float(v) for k, v in action.info.items()}
            else:
                hand_t = hand.NEUTRAL_RAD
                arm_t = None if self.home is None or not self.uses_arm else (self.home[:3], self.home[3:])

        hand_clip = arm_clip = 0.0
        if hand_t is not None:
            raw = np.asarray(hand_t, dtype=np.float64)
            self.last_hand = hand.clamp_rad(raw)
            hand_clip = float(np.rad2deg(np.nanmax(np.abs(raw - self.last_hand))))
        if arm_t is not None and self.last_arm is not None:
            raw_pos = np.asarray(arm_t[0], dtype=np.float64)
            pos = np.clip(raw_pos, self.ws_lo, self.ws_hi)
            self.last_arm = (pos, quat_normalize(arm_t[1]))
            arm_clip = float(np.linalg.norm(raw_pos - pos) * 1e3)

        if self.status in ("running", "preview"):
            self.publish_debug(arm_t)
            # a policy with phases (PointTrackPolicy's carry phases) reports them in `note`
            note = getattr(self.policy, "note", None)
            if note and self.message != f"phase: {note}":
                self.message = f"phase: {note}"
                self.get_logger().info(self.message)
                self.publish_state()
        self.publish_metrics(latency_ms, loop_hz, hand_clip, arm_clip, info)
        stamp = self.get_clock().now().to_msg()
        hand_msg = joint_state_msg(stamp, hand.JOINT_NAMES, self.last_hand)
        arm_msg = None if self.last_arm is None else pose_msg(stamp, contract.ARM_FRAME, *self.last_arm)
        self.action_hand_pub.publish(hand_msg)
        if arm_msg is not None:
            self.action_arm_pub.publish(arm_msg)
        if self.status != "preview":                     # preview: nothing goes to the robot
            self.hand_cmd_pub.publish(hand_msg)
            if arm_msg is not None:
                self.arm_cmd_pub.publish(arm_msg)

        # a policy that ends by itself (ScriptedPickPolicy) sets `finished`
        if self.status in ("running", "preview") and getattr(self.policy, "finished", False):
            self.status = "idle"
            self.publish_state()
            return

        if self.status == "homing":
            # reached = the hand at its commanded pose (via IK it can differ slightly from NEUTRAL) and the arm at home
            done_hand = np.max(np.abs(self.hand_q - self.last_hand)) < np.deg2rad(2)
            # the arm at the flange target it is sent (through the policy, that target keeps the PALM at its home pose
            # for the wrist's measured angle, so it can differ from arm.home when the wrist is off its fixed angle)
            done_arm = arm_t is None or self.last_arm is None or np.linalg.norm(self.arm[0] - self.last_arm[0]) < 0.005
            if done_hand and done_arm:
                self.status, self.message = "idle", "home: reached"
                self.get_logger().info(self.message)
                self.publish_state()

    def publish_metrics(self, latency_ms, loop_hz, hand_clip, arm_clip, info):
        ages = {"hand": self.age(self.t_hand), "arm": self.age(self.t_arm),
                **({"objects": self.age(self.t_objects)} if self.needs_objects else {})}
        metrics = {"t": self.now(), "status": self.status, "latency_ms": latency_ms, "loop_hz": loop_hz,
                   "obs_age_ms": {k: None if v is None else v * 1e3 for k, v in ages.items()},
                   "hand_clip_deg": hand_clip, "arm_clip_mm": arm_clip, **info}
        self.metrics_pub.publish(String(data=json.dumps(metrics)))

    def publish_state(self):
        state = {"status": self.status, "message": self.message, "steps": self.steps,
                 "plugin": self.conf["policy"]["plugin"], "uses_arm": self.uses_arm, "config": self.config,
                 "home_configured": self.home is not None}
        params = getattr(self.policy, "params", None)
        if params is not None:
            state["params"] = params()
        self.state_pub.publish(String(data=json.dumps(state)))


    def publish_debug(self, arm_t):
        """One JSON object per tick on POLICY_DEBUG: the policy's own debug dict (PointTrackPolicy: keypoints_now,
        chunk, target, arm_pos/arm_quat before the clip, wrist_deg, tip_err_mm, infer_ms, n_obj_valid) + what this
        node sends: cmd_pos/cmd_quat (after the workspace clip), clipped, step_mm/step_deg from the measured flange,
        hand_q_cmd, obj_age_s."""
        d = {"t": time.time(), "status": self.status}
        for k, v in (getattr(self.policy, "debug", None) or {}).items():
            d[k] = np.round(np.asarray(v, dtype=np.float64), 5).tolist() if np.ndim(v) else float(v)
        if arm_t is not None and self.last_arm is not None:
            pos, quat = self.last_arm
            d["cmd_pos"], d["cmd_quat"] = np.round(pos, 5).tolist(), np.round(quat, 5).tolist()
            d["clipped"] = bool(np.any(np.abs(pos - np.asarray(arm_t[0], dtype=np.float64)) > 1e-9))
            R = quat_to_matrix(self.arm[1]).T @ quat_to_matrix(quat)
            d["step_mm"] = float(1e3 * np.linalg.norm(pos - self.arm[0]))
            d["step_deg"] = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
        if self.last_hand is not None:
            d["hand_q_cmd"] = np.round(self.last_hand, 4).tolist()
        if self.t_objects is not None:
            d["obj_age_s"] = float(self.age(self.t_objects))
        self.debug_pub.publish(String(data=json.dumps(d)))


def main():
    rclpy.init()
    node = PolicyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
