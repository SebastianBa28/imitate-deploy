"""Read-only recorder for a policy run: arm command vs measured, the policy's debug/metrics/state, object points.

Publishes nothing and does not subscribe to the arm command topic (policy_node counts any non-"station"
subscriber there as an arm controller): the command is taken from /policy/action_arm, the same message.

    cd packages/deploy
    ROS_DOMAIN_ID=7 pixi run --as-is -e hw python tools/record_run.py 300 /path/run.npz
    touch /path/run.npz.stop        # stop early (also Ctrl-C / SIGTERM): the data is saved either way

Saved arrays (np.load(..., allow_pickle=True)):
    cmd, meas   rows [recv t, stamp t, x, y, z, qx, qy, qz, qw, status code (1 running, 2 preview, 3 homing, 0 other)]
    debug, metrics, states   rows (recv t, JSON string) of /policy/debug, /policy/metrics, /policy/state
    status      (recv t, status) at each change
    objects     rows (recv t, xyz (N, 3) float32, obj_id (N,)) of /tracker/object_points, at most OBJ_HZ per second
Analyse with tools/grasp_timing.py; tools/sim_closed_loop.py takes its scene (object points) from it.
"""
import json
import os
import signal
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String

from deploy.ros_util import points_from_msg
from kinematics import contract

OBJ_HZ = 2.0
qos = QoSProfile(depth=100, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)
latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
STATUS_CODE = {"running": 1, "preview": 2, "homing": 3}


class Recorder(Node):
    def __init__(self):
        super().__init__("run_recorder")
        self.cmd, self.meas, self.status, self.debug, self.metrics, self.states, self.objects = [], [], [], [], [], [], []
        self.cur = "unknown"
        self.create_subscription(PoseStamped, contract.POLICY_ACTION_ARM, lambda m: self.cmd.append(self.row(m)), qos)
        self.create_subscription(PoseStamped, contract.ARM_POSE, lambda m: self.meas.append(self.row(m)), qos)
        self.create_subscription(String, contract.POLICY_STATE, self.on_state, latched)
        self.create_subscription(String, contract.POLICY_DEBUG, lambda m: self.debug.append((time.time(), m.data)), qos)
        self.create_subscription(String, contract.POLICY_METRICS, lambda m: self.metrics.append((time.time(), m.data)),
                                 qos)
        self.create_subscription(PointCloud2, contract.OBJECT_POINTS, self.on_objects, qos)

    def row(self, m):
        p, q = m.pose.position, m.pose.orientation
        return [time.time(), m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec, p.x, p.y, p.z, q.x, q.y, q.z, q.w,
                STATUS_CODE.get(self.cur, 0)]

    def on_state(self, m):
        self.states.append((time.time(), m.data))
        s = json.loads(m.data).get("status", "unknown")
        if s != self.cur:
            self.status.append((time.time(), s))
            self.cur = s

    def on_objects(self, m):
        t = time.time()
        if self.objects and t - self.objects[-1][0] < 1.0 / OBJ_HZ:
            return
        xyz, obj_id = points_from_msg(m)
        self.objects.append((t, xyz.astype(np.float32), obj_id))

    def save(self, out):
        obj = np.empty(len(self.objects), dtype=object)
        for i, o in enumerate(self.objects):
            obj[i] = o
        np.savez(out, cmd=np.array(self.cmd), meas=np.array(self.meas), status=np.array(self.status, dtype=object),
                 debug=np.array(self.debug, dtype=object), metrics=np.array(self.metrics, dtype=object),
                 states=np.array(self.states, dtype=object), objects=obj)
        print(f"saved {out}: cmd {len(self.cmd)} meas {len(self.meas)} debug {len(self.debug)} metrics "
              f"{len(self.metrics)} objects {len(self.objects)} status {[s for _, s in self.status]}", flush=True)


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    duration, out = float(sys.argv[1]), sys.argv[2]
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
    rclpy.init(signal_handler_options=rclpy.signals.SignalHandlerOptions.NO)   # Ctrl-C/TERM -> saved
    n = Recorder()
    t_end = time.time() + duration
    try:
        while time.time() < t_end and not os.path.exists(out + ".stop"):
            rclpy.spin_once(n, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        n.save(out)
        n.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
