"""End-to-end check of the native station GUI against tools/fake_station.py (no hardware).

Starts (each in its own process group, all stopped at the end: SIGINT, SIGKILL after 5 s):
  1. tools/fake_station.py (unless --no-fake),
  2. with --policy: python -m deploy.nodes.policy_node, then sends `preview` on /policy/command once it reports
     idle (never start or home: the robot must not be commanded),
  3. python -m deploy.station.app --screenshot <out>/gui.png --after S, and waits for it to quit.
Meanwhile a node "station_check" measures the fake topics' rates, follows /policy/state, and counts messages on
the robot command topics (/right/hand/command, /right/arm/end_effector_pose_cmd), which must stay silent in
preview. It subscribes to those only after policy_node accepted preview (a subscriber there would look like an
arm controller to policy_node's start/home check). Prints a PASS/FAIL table and the screenshot paths; child
logs go to <out>/*.log. Exit code 1 if any check failed. Refuses ROS domains unset/0/7.

    cd packages/deploy
    ROS_DOMAIN_ID=46 pixi run --as-is -e station python tools/gui_check.py --policy --out /tmp/gui_check
    ROS_DOMAIN_ID=46 pixi run --as-is -e station python tools/gui_check.py --after 15 --out /tmp/gui_check
    ... gui_check.py --policy --out /tmp/gui_check --size 1585x1850 --compare old_dashboard.png

--size WxH sets the GUI window size (default 1585x1850, the old web dashboard screenshot's size); --compare OLD.png
also writes <out>/compare.png, the old screenshot and gui.png side by side (tools/compare_shots.py).
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState, PointCloud2
from std_msgs.msg import String

from deploy import config as cfg
from deploy.components import camera_names
from deploy.ros_util import LATCHED_QOS, SENSOR_QOS
from kinematics import contract

HERE = Path(__file__).resolve().parent
DEPLOY = HERE.parent


def domain_guard():
    dom = os.environ.get("ROS_DOMAIN_ID")
    if dom in (None, "", "0", "7"):
        sys.exit(f"refusing to run on ROS_DOMAIN_ID={dom!r}: set a test domain other than 0 and 7 (7 = the live "
                 "robot), e.g. ROS_DOMAIN_ID=46")
    return dom


class Proc:
    """A child in its own process group (Popen start_new_session: pid == pgid), output to a log file."""

    def __init__(self, name, argv, log_path):
        self.name, self.log_path = name, log_path
        self.log = open(log_path, "w")
        self.p = subprocess.Popen(argv, cwd=DEPLOY, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        self.pgid = self.p.pid
        print(f"started {name} (pgid {self.pgid}): {' '.join(argv)}", flush=True)

    def alive_group(self):
        try:
            os.killpg(self.pgid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    def stop(self):
        """SIGINT to the group, SIGKILL after 5 s. Returns the exit code of the leader."""
        for sig in (signal.SIGINT, signal.SIGKILL):
            if not self.alive_group():
                break
            try:
                os.killpg(self.pgid, sig)
            except ProcessLookupError:
                break
            t_end = time.monotonic() + 5
            while time.monotonic() < t_end and self.alive_group():
                self.p.poll()
                time.sleep(0.1)
            if sig == signal.SIGKILL:
                print(f"{self.name}: needed SIGKILL", flush=True)
        try:
            self.p.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
        self.log.close()
        return self.p.returncode

    def text(self):
        try:
            return Path(self.log_path).read_text(errors="replace")
        except OSError:
            return ""


class Checker(Node):
    def __init__(self, topics):
        super().__init__("station_check")
        self.lock = threading.Lock()
        self.stamps = {t: deque(maxlen=5000) for t, _, _ in topics}
        for topic, typ, qos in topics:
            self.create_subscription(typ, topic, lambda m, t=topic: self._hit(t), qos)
        self.policy_states = []            # (t, status, message)
        self.tracker_state = None
        self.create_subscription(String, contract.POLICY_STATE, self.on_policy_state, LATCHED_QOS)
        self.create_subscription(String, contract.TRACKER_STATE, self.on_tracker_state, LATCHED_QOS)
        self.cmd_pub = self.create_publisher(String, contract.POLICY_COMMAND, 10)
        self.robot_cmds = None             # {topic: count}, once watching

    def _hit(self, topic):
        with self.lock:
            self.stamps[topic].append(time.monotonic())

    def on_policy_state(self, msg):
        st = json.loads(msg.data)
        with self.lock:
            last = self.policy_states[-1] if self.policy_states else None
            if last is None or (last[1], last[2]) != (st.get("status"), st.get("message")):
                self.policy_states.append((time.monotonic(), st.get("status"), st.get("message")))
                print(f"  /policy/state: {st.get('status')}  {st.get('message')!r}", flush=True)

    def on_tracker_state(self, msg):
        self.tracker_state = json.loads(msg.data)

    def status(self):
        with self.lock:
            return self.policy_states[-1][1] if self.policy_states else None

    def watch_robot_commands(self):
        """Count everything on the robot command topics from now on."""
        self.robot_cmds = {contract.HAND_COMMAND: 0, contract.ARM_POSE_CMD: 0}

        def hit(topic):
            with self.lock:
                self.robot_cmds[topic] += 1
        self.create_subscription(JointState, contract.HAND_COMMAND, lambda m: hit(contract.HAND_COMMAND), 10)
        self.create_subscription(PoseStamped, contract.ARM_POSE_CMD, lambda m: hit(contract.ARM_POSE_CMD), 10)

    def rate(self, topic, t0, t1):
        with self.lock:
            n = sum(1 for t in self.stamps[topic] if t0 <= t <= t1)
        return n / max(t1 - t0, 1e-6)

    def send(self, cmd):
        assert cmd in ("preview", "stop"), cmd          # never start/home from a test
        self.cmd_pub.publish(String(data=cmd))


def wait_for(pred, timeout, step=0.2):
    t_end = time.monotonic() + timeout
    while time.monotonic() < t_end:
        if pred():
            return True
        time.sleep(step)
    return pred()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n", 1)[1])
    ap.add_argument("--out", required=True, help="directory for gui.png, gui.<Dock>.png and the child logs")
    ap.add_argument("--policy", action="store_true", help="also run policy_node and put it in preview")
    ap.add_argument("--no-fake", action="store_true", help="don't start tools/fake_station.py (one runs already)")
    ap.add_argument("--after", type=float, default=12.0, help="GUI screenshot after this many seconds")
    ap.add_argument("--policy-timeout", type=float, default=90.0, help="s to wait for policy_node to report idle")
    ap.add_argument("--size", default="1585x1850", help="GUI window size WxH (passed to the app's --size)")
    ap.add_argument("--compare", metavar="OLD.png", help="also write <out>/compare.png: OLD.png | gui.png")
    ap.add_argument("--fake-args", default="--hand-motion --arm-motion", help="extra fake_station arguments")
    args = ap.parse_args()
    try:
        w_, h_ = (int(v) for v in args.size.lower().split("x"))
        assert w_ > 0 and h_ > 0
    except (ValueError, AssertionError):
        ap.error(f"--size must be WxH, e.g. 1585x1850, not {args.size!r}")
    if args.compare and not Path(args.compare).is_file():
        ap.error(f"--compare: no such file {args.compare}")
    dom = domain_guard()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    print(f"gui_check: ROS_DOMAIN_ID={dom}, output in {out}", flush=True)

    conf = cfg.load()
    cams = camera_names(conf)
    n_cams = len(cams)
    # topic, msg type, qos, minimum rate (Hz) for PASS
    fake = [(contract.HAND_STATE, JointState, 10, 80), (contract.ARM_POSE, PoseStamped, 10, 25),
            (contract.ARM_JOINT_STATE, JointState, 10, 25), (contract.OBJECT_POINTS, PointCloud2, 10, 1.5),
            (contract.TRACKER_METRICS, String, 10, 1.5)]
    for c in cams:
        fake += [(contract.camera_color(c), Image, SENSOR_QOS, 10), (contract.camera_depth(c), Image, SENSOR_QOS, 10)]
    policy_topics = [(contract.POLICY_ACTION_HAND, JointState, 10, 8), (contract.POLICY_ACTION_ARM, PoseStamped, 10, 8),
                     (contract.POLICY_METRICS, String, 10, 8)]
    topics = fake + (policy_topics if args.policy else [])

    rclpy.init()
    node = Checker([(t, ty, q) for t, ty, q, _ in topics])
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()

    checks = []                                    # (name, ok, detail)
    check = lambda name, ok, detail="": checks.append((name, bool(ok), detail))  # noqa: E731
    procs = []
    py = sys.executable
    gui = None
    try:
        if not args.no_fake:
            dur = args.after + args.policy_timeout + 120
            procs.append(Proc("fake_station", [py, str(HERE / "fake_station.py"), "--duration", str(dur),
                                               *args.fake_args.split()], out / "fake_station.log"))
            ok = wait_for(lambda: node.rate(contract.HAND_STATE, time.monotonic() - 1, time.monotonic()) > 10, 30)
            check("fake_station publishing", ok, "hand state seen" if ok else "no hand state within 30 s")

        if args.policy:
            pn = Proc("policy_node", [py, "-m", "deploy.nodes.policy_node"], out / "policy_node.log")
            procs.append(pn)
            ok = wait_for(lambda: node.status() == "idle" or pn.p.poll() is not None, args.policy_timeout)
            ok = ok and node.status() == "idle"
            check("policy_node up (idle)", ok, "" if ok else f"status {node.status()}, exit {pn.p.poll()}")
            if ok:
                wait_for(lambda: node.rate(contract.OBJECT_POINTS, time.monotonic() - 2, time.monotonic()) > 0, 10)
                time.sleep(0.5)
                node.send("preview")
                ok = wait_for(lambda: node.status() in ("preview", "fault"), 10) and node.status() == "preview"
                last = node.policy_states[-1] if node.policy_states else None
                check("preview accepted", ok, f"status {last[1]!r}, message {last[2]!r}" if last else "no state")
                if ok:
                    node.watch_robot_commands()

        gui_png = out / "gui.png"
        for f in [*out.glob("gui*.png"), out / "compare.png"]:
            f.unlink(missing_ok=True)
        t_gui = time.monotonic()
        gui = Proc("gui", [py, "-m", "deploy.station.app", "--screenshot", str(gui_png), "--after", str(args.after),
                         "--size", args.size],
                   out / "gui.log")
        procs.append(gui)
        try:
            gui.p.wait(timeout=args.after + 60)
        except subprocess.TimeoutExpired:
            pass
        t_end = time.monotonic()
        code = gui.p.poll()
        check("GUI exited by itself, code 0", code == 0, f"exit code {code}")
        check("screenshot saved", gui_png.exists(), str(gui_png))
        log = gui.text()
        tbs = log.count("Traceback")
        check("GUI log without tracebacks", tbs == 0, f"{tbs} traceback(s), see {gui.log_path}" if tbs else "")
        if args.compare and gui_png.exists():
            from compare_shots import compose
            try:
                cmp_png = compose(args.compare, gui_png, out / "compare.png", labels=("old (web)", f"new ({args.size})"))
                check("compare.png written", True, str(cmp_png))
            except Exception as e:  # noqa: BLE001  (report, don't abort the run)
                check("compare.png written", False, repr(e))

        # rates over the GUI's run (skip its first 2 s: subscriptions settle)
        t0 = min(t_gui + 2, t_end - 1)
        for topic, _, _, need in topics:
            r = node.rate(topic, t0, t_end)
            check(f"rate {topic}", r >= need, f"{r:.1f} Hz (need >= {need})")
        if node.tracker_state is not None or not args.no_fake:
            st = node.tracker_state or {}
            check("tracker state latched", st.get("status") == "tracking", json.dumps(st)[:120])
        if args.policy and node.robot_cmds is not None:
            with node.lock:
                states = [s for t, s, _ in node.policy_states if t >= t_gui]
                cmds = dict(node.robot_cmds)
            check("policy stayed in preview during GUI run", node.status() == "preview" and
                  all(s == "preview" for s in states), f"states since GUI start: {states or ['preview']}")
            for topic, n in cmds.items():
                check(f"nothing on {topic}", n == 0, f"{n} message(s)")
            node.send("stop")
            wait_for(lambda: node.status() == "idle", 5)
            check("policy stop -> idle", node.status() == "idle", f"status {node.status()}")
    finally:
        for p in reversed(procs):
            if p.p.poll() is None or p.alive_group():
                p.stop()
            else:
                p.log.close()
        left = [p.name for p in procs if p.alive_group()]
        check("nothing started is left running", not left, ", ".join(left))
        ex.shutdown(timeout_sec=2)
        node.destroy_node()
        rclpy.try_shutdown()

    print("\n=== gui_check summary ===")
    w = max(len(n) for n, _, _ in checks)
    for name, ok, detail in checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name:<{w}}  {detail}")
    pngs = sorted([*out.glob("gui*.png"), *out.glob("compare.png")])
    print("\nscreenshots:\n" + "\n".join(f"  {p}" for p in pngs) if pngs else "\nno screenshots")
    print(f"logs: {', '.join(str(p.log_path) for p in procs)}")
    sys.exit(0 if all(ok for _, ok, _ in checks) else 1)


if __name__ == "__main__":
    main()
