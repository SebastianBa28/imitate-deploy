"""Live inputs shared by the two calibration scripts: the OAKs (opened directly through deploy.hw.oak at SIZE, the
largest output of the full-sensor mode, so oak_node must not be running), the end-effector pose from ROS, and the run folder."""
import collections
import datetime
import hashlib
import json
import threading
import time
from pathlib import Path

import numpy as np

SIZE = (1344, 1008)          # calibrate at deploy.hw.oak's largest size (MAX_W x MAX_H, full field of view);
                             # deployment scales K down from it (cameras.width/height, also 4:3)
REPO_ROOT = Path(__file__).resolve().parents[2]


class OakReader(threading.Thread):
    """One OAK: keeps the newest frames; collect() returns the next n frames captured after a time."""

    def __init__(self, name, mxid, fps, ir_ma, lens=None, focal_scale=1.0):
        super().__init__(daemon=True, name=name)
        import depthai as dai

        from deploy.hw.oak import OakCamera
        self.name = name
        self.cam = OakCamera(mxid, SIZE[0], SIZE[1], fps, ir_ma, lens=lens, focal_scale=focal_scale)
        calib = self.cam.device.readCalibration()
        a = dai.CameraBoardSocket.CAM_A
        self.K = np.array(self.cam.K, np.float64)          # factory K, focal scaled for a refocused lens
        self.dist = np.array(calib.getDistortionCoefficients(a), np.float64)    # 14 rational coefficients
        self.mxid = mxid
        self.clock_offset = time.time() - time.monotonic()   # depthai timestamps are host steady_clock
        self.frames = collections.deque(maxlen=30)            # (t_capture, bgr, depth uint16 mm)
        self.cond = threading.Condition()
        self.running, self.error = True, None

    def run(self):
        try:
            while self.running:
                group = self.cam.queue.tryGet()
                if group is None:
                    time.sleep(0.002)
                    continue
                c, d = group["rgb"], group["depth"]
                t = c.getTimestamp().total_seconds() + self.clock_offset
                with self.cond:
                    self.frames.append((t, self.cam.bgr(c), d.getFrame()))
                    self.cond.notify_all()
        except Exception as e:  # noqa: BLE001  (unplugged)
            self.error = f"{type(e).__name__}: {e}"

    def latest(self):
        with self.cond:
            return self.frames[-1] if self.frames else None

    def collect(self, after, n, timeout=5.0):
        end = time.time() + timeout
        with self.cond:
            while True:
                got = [f for f in self.frames if f[0] >= after]
                if len(got) >= n:
                    return got[:n]
                left = end - time.time()
                if left <= 0 or self.error:
                    raise RuntimeError(f"{self.name}: only {len(got)}/{n} frames in {timeout} s "
                                       f"({self.error or 'timeout'})")
                self.cond.wait(left)

    def close(self):
        self.running = False
        self.join(2.0)
        self.cam.close()


def open_cameras(names, fps=15, ir_ma=None):
    """{name: started OakReader} for contract.CAMERAS, same naming as oak_node (station.yaml cameras.mxid)."""
    from deploy import config as cfg
    from deploy.hw.oak import assign, connected_mxids, lens_for
    conf = cfg.load()["cameras"]
    ir_ma = conf.get("ir_projector_ma", 0) if ir_ma is None else ir_ma
    mxids = assign(names, conf.get("mxid"), connected_mxids())
    cams = {}
    try:
        for n in names:
            cams[n] = OakReader(n, mxids[n], fps, ir_ma, **lens_for(conf, n))
            c = cams[n].cam
            print(f"  {n}: {c.product} {mxids[n]}, USB {c.usb}, lens {c.lens}"
                  + ("" if c.lens == c.lens_factory else f" (factory {c.lens_factory}, focal x{c.focal_scale:.4f})"))
    except BaseException:
        close_cameras(cams)
        raise
    for c in cams.values():
        c.start()
    return cams


def close_cameras(cams):
    for c in cams.values():
        try:
            c.close()
        except Exception:  # noqa: BLE001
            pass


def depth_at(depth_mm, uv, win=4):
    """Sensor depth (m) at each pixel: median of the valid pixels in a (2*win+1)^2 window, NaN if under half valid."""
    H, W = depth_mm.shape
    out = np.full(len(uv), np.nan)
    for j, (u, v) in enumerate(uv):
        u, v = int(round(u)), int(round(v))
        if win <= u < W - win and win <= v < H - win:
            patch = depth_mm[v - win:v + win + 1, u - win:u + win + 1]
            good = patch[patch > 0]
            if len(good) >= patch.size // 2:
                out[j] = np.median(good) / 1000.0
    return out


def run_dir(name):
    """<repo>/raw_data/calib/<name>_<mon><day>[_N]/ (raw_data/ is gitignored)."""
    base = REPO_ROOT / "raw_data" / "calib"
    stem = f"{name}_{datetime.date.today().strftime('%b%d').lower()}"
    d, n = base / stem, 1
    while d.exists():
        d, n = base / f"{stem}_{n}", n + 1
    d.mkdir(parents=True)
    return d


def write_json(path, data):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(path)


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_key():
    """'capture' | 'delete' | 'quit' | None, from the preview window OR the terminal.

    The window: Enter / keypad Enter / space, d, q. The terminal (fallback; the Qt preview window doesn't always
    get key events): an empty line (Enter) = capture, 'd' + Enter, 'q' + Enter. Also pumps the window's events, so
    call it once per loop instead of cv2.waitKey."""
    import select
    import sys

    import cv2
    key = cv2.waitKey(1)
    if key != -1:
        k = key & 0xFF
        if k in (13, 10, 141, ord(" ")):    # Enter, keypad Enter (X11 keysym 0xff8d), space
            return "capture"
        if k == ord("d"):
            return "delete"
        if k == ord("q"):
            return "quit"
        print(f"  (key code {key} ignored)", flush=True)
    if sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
        line = sys.stdin.readline().strip().lower()
        return {"": "capture", "c": "capture", "d": "delete", "q": "quit"}.get(line)
    return None


def confirm(question):
    try:
        return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


# ----------------------------------------------------------------------------- arm pose (hand-eye only)
def quat_mean(quats):
    q = np.array(quats, dtype=float)
    q[np.sum(q * q[0], axis=1) < 0] *= -1
    m = q.mean(0)
    return m / np.linalg.norm(m)


def quat_angle_deg(a, b):
    return float(np.degrees(2 * np.arccos(np.clip(abs(np.dot(a, b)), -1.0, 1.0))))


def pose_stats(samples):
    """(mean position, mean quat xyzw, largest deviation mm, largest deviation deg) of (t, pos, quat, frame)."""
    pos = np.array([s[1] for s in samples])
    quats = [s[2] for s in samples]
    p, q = pos.mean(0), quat_mean(quats)
    return p, q, float(np.max(np.linalg.norm(pos - p, axis=1)) * 1000), max(quat_angle_deg(q, x) for x in quats)


class ArmListener:
    """Buffers the end-effector pose (contract.ARM_POSE) with host receive times. Subscribes only."""

    def __init__(self, topic):
        import rclpy
        from geometry_msgs.msg import PoseStamped

        from deploy.ros_util import pose_from_msg
        rclpy.init()
        self.rclpy = rclpy
        self.node = rclpy.create_node("calibrate_handeye")
        self.poses = collections.deque(maxlen=600)    # (t_host, pos, quat_xyzw, frame_id)
        self.lock = threading.Lock()

        def on_pose(msg):
            pos, quat = pose_from_msg(msg)
            with self.lock:
                self.poses.append((time.time(), np.asarray(pos, float), np.asarray(quat, float), msg.header.frame_id))

        self.node.create_subscription(PoseStamped, topic, on_pose, 50)
        self.executor = rclpy.executors.SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.thread.start()

    def window(self, t0, t1):
        with self.lock:
            return [p for p in self.poses if t0 <= p[0] <= t1]

    def last(self):
        with self.lock:
            return self.poses[-1] if self.poses else None

    def still(self, span_s, max_mm, max_deg):
        """(is_still, text) over the last span_s seconds."""
        last = self.last()
        if last is None:
            return False, "no arm pose"
        if time.time() - last[0] > 0.5:
            return False, f"arm pose stale ({time.time() - last[0]:.1f} s)"
        samples = self.window(time.time() - span_s, time.time())
        if len(samples) < 3:
            return False, "too few arm poses"
        _, _, mm, deg = pose_stats(samples)
        if mm > max_mm or deg > max_deg:
            return False, f"arm moving ({mm:.1f} mm, {deg:.2f} deg)"
        return True, f"arm still ({mm:.2f} mm)"

    def close(self):
        self.rclpy.try_shutdown()
        self.executor.shutdown(timeout_sec=1.0)
        self.thread.join(1.0)
        self.node.destroy_node()
