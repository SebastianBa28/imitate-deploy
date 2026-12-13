"""Live object points for the policy from FoundationPose (deploy/vision/fp_tracker.py): the same topics as the
CoTracker tracker_node, so policy_node and the station GUI don't change.

On `init` (TRACKER_COMMAND, the GUI's "Track objects"): Grounding DINO + SAM 2 find each object (vision.prompts)
on the latest frame of the cameras (vision.cameras), FoundationPose registers its mesh (vision.fp.objects). Then
every new frame of every camera is tracked (at most vision.fp.max_fps; frames that arrive meanwhile are skipped,
always the newest is used) and the objects' fixed slots are published on OBJECT_POINTS (robot base frame, slots
= config/meshes/<object>_points.npy moved by the pose). TRACKER_STATE (latched JSON: status
idle|initializing|tracking|lost, message, cameras, prompts, init report; 1 Hz and on change): "lost" when an
object's best fit stays below vision.fp.fit_min for vision.lost_s (FoundationPose keeps a pose; send init again
to re-register). "profile <config>" (the GUI's object choice): track the objects of another config
(vision.prompts, fp.objects, n_points; the networks stay loaded, so it takes seconds), then init again. TRACKER_METRICS per tracked frame: compute per camera, fit and valid points per object, lag,
skipped frames.
Frames come from oak_node (contract.camera_color/depth): this node never opens a camera.
Needs the pixi `pose` env and a GPU.

    pixi run --as-is -e pose python -m deploy.nodes.fp_tracker_node
"""
import json
import queue
import threading
import time

import rclpy
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Image, PointCloud2
from std_msgs.msg import String

from deploy import config as cfg
from deploy.ros_util import LATCHED_QOS, SENSOR_QOS, image_to_numpy, points_msg, stamp_to_sec
from deploy.vision.camera_model import load_cameras
from kinematics import contract


class FPTrackerNode(Node):
    def __init__(self):
        super().__init__("tracker_node")
        conf = cfg.load()
        self.config = cfg.current_path()
        vc, cc = conf["vision"], conf["cameras"]
        fc = vc.get("fp") or {}
        dyn = ParameterDescriptor(dynamic_typing=True)
        names = self.declare_parameter("cameras", list(vc.get("cameras") or contract.CAMERAS), dyn).value
        self.names = [str(c) for c in names]
        unknown = [c for c in self.names if c not in contract.CAMERAS]
        if not self.names or unknown:
            raise ValueError(f"cameras must be a non-empty subset of {list(contract.CAMERAS)}, got {self.names}")
        self.max_fps = float(self.declare_parameter("max_fps", float(fc.get("max_fps", 30)), dyn).value)
        self.cams = load_cameras(cfg.resolve(cc["cam_world_calib"]), cfg.resolve(cc["world_base_calib"]),
                                 self.names, (cc["width"], cc["height"]),
                                 vc.get("depth_correction", True), tuple(vc.get("z_range_m", (0.15, 1.5))))
        self.prompts = list(vc["prompts"])
        self.lost_s = float(vc.get("lost_s", 2.0))
        sc = vc.get("segment") or {}

        import torch  # noqa: F401  (fail here, with a clear message, outside the GPU env)
        from deploy.vision.fp_tracker import FoundationPoseTracker
        from deploy.vision.segment import Segmenter

        t0 = time.monotonic()
        segmenter = Segmenter(vc.get("device", "cuda"), sc.get("dino_model", "IDEA-Research/grounding-dino-base"),
                              sc.get("sam_backend", "transformers"), sc.get("sam_model", "facebook/sam2.1-hiera-large"),
                              sc.get("box_thr", 0.25), sc.get("box_max_area"))
        self.tracker = FoundationPoseTracker(
            self.cams, segmenter, self.prompts, fc.get("objects", ["cube", "tray"]), vc["n_points"],
            fc.get("mesh_dir", "config/meshes"), fc.get("reg_iter", 5), fc.get("track_iter", 2),
            fc.get("fit_tol_m", 0.015), fc.get("fit_min", 0.5), fc.get("agree_mm", 15.0), fc.get("agree_deg", 10.0),
            fc.get("drop_weak", False), log=self.get_logger().info, switch_margin=fc.get("switch_margin", 0.15))
        self.get_logger().info(f"models loaded in {time.monotonic() - t0:.1f} s")

        self.lock = threading.Lock()
        self.color, self.depth = {c: {} for c in self.names}, {c: {} for c in self.names}   # stamp -> msg
        self.latest = {}              # cam -> (t, color msg, depth msg), newest complete pair
        self.n_pairs = {c: 0 for c in self.names}
        self.commands = queue.Queue()
        self.status, self.message, self.report = "idle", "send init to start tracking", None
        self.registered_t = None     # ROS time of the last complete registration while it is being tracked (policy:
                                     # a Start right after "Track objects" reuses it instead of registering again)
        self.last_good = {}
        self.tick = 0

        for c in self.names:
            self.create_subscription(Image, contract.camera_color(c), self.on_image(c, "color"), SENSOR_QOS)
            self.create_subscription(Image, contract.camera_depth(c), self.on_image(c, "depth"), SENSOR_QOS)
        self.create_subscription(String, contract.TRACKER_COMMAND, self.on_command, 10)
        self.points_pub = self.create_publisher(PointCloud2, contract.OBJECT_POINTS, 5)
        self.metrics_pub = self.create_publisher(String, contract.TRACKER_METRICS, 50)
        self.state_pub = self.create_publisher(String, contract.TRACKER_STATE, LATCHED_QOS)
        self.create_timer(1.0, self.publish_state)
        self.publish_state()
        self.get_logger().info(f"FoundationPose tracker, cameras {self.names}, objects "
                               f"{dict(zip(self.prompts, self.tracker.objects))}")
        self.get_logger().info(f"idle: send init on {contract.TRACKER_COMMAND} to start tracking")
        self.running = True
        self.worker = threading.Thread(target=self.work, daemon=True)
        self.worker.start()

    # --- inputs (ROS thread) ----------------------------------------------------------------
    def on_image(self, cam, kind):
        def cb(msg):
            t = stamp_to_sec(msg.header.stamp)
            with self.lock:
                mine, other = (self.color, self.depth) if kind == "color" else (self.depth, self.color)
                mine[cam][t] = msg
                if t in other[cam]:                            # oak_node stamps colour and depth alike
                    c, d = (msg, other[cam][t]) if kind == "color" else (other[cam][t], msg)
                    self.latest[cam] = (t, c, d)
                    self.n_pairs[cam] += 1
                for buf in (self.color[cam], self.depth[cam]):  # keep the last few unmatched
                    for k in sorted(buf)[:-4]:
                        del buf[k]
        return cb

    def on_command(self, msg):
        raw = msg.data.strip()
        cmd = raw.lower()
        if cmd.startswith("profile "):
            self.commands.put(("profile", raw.split(None, 1)[1]))
        elif cmd in ("init", "stop"):
            self.commands.put(cmd)
        else:
            self.get_logger().warning(f"unknown tracker command {cmd!r}")

    # --- worker thread (all GPU work) -------------------------------------------------------
    def frames(self, after=None):
        """{cam: (t, rgb, depth mm)} of the newest pair per camera (only cameras with a pair newer than after[cam]),
        and the number of pairs received per camera so far."""
        with self.lock:
            sel = {c: e for c, e in self.latest.items() if after is None or e[0] > after.get(c, -1.0)}
            counts = dict(self.n_pairs)
        return {c: (t, image_to_numpy(cm), image_to_numpy(dm)) for c, (t, cm, dm) in sel.items()}, counts

    def work(self):
        done_t, done_n = {}, {}            # per camera: stamp and pair count of the last frame tracked
        next_t = 0.0
        while self.running and rclpy.ok():
            try:
                cmd = self.commands.get_nowait()
            except queue.Empty:
                cmd = None
            if cmd == "init":
                done_t = self.do_init()
                done_n = {}
            elif cmd == "stop":
                self.tracker.stop()
                self.set_status("idle", "stopped")
            elif isinstance(cmd, tuple):
                done_t, done_n = {}, {}
                self.do_profile(cmd[1])
            if not self.tracker.tracking or time.monotonic() < next_t:
                time.sleep(0.005)
                continue
            fr, counts = self.frames(done_t)
            if not fr:
                time.sleep(0.003)
                continue
            if self.max_fps > 0:
                next_t = time.monotonic() + 1.0 / self.max_fps
            t_start = time.time()
            try:
                compute = self.tracker.update({c: (rgb, d, t) for c, (t, rgb, d) in fr.items()})
            except Exception as e:  # noqa: BLE001
                self.tracker.stop()
                self.set_status("idle", f"tracking failed: {e!r}: send init again")
                continue
            skipped = sum(counts[c] - done_n.get(c, counts[c] - 1) - 1 for c in fr)
            for c, (t, _, _) in fr.items():
                done_t[c], done_n[c] = t, counts[c]
            out = self.publish()
            self.tick_metrics(t_start, {c: t for c, (t, _, _) in fr.items()}, compute, out, skipped)

    def do_init(self):
        """Segment + register on the newest frames. -> {cam: stamp of the frame used}."""
        self.set_status("initializing", "segmenting + registering")
        self.tracker.stop()
        fr, _ = self.frames()
        missing = [c for c in self.names if c not in fr]
        if missing:
            self.set_status("idle", f"init: no frames from {', '.join(missing)} (is oak_node running?)")
            return {}
        try:
            t0 = time.perf_counter()
            report = self.report = self.tracker.init({c: (rgb, d) for c, (t, rgb, d) in fr.items()})
        except Exception as e:  # noqa: BLE001
            self.tracker.stop()
            self.set_status("idle", f"init failed: {e}")
            return {}
        self.last_good = {}
        parts = [f"{o['prompt']} in {o['camera']} ({o['register_s']:.1f} s)" for o in report["objects"]]
        if report["missing"]:
            parts.append(f"NOT FOUND: {', '.join(report['missing'])}")
        if not report["missing"]:
            self.registered_t = self.get_clock().now().nanoseconds * 1e-9
        self.set_status("tracking", f"registered after {time.perf_counter() - t0:.1f} s: " + "; ".join(parts))
        return {c: t for c, (t, _, _) in fr.items()}

    def do_profile(self, path):
        """Track the objects of another config (one of station.profiles); the rest of its vision section is used
        too, except the cameras and the segmenter."""
        try:
            conf = cfg.load(path)
            if path not in cfg.profiles(conf).values():
                raise ValueError(f"{path} is not one of station.profiles")
            vc = conf["vision"]
            fc = vc.get("fp") or {}
            self.set_status("initializing", f"loading the objects of {path}")
            self.tracker.set_objects(vc["prompts"], fc.get("objects", ["cube", "tray"]), vc["n_points"],
                                     fc.get("mesh_dir", "config/meshes"), log=self.get_logger().info)
        except Exception as e:  # noqa: BLE001
            self.set_status("idle", f"profile {path} failed: {e}")
            return
        t = self.tracker
        t.fit_tol, t.fit_min = float(fc.get("fit_tol_m", 0.015)), float(fc.get("fit_min", 0.5))
        t.agree_mm, t.agree_deg = fc.get("agree_mm", 15.0), fc.get("agree_deg", 10.0)
        t.reg_iter, t.track_iter = int(fc.get("reg_iter", 5)), int(fc.get("track_iter", 2))
        self.prompts, self.lost_s, self.config = list(vc["prompts"]), float(vc.get("lost_s", 2.0)), path
        self.last_good, self.report = {}, None
        self.set_status("idle", f"objects {', '.join(self.prompts)} ({path}): Track objects to start")

    def tick_metrics(self, t_start, t_frame, compute, out, skipped):
        """One JSON object per tracked frame on TRACKER_METRICS (wall-clock s): t_frame capture time per camera,
        compute per camera (all objects), lag = now - newest frame, dropped = frames skipped since the last one
        (the worker was busy), plus per object valid points, fit (0..1) and fusion state."""
        self.tick += 1
        now = time.time()
        m = {"tick": self.tick, "backend": "foundationpose", "cameras": self.names, "t_start": t_start, "t_end": now,
             "t_frame": t_frame, "compute": compute, "published": out is not None, "dropped": skipped,
             "lag": now - max(t_frame.values())}
        if out is not None:
            m.update(t_out=out.t, **out.stats)
        self.metrics_pub.publish(String(data=json.dumps(m)))

    def publish(self):
        out = self.tracker.output()
        if out is None:
            return None
        stamp = Time(nanoseconds=int(out.t * 1e9)).to_msg()
        self.points_pub.publish(points_msg(stamp, contract.ARM_FRAME, out.xyz, out.obj_id))
        now = time.time()
        lost = []
        for p in self.prompts:
            if out.stats["valid"].get(p, 0) > 0 and out.stats["fit"].get(p, 0.0) >= self.tracker.fit_min:
                self.last_good[p] = now
            elif now - self.last_good.setdefault(p, now) > self.lost_s:
                lost.append(p)
        if lost and self.status == "tracking":
            self.set_status("lost", f"{', '.join(lost)}: fit below {self.tracker.fit_min:g} (or not found) for "
                                    f"{self.lost_s:.0f} s: send init again")
        elif not lost and self.status == "lost":
            self.set_status("tracking", "fit back")
        return out

    # --- state ------------------------------------------------------------------------------
    def set_status(self, status, message):
        self.status, self.message = status, message
        if status not in ("tracking", "lost"):
            self.registered_t = None
        self.publish_state()
        if status == "lost" or "failed" in message:
            self.get_logger().warning(f"{status}: {message}")
        else:
            self.get_logger().info(f"{status}: {message}")

    def publish_state(self):
        st = {"status": self.status, "message": self.message, "cameras": self.names, "prompts": self.prompts,
              "objects": self.tracker.objects, "config": self.config, "backend": "foundationpose", "report": self.report,
              "registered_t": self.registered_t}
        self.state_pub.publish(String(data=json.dumps(st)))

    def stop(self):
        self.running = False
        self.worker.join(timeout=2.0)


def main():
    rclpy.init()
    node = FPTrackerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
