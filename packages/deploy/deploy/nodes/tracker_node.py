"""Live object points for the policy: segment once, track online in every camera, lift with depth, fuse.

On `init` (TRACKER_COMMAND, the dashboard's "Track objects"): Grounding DINO + SAM 2 on the latest frame of
every camera (vision.prompts), sample vision.n_points per object inside the masks (each camera its share,
then cross-camera queries where the other camera sees the same point), start one CoTracker3 online per camera.
Then frames are tracked at vision.tracker.fps (10 = the rate the training data was tracked at): every camera on
the same ticks, frames missed during a window call worked through afterwards (deploy/vision/schedule.py), each
tracked, lifted with that camera's depth (cam_world_calib.json: depth correction, intrinsics, T_world_cam;
world_base_calib.json: T_base_world)
and fused per slot (deploy/vision/*). Publishes OBJECT_POINTS (robot base frame, fixed slots, NaN = not tracked
now) whenever a camera has a new estimate, and TRACKER_STATE (latched JSON: status idle|initializing|tracking|lost,
message, cameras, prompts, init report; 1 Hz and on change). `stop` stops tracking.
Every tracking tick also publishes TRACKER_METRICS (JSON: frame times, compute per camera, whether a new estimate
came out; see tick_metrics); the dashboard charts its numbers.
Needs torch (pixi `vision` feature) and a GPU.

    python -m deploy.nodes.tracker_node
    python -m deploy.nodes.tracker_node --ros-args -p cameras:="[oak]" -p fps:=30    # override vision.cameras /
                                                                                     # vision.tracker.fps (benchmarks)
"""
import json
import queue
import threading
import time

import numpy as np
import rclpy
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Image, PointCloud2
from std_msgs.msg import String

from deploy import config as cfg
from deploy.ros_util import LATCHED_QOS, SENSOR_QOS, image_to_numpy, points_msg, stamp_to_sec
from deploy.vision.camera_model import load_cameras
from deploy.vision.schedule import TickScheduler
from deploy.vision.stream import StreamingObjectTracker
from kinematics import contract


class TrackerNode(Node):
    def __init__(self):
        super().__init__("tracker_node")
        conf = cfg.load()
        vc, cc = conf["vision"], conf["cameras"]
        tc = vc.get("tracker") or {}
        # ROS parameters override station.yaml (benchmarks: 1 vs 2 cameras, 10 vs 30 Hz without editing the file)
        dyn = ParameterDescriptor(dynamic_typing=True)
        names = self.declare_parameter("cameras", list(vc.get("cameras") or contract.CAMERAS), dyn).value
        self.names = [str(c) for c in names]
        unknown = [c for c in self.names if c not in contract.CAMERAS]
        if not self.names or unknown:
            raise ValueError(f"cameras must be a non-empty subset of {list(contract.CAMERAS)}, got {self.names}")
        fps = float(self.declare_parameter("fps", float(tc.get("fps", 10)), dyn).value)
        self.cams = load_cameras(cfg.resolve(cc["cam_world_calib"]), cfg.resolve(cc["world_base_calib"]),
                                 self.names, (cc["width"], cc["height"]),
                                 vc.get("depth_correction", True), tuple(vc.get("z_range_m", (0.15, 1.5))))
        sc, qc, fc = vc.get("segment") or {}, vc.get("queries") or {}, vc.get("fusion") or {}
        self.fps = fps
        self.period = 1.0 / fps
        self.lost_s = float(vc.get("lost_s", 2.0))
        # ticks: one period apart, the same for every camera; behind by more than max_lag_s -> drop ticks
        self.sched = TickScheduler(self.names, self.period, float(tc.get("max_lag_s", 0.6)), stall_s=1.0)
        self.prompts = list(vc["prompts"])
        device = vc.get("device", "cuda")

        import torch  # noqa: F401  (fail here, with a clear message, outside the vision env)
        from deploy.vision.cotracker_stream import CoTrackerStream, load_model
        from deploy.vision.segment import Segmenter

        t0 = time.monotonic()
        segmenter = Segmenter(device, sc.get("dino_model", "IDEA-Research/grounding-dino-base"),
                              sc.get("sam_backend", "transformers"), sc.get("sam_model", "facebook/sam2.1-hiera-large"),
                              sc.get("box_thr", 0.25), sc.get("box_max_area"))
        models = {c: load_model(tc.get("hub_dir", "~/.cache/torch/hub/facebookresearch_co-tracker_main"), device)
                  for c in self.names}
        self.get_logger().info(f"models loaded in {time.monotonic() - t0:.1f} s")
        make = lambda c: CoTrackerStream(models[c], device, tc.get("max_side", 512),  # noqa: E731
                                         tc.get("speculative_every", 0), tc.get("amp", "bf16"))
        self.tracker = StreamingObjectTracker(
            self.cams, segmenter, make, self.prompts, vc["n_points"], qc.get("cross_camera", True),
            qc.get("depth_tol_m", 0.008), qc.get("depth_tol_rel", 0.01), qc.get("mask_dilate_px", 3),
            vc.get("lift_radius_px", 4), fc.get("gate_m", 0.02), fc.get("max_dt_s", 0.1), vc.get("seed", 0))

        self.lock = threading.Lock()
        self.color, self.depth = {c: {} for c in self.names}, {c: {} for c in self.names}   # stamp -> msg
        self.latest = {}              # cam -> (t, color msg, depth msg), newest complete pair
        self.commands = queue.Queue()
        self.status, self.message, self.report = "idle", "send init to start tracking", None
        self.last_pub_t, self.last_seen = 0.0, {}

        for c in self.names:
            self.create_subscription(Image, contract.camera_color(c), self.on_image(c, "color"), SENSOR_QOS)
            self.create_subscription(Image, contract.camera_depth(c), self.on_image(c, "depth"), SENSOR_QOS)
        self.create_subscription(String, contract.TRACKER_COMMAND, self.on_command, 10)
        self.points_pub = self.create_publisher(PointCloud2, contract.OBJECT_POINTS, 5)
        self.metrics_pub = self.create_publisher(String, contract.TRACKER_METRICS, 50)
        self.state_pub = self.create_publisher(String, contract.TRACKER_STATE, LATCHED_QOS)
        self.create_timer(1.0, self.publish_state)
        self.publish_state()
        self.tick = 0
        self.get_logger().info(f"cameras {self.names}, tracking at {self.fps:g} Hz per camera")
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
                    self.sched.add(cam, t, (c, d))
                for buf in (self.color[cam], self.depth[cam]):  # keep the last few unmatched
                    for k in sorted(buf)[:-4]:
                        del buf[k]
        return cb

    def on_command(self, msg):
        cmd = msg.data.strip().lower()
        if cmd in ("init", "stop"):
            self.commands.put(cmd)
        else:
            self.get_logger().warning(f"unknown tracker command {cmd!r}")

    # --- worker thread (all GPU work) -------------------------------------------------------
    def frame(self, cam):
        with self.lock:
            e = self.latest.get(cam)
        if e is None:
            return None
        t, c, d = e
        return t, image_to_numpy(c), image_to_numpy(d)

    def work(self):
        while self.running and rclpy.ok():
            try:
                cmd = self.commands.get_nowait()
            except queue.Empty:
                cmd = None
            if cmd == "init":
                self.do_init()
            elif cmd == "stop":
                self.sched.stop()
                self.tracker.stop()
                self.set_status("idle", "stopped")
            if not self.tracker.tracking:
                time.sleep(0.02)
                continue
            # Lockstep: every tracking camera on the same ticks (TickScheduler), then one fused output per tick. All
            # trackers keep the same push count since init, so their CoTracker windows commit on the same tick and
            # output() fuses estimates of the same instant. (Updating and publishing camera by camera made the other
            # camera's estimate ~0.25 s older than fusion.max_dt_s: every output came from one camera only.)
            # Ticks missed while a window call blocked are worked through afterwards (~2 ms each between windows),
            # so the frames tracked stay vision.tracker.fps apart.
            r = self.sched.next(time.time())
            if r is None:
                time.sleep(0.005)
                continue
            _, picks, info = r
            if info["stalled"]:
                self.get_logger().warning(f"{', '.join(info['stalled'])}: no new frame for {self.sched.stall_s:.0f} s, "
                                          "tracking without it", throttle_duration_sec=5.0)
            t_start = time.time()
            compute, new = {}, {}
            for c, (t, (cmsg, dmsg)) in picks.items():
                t0 = time.perf_counter()
                self.tracker.update(c, image_to_numpy(cmsg), image_to_numpy(dmsg), t)
                compute[c] = time.perf_counter() - t0
                e = self.tracker.latest.get(c)
                new[c] = e is not None and e[3] == t
            out = self.publish()
            self.tick_metrics(t_start, {c: t for c, (t, _) in picks.items()}, compute, new, out, info)

    def do_init(self):
        self.set_status("initializing", "segmenting")
        self.sched.stop()
        frames, t_init = {}, {}
        for c in self.names:
            f = self.frame(c)
            if f is None:
                self.set_status("idle", f"init: no frames from {c} (is oak_node running?)")
                return
            frames[c] = (f[1], f[2])
            t_init[c] = f[0]
        ts = list(t_init.values())
        if max(ts) - min(ts) > 0.1:
            self.get_logger().warning(f"init frames {1e3 * (max(ts) - min(ts)):.0f} ms apart")
        try:
            t0 = time.perf_counter()
            report = self.report = self.tracker.init(frames)
        except Exception as e:  # noqa: BLE001
            self.set_status("idle", f"init failed: {e}")
            return
        self.sched.start({c: t for c, t in t_init.items() if c in self.tracker.trackers})
        self.last_pub_t, self.last_seen = 0.0, {}
        parts = []
        for k, p in enumerate(self.prompts):
            per = report["objects"][k]["per_camera"]
            parts.append(f"{p}: " + ", ".join(f"{c} {v['sampled']}+{v['cross']}" for c, v in per.items()))
        msg = (f"tracking {report['filled']} points ({report['two_view']} in two views) after "
               f"{time.perf_counter() - t0:.1f} s; " + "; ".join(parts))
        self.set_status("tracking", msg)

    def tick_metrics(self, t_start, t_frame, compute, new, out, info):
        """One JSON object per tick on TRACKER_METRICS. Times are wall-clock s (the camera stamps' clock):
        t_start/t_end: the tick's processing; t_frame: capture time per camera; compute: tracker.update per camera
        (CoTracker + lift); new: camera produced an estimate this tick; published: an OBJECT_POINTS went out
        (with its valid points per object, points fused from two views, and slots where the views disagreed);
        dropped: ticks dropped since init because the worker fell behind by more than max_lag_s; lag: newest frame
        received - this tick's frame (s): how far behind the worker is."""
        self.tick += 1
        m = {"tick": self.tick, "fps": self.fps, "cameras": self.names, "t_start": t_start, "t_end": time.time(),
             "t_frame": t_frame, "compute": compute, "new": new, "published": out is not None,
             "dropped": info["dropped"], "lag": info["lag"], "stalled": info["stalled"]}
        if out is not None:
            m.update(t_out=out.t, valid=out.stats["valid"], two_view=out.stats["two_view"],
                     disagree=out.stats["disagree"], used=out.stats["used"])
        self.metrics_pub.publish(String(data=json.dumps(m)))

    def publish(self):
        """Publishes OBJECT_POINTS when the fused output is new; returns it (else None)."""
        out = self.tracker.output()
        if out is None or out.t <= self.last_pub_t:
            return None
        self.last_pub_t = out.t
        stamp = Time(nanoseconds=int(out.t * 1e9)).to_msg()
        self.points_pub.publish(points_msg(stamp, contract.ARM_FRAME, out.xyz, out.obj_id))
        now = time.time()
        lost = []
        for p, n in out.stats["valid"].items():
            if n > 0:
                self.last_seen[p] = now
            elif now - self.last_seen.setdefault(p, now) > self.lost_s:
                lost.append(p)
        if lost and self.status == "tracking":
            self.set_status("lost", f"no tracked points on {', '.join(lost)} for {self.lost_s:.0f} s: send init again")
        elif not lost and self.status == "lost":
            self.set_status("tracking", "points back")
        return out

    # --- state ------------------------------------------------------------------------------
    def set_status(self, status, message):
        self.status, self.message = status, message
        self.publish_state()
        if status == "lost":
            self.get_logger().warning(f"{status}: {message}")
        else:
            self.get_logger().info(f"{status}: {message}")

    def publish_state(self):
        st = {"status": self.status, "message": self.message, "cameras": self.names, "prompts": self.prompts,
              "report": self.report}
        self.state_pub.publish(String(data=json.dumps(st)))

    def stop(self):
        self.running = False
        self.worker.join(timeout=2.0)


def main():
    rclpy.init()
    node = TrackerNode()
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
