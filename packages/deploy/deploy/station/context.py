"""What every GUI panel gets: config, the ROS bridge and its buffers, camera models, and a way to send commands.

Panels never touch rclpy themselves: they read the bridge's buffers (SeriesStore, HealthBoard, EventLog,
latest_image, latest_objects, policy_state, tracker_state) on the GUI thread and send commands through
run_command, which runs them on a worker thread (service calls block up to 3 s).
"""
import os
import time

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

from deploy import config as cfg
from deploy.components import camera_names
from deploy.vision.camera_model import load_cameras
from kinematics.hand_points import RobotHand


class _Result(QObject):
    done = Signal(str, str, bool, str)   # target, cmd, ok, message (delivered on the GUI thread)


class _Job(QRunnable):
    def __init__(self, fn, target, cmd, result):
        super().__init__()
        self.fn, self.target, self.cmd, self.result = fn, target, cmd, result

    def run(self):
        try:
            ok, msg = self.fn()
        except Exception as e:  # noqa: BLE001
            ok, msg = False, str(e)
        self.result.done.emit(self.target, self.cmd, ok, msg)


class StationContext:
    """Shared state for the panels. Attributes:
    conf: station.yaml (dict); bridge: StationBridge; store: SeriesStore; health: HealthBoard; events: EventLog;
    cameras: names in use (cameras.use), in order; labels: {name: label};
    cams: {name: CameraModel} at the published image size (base-frame points -> pixels: cam.from_base, cam.project,
    cam.in_image), empty if the calibration can't be loaded; robot_hand: RobotHand (keypoints of the mounted ORCA in
    the base frame from the flange pose + joints); prompts: object names in obj_id order; domain: ROS_DOMAIN_ID."""

    def __init__(self, conf, bridge, store, health, events):
        self.conf, self.bridge, self.store, self.health, self.events = conf, bridge, store, health, events
        cc = conf["cameras"]
        self.cameras = camera_names(conf)
        self.labels = {c: (cc.get("label") or {}).get(c) or c for c in self.cameras}
        self.size = (int(cc["width"]), int(cc["height"]))
        try:
            vc = conf.get("vision") or {}
            self.cams = load_cameras(cfg.resolve(cc["cam_world_calib"]), cfg.resolve(cc["world_base_calib"]),
                                     self.cameras, self.size, vc.get("depth_correction", True),
                                     tuple(vc.get("z_range_m", (0.15, 1.5))))
        except Exception as e:  # noqa: BLE001
            events.add("warn", "station", f"camera calibration not loaded, no overlays: {e}")
            self.cams = {}
        self.robot_hand = RobotHand(conf["arm"]["T_flange_mount"])
        self._prompts = list((conf.get("vision") or {}).get("prompts") or [])
        self._objects = list(((conf.get("vision") or {}).get("fp") or {}).get("objects") or [])
        self.domain = os.environ.get("ROS_DOMAIN_ID", "0")
        self._pool = QThreadPool.globalInstance()
        self._result = _Result()
        self._result.done.connect(self._on_done)
        self._listeners = []

    @property
    def prompts(self):
        """Object names in obj_id order: the tracker's (they change with a profile switch), else the config's."""
        return list((self.bridge.tracker_state or {}).get("prompts") or self._prompts)

    @property
    def object_names(self):
        """Mesh names (cube, tray, tin, ...) in the same order, when the tracker reports them."""
        return list((self.bridge.tracker_state or {}).get("objects") or self._objects)

    @staticmethod
    def now():
        """Wall-clock seconds, the clock every buffer is stamped with."""
        return time.time()

    def policy_status(self):
        return (self.bridge.policy_state or {}).get("status")

    # --- commands ---------------------------------------------------------------------------
    def on_command_done(self, fn):
        """fn(target, cmd, ok, message), called on the GUI thread after every command."""
        self._listeners.append(fn)

    def run_command(self, target, cmd):
        """target: policy (start|preview|stop|reset|home), tracker (init|stop), profile (a config path of
        station.profiles: policy and tracker switch objects), hand (estop|torque_on|torque_off),
        all (estop = policy stop + hand estop). Never blocks the GUI."""
        b = self.bridge
        if target == "policy":
            fn = lambda: b.send_policy(cmd)  # noqa: E731
        elif target == "tracker":
            fn = lambda: b.send_tracker(cmd)  # noqa: E731
        elif target == "profile":                   # cmd = a config path of station.profiles: policy + tracker reload

            def fn():
                ok1, m1 = b.send_policy("profile " + cmd)
                ok2, m2 = b.send_tracker("profile " + cmd)
                return ok1 and ok2, f"policy: {m1}; tracker: {m2}"
        elif target == "hand" and cmd == "estop":
            fn = lambda: b.call_setbool(b.estop_client, True)  # noqa: E731
        elif target == "hand" and cmd in ("torque_on", "torque_off"):
            fn = lambda: b.call_setbool(b.torque_client, cmd == "torque_on")  # noqa: E731
        elif target == "all" and cmd == "estop":
            ok1, m1 = b.send_policy("stop")   # right now, on this thread: not after the pool picks the job up

            def fn():
                ok2, m2 = b.call_setbool(b.estop_client, True)
                return ok1 and ok2, f"policy: {m1}; hand: {m2}"
        else:
            raise ValueError(f"unknown command {target}/{cmd}")
        self._pool.start(_Job(fn, target, cmd, self._result))

    def _on_done(self, target, cmd, ok, msg):
        self.events.add("info" if ok else "error", "station", f"{target} {cmd}: {msg}")
        for fn in self._listeners:
            fn(target, cmd, ok, msg)
