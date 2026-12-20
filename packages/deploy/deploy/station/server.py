"""Dashboard server: one process with the ROS bridge (background thread) and a FastAPI app.

    python -m deploy.station.server            # http://127.0.0.1:8000 (station.host/port in station.yaml)

API
  GET  /api/config     joint names, series list, expected rates
  POST /api/command    {"target": "policy", "cmd": start|preview|stop|reset|home}
                       {"target": "hand", "cmd": estop|torque_on|torque_off}
                       {"target": "all", "cmd": "estop"}   policy stop + hand e-stop
                       {"target": "tracker", "cmd": init|stop}   object tracker (segment + track / stop)
  WS   /ws             text JSON: {"type": "snapshot"|"tick", ...}; binary: 1 byte channel (CHANNELS:
                       <cam> colour, <cam> depth for each camera in cameras.use) + JPEG

The nodes are started by the launch file (`pixi run --as-is -e station real-vision`), not from here.
"""
import asyncio
import contextlib
import os
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor

from deploy import config as cfg
from deploy.components import camera_names
from deploy.station.bridge import EventLog, StationBridge
from deploy.station.buffers import SeriesStore
from deploy.station.camera import DEPTH_RANGE_MM, CameraEncoder
from deploy.station.monitor import HealthBoard
from kinematics import contract, hand
from kinematics.arm_kinematics import Panda
from kinematics.hand_points import flange_to_palm
from kinematics.orca_kinematics import FINGERS, URDF_PATH, OrcaHand
from kinematics.urdf import chain_json, load_joints

CONF = cfg.load()
SC = CONF["station"]
WEB_DIR = cfg.DEPLOY_ROOT.parent / "dashboard" / "web"   # static page, no build step
ROBOT_ASSETS = cfg.DEPLOY_ROOT / "assets" / "robot"      # robot meshes for the Arm card (web/mesh3d.js), served at /robot
CAMS = camera_names(CONF)   # cameras.use (the cameras oak_node opens), else all of contract.CAMERAS
# binary WS channel byte: <cam>.color / <cam>.depth for each camera in CAMS, in order (0, 1, 2, ...)
CHANNELS = {f"{cam}.{kind}": i for i, (cam, kind) in
            enumerate((cam, kind) for cam in CAMS for kind in ("color", "depth"))}
# health lights: station.expected_hz without the topics of cameras that are not in use
UNUSED_CAMS = [c for c in contract.CAMERAS if c not in CAMS]
EXPECTED_HZ = {t: hz for t, hz in SC["expected_hz"].items() if not any(t.startswith(f"/{c}/") for c in UNUSED_CAMS)}
SNAPSHOT_POINTS, TICK_POINTS = 1500, 60
DOMAIN = os.environ.get("ROS_DOMAIN_ID", "0")


def kinematics():
    """Joint chains for the dashboard's robot views (FK runs in the browser, web/skeleton.js + web/mesh3d.js).

    arm.chain: the Panda chain (joints carry `child` link names and `q` = index into arm.q, -1 for fixed).
    arm.T_flange_tower: the ORCA tower (forearm + tower, fixed to the flange through the adapter plate) in the
    flange frame; arm.wrist: the ORCA wrist joint (tower -> palm), turning with hand.q[q]. So the drawn palm is
    T_world_flange @ T_flange_tower @ wrist(hand.q) = hand_points.flange_to_palm(mount, wrist).
    hand.fingers: the finger chains from the palm (hand.q indices)."""
    orca = OrcaHand()
    fingers = {}
    for f in FINGERS:
        joints = chain_json(orca.chain[f])
        for j in joints:
            j["q"] = orca.joint_index.get(j["name"], -1) if j["type"] == "revolute" else -1
        fingers[f] = joints
    arm = chain_json(Panda().chain)   # revolute joints are contract.ARM_JOINT_NAMES, in order (checked by Panda)
    k = 0
    for j in arm:
        j["q"] = k if j["type"] == "revolute" else -1
        k += j["type"] == "revolute"
    wj = next(j for j in load_joints(URDF_PATH) if j.child == "palm")   # the ORCA wrist joint
    # flange_to_palm(mount, 0) = T_flange_tower @ wrist origin (the joint at 0 is its origin alone)
    T_flange_tower = (flange_to_palm(CONF["arm"]["T_flange_mount"], 0.0) @ np.linalg.inv(wj.origin)).round(9).tolist()
    wrist = chain_json([wj])
    wrist[0]["q"] = orca.joint_index[wj.name]
    return {"arm": {"chain": arm, "joint_names": list(contract.ARM_JOINT_NAMES), "frame": contract.ARM_FRAME,
                    "topic": contract.ARM_JOINT_STATE, "T_flange_tower": T_flange_tower, "wrist": wrist},
            "hand": {"fingers": fingers, "frame": "palm"}}


KINEMATICS = kinematics()


class State:
    store = SeriesStore(SC["history_s"])
    health = HealthBoard(EXPECTED_HZ)
    events = EventLog()
    bridge = None
    camera = None
    executor = None


S = State()


def start_ros():
    rclpy.init()
    S.bridge = StationBridge(S.store, S.health, S.events, CAMS)
    S.camera = CameraEncoder(S.bridge, quality=SC["jpeg_quality"])
    # single-threaded on purpose: rclpy's MultiThreadedExecutor drops best-effort camera frames
    # (measured 1-8 Hz vs 30 Hz). Service calls block in worker threads, not in this executor.
    S.executor = SingleThreadedExecutor()
    S.executor.add_node(S.bridge)
    threading.Thread(target=spin, daemon=True).start()
    S.events.add("info", "station", "station started")


def spin():
    try:
        S.executor.spin()
    except ExternalShutdownException:
        pass   # Ctrl-C: rclpy's own signal handler shut ROS down; the lifespan exit does the rest


def stop_ros():
    if S.executor:
        S.executor.shutdown(timeout_sec=2.0)
    if S.bridge:
        S.bridge.destroy_node()
    rclpy.try_shutdown()


@contextlib.asynccontextmanager
async def lifespan(app):
    start_ros()
    yield
    stop_ros()


app = FastAPI(title="imitate_aria station", lifespan=lifespan)


@app.get("/api/config")
def get_config():
    return {
        "joint_names": list(hand.JOINT_NAMES),
        "joint_lower": hand.LOWER_RAD.tolist(),
        "joint_upper": hand.UPPER_RAD.tolist(),
        "hand_neutral": hand.NEUTRAL_RAD.tolist(),
        "robot_assets": ROBOT_ASSETS.exists(),
        "series": S.store.describe(),
        "expected_hz": EXPECTED_HZ,
        "history_s": SC["history_s"],
        "stream_hz": SC["stream_hz"],
        "policy": {"plugin": CONF["policy"]["plugin"], "hz": CONF["policy"]["hz"], "checkpoint": CONF["policy"].get("checkpoint"),
                   "uses_arm": CONF["policy"].get("uses_arm", True)},
        "arm": {"workspace": CONF["arm"]["workspace"], "home": CONF["arm"].get("home")},
        "camera": {"names": list(CAMS), "channels": list(CHANNELS),
                   "labels": {cam: (CONF["cameras"].get("label") or {}).get(cam) or cam for cam in CAMS},
                   "width": CONF["cameras"]["width"], "height": CONF["cameras"]["height"], "fps": CONF["cameras"]["fps"],
                   "stream_hz": SC["camera_hz"], "depth_range_mm": list(DEPTH_RANGE_MM)},
        "kinematics": KINEMATICS,
        "domain": DOMAIN,
    }


class Command(BaseModel):
    target: str
    cmd: str


@app.post("/api/command")
async def command(c: Command):
    loop = asyncio.get_running_loop()
    b = S.bridge
    try:
        if c.target == "policy":
            ok, msg = b.send_policy(c.cmd)
        elif c.target == "hand" and c.cmd == "estop":
            ok, msg = await loop.run_in_executor(None, b.call_setbool, b.estop_client, True)
        elif c.target == "hand" and c.cmd in ("torque_on", "torque_off"):
            ok, msg = await loop.run_in_executor(None, b.call_setbool, b.torque_client, c.cmd == "torque_on")
        elif c.target == "tracker":
            ok, msg = S.bridge.send_tracker(c.cmd)
        elif c.target == "all" and c.cmd == "estop":
            ok1, m1 = b.send_policy("stop")
            ok2, m2 = await loop.run_in_executor(None, b.call_setbool, b.estop_client, True)
            ok, msg = ok1 and ok2, f"policy: {m1}; hand: {m2}"
        else:
            return JSONResponse({"ok": False, "message": f"unknown command {c.target}/{c.cmd}"}, status_code=400)
    except ValueError as e:
        return JSONResponse({"ok": False, "message": str(e)}, status_code=400)
    S.events.add("info" if ok else "error", "dashboard", f"{c.target} {c.cmd}: {msg}")
    return {"ok": ok, "message": msg}


@app.websocket("/ws")
async def ws(socket: WebSocket):
    await socket.accept()
    loop = asyncio.get_running_loop()
    cursors, last_event = {}, -1
    sent_seq = {ch: None for ch in CHANNELS}
    period, cam_period = 1.0 / SC["stream_hz"], 1.0 / SC["camera_hz"]
    try:
        await socket.send_json({"type": "snapshot", "series_meta": S.store.describe(),
                                "series": S.store.since(cursors, SNAPSHOT_POINTS)})
        next_cam = 0.0
        while True:
            t0 = time.monotonic()
            events = S.events.since(last_event)
            if events:
                last_event = events[-1]["id"]
            await socket.send_json({
                "type": "tick", "now": time.time(),
                "series": S.store.since(cursors, TICK_POINTS),
                "series_meta": S.store.describe(),
                "health": S.health.snapshot(),
                "policy": S.bridge.policy_state,
                "tracker": S.bridge.tracker_state,
                "events": events,
            })
            if t0 >= next_cam:
                next_cam = t0 + cam_period
                for ch, code in CHANNELS.items():
                    seq, jpg = await loop.run_in_executor(None, S.camera.jpeg, ch)
                    if seq is not None and seq != sent_seq[ch]:
                        sent_seq[ch] = seq
                        await socket.send_bytes(bytes([code]) + jpg)
            await asyncio.sleep(max(0.0, period - (time.monotonic() - t0)))
    except (WebSocketDisconnect, RuntimeError):
        pass  # client went away


@app.middleware("http")
async def no_cache(request, call_next):
    """The page has no build step or version in its URLs: make browsers revalidate so an edited app.js/index.html
    is picked up on reload (a 304 when unchanged)."""
    response = await call_next(request)
    response.headers.setdefault("Cache-Control", "no-cache")
    return response


if ROBOT_ASSETS.exists():
    app.mount("/robot", StaticFiles(directory=ROBOT_ASSETS), name="robot")
if (WEB_DIR / "index.html").exists():
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
else:
    @app.get("/")
    def no_page():
        return HTMLResponse(f"<h1>Dashboard page not found</h1><p>Expected {WEB_DIR / 'index.html'}. "
                            "The API is up: <a href='/api/config'>/api/config</a>.</p>")


def main():
    uvicorn.run(app, host=SC["host"], port=SC["port"], log_level="warning")


if __name__ == "__main__":
    main()
