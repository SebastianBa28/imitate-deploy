"""Starts the whole robot station with one command: ORCA hand, the OAK cameras (station.yaml cameras.use),
the object tracker, the policy node and the station GUI (deploy/station/app.py).
The Franka controller runs on its own machine (the NUC).

    ros2 launch launch/robot.launch.py
Options: station:=false (no GUI), policy:=false, calibrate:=true (the hand's fingers sweep
their full range), tracker:=true|false (object tracker; default: station.yaml vision.enabled; vision.backend
foundationpose needs the pixi `pose` env (task real-fp), cotracker the `station` env), bag:=true|false (ros2 bag record
of the run into station.yaml bag.dir; default: station.yaml bag.enabled). Run from packages/deploy/ (the pixi tasks do).
"""
import os
import sys
import time

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction

DEPLOY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# ros2 puts its bin/ dir first on sys.path; some envs have an unrelated bin/deploy.py (PySide6's tool)
sys.path.insert(0, DEPLOY_ROOT)
from deploy import config as cfg  # noqa: E402
from deploy.components import components  # noqa: E402


def process(cmd, name):
    return ExecuteProcess(cmd=cmd, cwd=DEPLOY_ROOT, output="screen", name=name,
                          sigterm_timeout="5", sigkill_timeout="5")


def bag_record(conf):
    """`ros2 bag record` of every topic (minus bag.exclude_regex) into <bag.dir>/run_<date>_<time>; stopped with the
    launch (SIGINT first, so the bag is closed properly)."""
    b = conf.get("bag") or {}
    root = os.path.expanduser(str(b.get("dir", "~/bags")))
    os.makedirs(root, exist_ok=True)
    out = os.path.join(root, time.strftime("run_%Y-%m-%d_%H%M%S"))
    cmd = ["ros2", "bag", "record", "-a", "-s", str(b.get("storage", "mcap")), "-o", out]
    if b.get("exclude_regex"):
        cmd += ["--exclude-regex", str(b["exclude_regex"])]
    print(f"[robot.launch] recording a bag to {out}")
    return ExecuteProcess(cmd=cmd, cwd=DEPLOY_ROOT, output="screen", name="bag",
                          sigterm_timeout="15", sigkill_timeout="15")


def setup(context):
    get = lambda name: context.launch_configurations[name].lower()  # noqa: E731
    conf = cfg.load()
    tracker = get("tracker")
    if tracker == "auto":
        tracker = "true" if (conf.get("vision") or {}).get("enabled") else "false"
    comps = components(conf, calibrate=get("calibrate") == "true", policy=get("policy") == "true", tracker=tracker == "true")
    nodes = [process(c.argv(), c.label) for c in comps]
    if get("station") == "true":
        # the GUI (not required: closing its window leaves the nodes running)
        nodes.append(process([sys.executable, "-m", "deploy.station.app"], "station"))
    bag = get("bag")
    if bag == "auto":
        bag = "true" if (conf.get("bag") or {}).get("enabled") else "false"
    if bag == "true":
        nodes.append(bag_record(conf))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("policy", default_value="true"),
        DeclareLaunchArgument("station", default_value="true"),
        DeclareLaunchArgument("calibrate", default_value="false", description="calibrate the hand on startup (moves)"),
        DeclareLaunchArgument("tracker", default_value="auto", description="object tracker: true, false or auto (vision.enabled)"),
        DeclareLaunchArgument("bag", default_value="auto", description="ros2 bag record: true, false or auto (bag.enabled)"),
        OpaqueFunction(function=setup),
    ])
