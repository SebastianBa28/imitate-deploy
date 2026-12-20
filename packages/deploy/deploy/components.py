"""The station's processes and how to start them (used by launch/robot.launch.py), and the cameras in use (also
used by the dashboard server). No ROS imports.
"""
import sys
from dataclasses import dataclass

from kinematics import contract


@dataclass(frozen=True)
class Component:
    name: str               # short key: hand, cameras, tracker, policy
    module: str             # python -m <module>
    title: str
    params: tuple = ()      # ROS parameters, "name:=value"

    @property
    def label(self):
        """Process name in launch output, e.g. hand_node."""
        return self.module.rsplit(".", 1)[-1]

    def argv(self, python=None):
        cmd = [python or sys.executable, "-m", self.module]
        if self.params:
            cmd += ["--ros-args"] + [x for p in self.params for x in ("-p", p)]
        return cmd


TRACKERS = {"foundationpose": "deploy.nodes.fp_tracker_node", "cotracker": "deploy.nodes.tracker_node"}


def camera_names(conf):
    """The cameras oak_node opens and the dashboard shows: station.yaml cameras.use, else all of contract.CAMERAS."""
    names = list((conf.get("cameras") or {}).get("use") or contract.CAMERAS)
    bad = [n for n in names if n not in contract.CAMERAS]
    if bad or not names:
        raise ValueError(f"station.yaml cameras.use {names}: must be a non-empty subset of {list(contract.CAMERAS)}")
    return names


def components(conf, calibrate=False, policy=True, tracker=False):
    """The station's processes, in start order. The arm is not one of them: its controller runs on the NUC.
    tracker: the object tracker, picked by station.yaml vision.backend: foundationpose (fp_tracker_node, pixi `pose`
    env) or cotracker (tracker_node, pixi `station` env); both need a GPU."""
    cams = camera_names(conf)
    out = [
        Component("hand", "deploy.nodes.hand_node", "Hand (ORCA)", (f"calibrate:={str(calibrate).lower()}",)),
        Component("cameras", "deploy.nodes.oak_node", f"Cameras ({', '.join(cams)})",
                  (f"cameras:=[{','.join(cams)}]",)),
    ]
    if tracker:
        backend = (conf.get("vision") or {}).get("backend", "foundationpose")
        module = TRACKERS.get(backend)
        if module is None:
            raise ValueError(f"station.yaml vision.backend {backend!r}: one of {list(TRACKERS)}")
        out.append(Component("tracker", module, f"Object tracker ({backend})"))
    if policy:
        out.append(Component("policy", "deploy.nodes.policy_node", "Policy node"))
    return out
