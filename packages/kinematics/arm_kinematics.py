"""Franka Panda (right arm) kinematics from its URDF (numpy only).

Joint vectors are 7 values in rad, in contract.ARM_JOINT_NAMES order. Poses are in the controller's "world"
frame (contract.ARM_FRAME). The flange (right_link8) is what the controller publishes as the end-effector pose
(with Franka Desk's end-effector transform cleared). panda_right.urdf is a kinematics-only copy of the
controller's /paco/robot_description.

The dashboard draws the arm from `Panda().chain` (FK in the browser, packages/dashboard/web/skeleton.js).
"""
from pathlib import Path

import numpy as np

from . import contract
from .urdf import axis_angle_matrix, chain, load_joints

URDF_PATH = Path(__file__).parent / "panda_right.urdf"
BASE, FLANGE = "world", "right_link8"


class Panda:
    def __init__(self, urdf_path=URDF_PATH):
        self.chain = chain(load_joints(urdf_path), BASE, FLANGE)
        revolute = [j for j in self.chain if j.type == "revolute"]
        if [j.name for j in revolute] != list(contract.ARM_JOINT_NAMES):
            raise ValueError(f"URDF joints {[j.name for j in revolute]} != contract.ARM_JOINT_NAMES")

    def fk(self, q):
        """T_world_flange (4x4) for joint angles q (rad, contract.ARM_JOINT_NAMES order)."""
        T, k = np.eye(4), 0
        for j in self.chain:
            T = T @ j.origin
            if j.type == "revolute":
                R = np.eye(4)
                R[:3, :3] = axis_angle_matrix(j.axis, q[k])
                T = T @ R
                k += 1
        return T
