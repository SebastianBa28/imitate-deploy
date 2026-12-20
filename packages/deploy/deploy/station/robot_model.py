"""The robot's geometry for the GUI's 3D views (numpy only: no ROS, no Qt).

Python port of the web dashboard's FK (web/skeleton.js chainFrames/chainLinkFrames, app.js handPose) and of
server.kinematics():
- arm: Panda link frames from the 7 joints (contract.ARM_JOINT_NAMES order), base = the controller's "world";
- hand on the flange: the ORCA tower (forearm + tower) is fixed to the flange through the adapter plate
  (station.yaml arm.T_flange_mount), the palm turns with the ORCA wrist joint:
      T_tower = T_flange @ T_flange_tower,  T_palm = T_tower @ wrist(hand_q[wrist])
  which equals T_flange @ hand_points.flange_to_palm(mount, wrist);
- fingers: link frames and skeleton polylines in the palm frame from the 17 hand joints (hand.JOINT_NAMES order).
Meshes (assets/robot/meshes.json + .bin, tools/convert_robot_meshes.py) are each in the frame of their URDF link,
so a link's mesh is drawn with that link's frame.
"""
import json
from pathlib import Path

import numpy as np

from kinematics import hand
from kinematics.arm_kinematics import FLANGE, Panda
from kinematics.hand_points import flange_to_palm
from kinematics.orca_kinematics import FINGERS, URDF_PATH, OrcaHand
from kinematics.urdf import axis_angle_matrix, link_frames, load_joints

MESHES_PATH = Path(__file__).resolve().parents[2] / "assets" / "robot" / "meshes.json"


def _finite(v):
    return v is not None and np.all(np.isfinite(np.asarray(v, dtype=np.float64)))


class RobotModel:
    """conf: station.yaml (uses arm.T_flange_mount). Every method returns None when a needed joint is NaN/missing."""

    def __init__(self, conf):
        self.panda = Panda()
        self.arm_chain = self.panda.chain
        self.orca = OrcaHand()
        self.wrist_joint = next(j for j in load_joints(URDF_PATH) if j.child == "palm")
        self.wrist_index = hand.JOINT_NAMES.index(self.wrist_joint.name)
        # flange_to_palm(mount, 0) = T_flange_tower @ wrist origin (the joint at 0 is its origin alone)
        self.T_flange_tower = flange_to_palm(conf["arm"]["T_flange_mount"], 0.0) @ np.linalg.inv(self.wrist_joint.origin)
        self.finger_chains = {f: self.orca.chain[f] for f in FINGERS}
        self.finger_links = [j.child for f in FINGERS for j in self.finger_chains[f]]
        # per finger: (origins (n, 4, 4), axes (n, 3), hand-vector index (n,), revolute (n,) bool) for batched FK
        self._batch = {}
        for f, ch in self.finger_chains.items():
            self._batch[f] = (np.stack([j.origin for j in ch]), np.stack([j.axis for j in ch]),
                              np.array([self.orca.joint_index.get(j.name, -1) for j in ch]),
                              np.array([j.type == "revolute" for j in ch]))

    # --- arm ----------------------------------------------------------------------------------
    def arm_links(self, arm_q):
        """{link: T_base_link} for right_link1..right_link8 (+ fixed links) from 7 joint angles; None if missing.
        right_link0 sits at the base (identity) and is added too."""
        if arm_q is None:
            return None
        links = link_frames(self.arm_chain, list(arm_q))
        if links is not None:
            links.setdefault("right_link0", np.eye(4))
        return links

    def flange(self, arm_q):
        links = self.arm_links(arm_q)
        return None if links is None else links[FLANGE]

    # --- hand -----------------------------------------------------------------------------------
    def hand_q_dict(self, hand_q):
        return dict(zip(hand.JOINT_NAMES, np.asarray(hand_q, dtype=np.float64)))

    def palm_on_flange(self, T_flange, wrist):
        """(T_base_tower, T_base_palm) for the flange pose and the ORCA wrist angle (rad)."""
        T_tower = T_flange @ self.T_flange_tower
        R = np.eye(4)
        R[:3, :3] = axis_angle_matrix(self.wrist_joint.axis, float(wrist))
        return T_tower, T_tower @ self.wrist_joint.origin @ R

    def finger_link_frames(self, hand_q):
        """{finger link: T_palm_link} for all five fingers; None if a finger joint is missing."""
        qd = self.hand_q_dict(hand_q)
        out = {}
        for f in FINGERS:
            links = link_frames(self.finger_chains[f], qd)
            if links is None:
                return None
            out.update(links)
        return out

    def hand_links(self, T_flange, hand_q):
        """{link: T_base_link} for tower, palm and the finger links of the ORCA mounted on the flange."""
        if not _finite(hand_q):
            return None
        T_tower, T_palm = self.palm_on_flange(T_flange, hand_q[self.wrist_index])
        fingers = self.finger_link_frames(hand_q)
        if fingers is None:
            return None
        out = {"tower": T_tower, "palm": T_palm}
        out.update({k: T_palm @ T for k, T in fingers.items()})
        return out

    def hand_pose(self, hand_q):
        """Finger skeletons in the palm frame (app.js handPose): ({finger: (n, 3) joint positions ending at the
        fingertip}, tips (5, 3) in FINGERS order), or None if hand_q is incomplete."""
        if hand_q is None or not _finite(hand_q):
            return None
        q = np.asarray(hand_q, dtype=np.float64)
        fingers = {}
        for f in FINGERS:
            T, pts = np.eye(4), []
            for j in self.finger_chains[f]:
                T = T @ j.origin
                pts.append(T[:3, 3].copy())
                if j.type == "revolute":
                    R = np.eye(4)
                    R[:3, :3] = axis_angle_matrix(j.axis, q[self.orca.joint_index[j.name]])
                    T = T @ R
            fingers[f] = np.array(pts)
        return fingers, np.stack([fingers[f][-1] for f in FINGERS])

    @staticmethod
    def palm_outline(fingers):
        """Closed polyline palm origin -> each finger's first joint -> palm origin (palm frame)."""
        return np.array([np.zeros(3)] + [fingers[f][0] for f in FINGERS] + [np.zeros(3)])

    def fingertips(self, Q):
        """Batched fingertip FK: Q (N, 17) -> (N, 5, 3) in the palm frame (NaN where a joint is NaN)."""
        Q = np.atleast_2d(np.asarray(Q, dtype=np.float64))
        out = np.empty((len(Q), len(FINGERS), 3))
        for i, f in enumerate(FINGERS):
            origins, axes, idx, rev = self._batch[f]
            T = np.broadcast_to(np.eye(4), (len(Q), 4, 4))
            for k in range(len(origins)):
                T = T @ origins[k]
                if rev[k]:
                    T = T @ _rot_batch(axes[k], Q[:, idx[k]])
            out[:, i] = T[:, :3, 3]
        return out


def _rot_batch(axis, angles):
    """(N, 4, 4) rotations about a fixed unit axis (urdf.axis_angle_matrix, batched)."""
    x, y, z = axis
    c, s = np.cos(angles), np.sin(angles)
    C = 1.0 - c
    R = np.zeros((len(angles), 4, 4))
    R[:, 0, 0], R[:, 0, 1], R[:, 0, 2] = c + x * x * C, x * y * C - z * s, x * z * C + y * s
    R[:, 1, 0], R[:, 1, 1], R[:, 1, 2] = y * x * C + z * s, c + y * y * C, y * z * C - x * s
    R[:, 2, 0], R[:, 2, 1], R[:, 2, 2] = z * x * C - y * s, z * y * C + x * s, c + z * z * C
    R[:, 3, 3] = 1.0
    return R


def load_meshes(path=MESHES_PATH):
    """{name: (positions (V, 3) f32, normals (V, 3) f32, colors (V, 4) f32 0..1, faces (F, 3) int32)} from
    meshes.json + meshes.bin (next to it). Names are URDF link names (right_link0..7, tower, palm, finger links)."""
    path = Path(path)
    manifest = json.loads(path.read_text())
    blob = path.with_suffix(".bin").read_bytes()

    def arr(dtype, ref):
        off, n = ref
        return np.frombuffer(blob, dtype=dtype, count=n, offset=off)

    out = {}
    for name, m in manifest["meshes"].items():
        pos = arr(np.float32, m["positions"]).reshape(-1, 3)
        nrm = arr(np.int8, m["normals"]).reshape(-1, 4)[:, :3].astype(np.float32) / 127.0
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-6)
        col = arr(np.uint8, m["colours"]).reshape(-1, 4).astype(np.float32) / 255.0
        faces = arr(np.uint32, m["indices"]).reshape(-1, 3).astype(np.int32)
        out[name] = (pos.copy(), nrm, col, faces)
    return out


def load_stl(path, scale=1.0):
    """Binary STL -> (positions (3F, 3) f32, normals (3F, 3) f32, faces (F, 3) int32): every triangle gets its own
    three vertices and its face normal, so CAD edges stay sharp when shaded (no smoothing across them)."""
    data = Path(path).read_bytes()
    n = int(np.frombuffer(data, np.uint32, 1, 80)[0])
    rec = np.frombuffer(data, dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")], count=n, offset=84)
    tri = rec["v"].astype(np.float32) * np.float32(scale)
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    return tri.reshape(-1, 3), np.repeat(nrm, 3, axis=0).astype(np.float32), np.arange(3 * n, dtype=np.int32).reshape(-1, 3)


def load_parts(conf):
    """Mount hardware drawn in the Robot 3D view (station.yaml arm.parts): [(name, parent, positions, normals, faces,
    T_parent_part (4, 4)), ...]. parent: "flange" (right_link8) or "mount" (the ORCA mount face, arm.T_flange_mount).
    Each mesh is a binary STL in `mesh_scale` units (mm: 0.001)."""
    from deploy import config as cfg
    from kinematics.urdf import rpy_matrix
    out = []
    for part in (conf.get("arm") or {}).get("parts") or []:
        p, nrm, f = load_stl(cfg.resolve(part["mesh"]), float(part.get("mesh_scale", 0.001)))
        v = np.asarray(part.get("T", [0, 0, 0, 0, 0, 0]), dtype=np.float64)
        T = np.eye(4)
        T[:3, :3] = rpy_matrix(*np.deg2rad(v[3:]))
        T[:3, 3] = v[:3]
        parent = part.get("parent", "flange")
        if parent not in ("flange", "mount"):
            raise ValueError(f"arm.parts {part.get('name')}: parent must be flange or mount, not {parent!r}")
        out.append((part.get("name", Path(part["mesh"]).stem), parent, p, nrm, f, T))
    return out


def for_context(ctx):
    """One RobotModel per StationContext, shared by the robot panels and derived.py."""
    m = getattr(ctx, "_robot_model", None)
    if m is None:
        m = ctx._robot_model = RobotModel(ctx.conf)
    return m
