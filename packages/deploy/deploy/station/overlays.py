"""Camera overlays for the station GUI: things in the robot base frame drawn on a camera image (no ROS, no Qt).

An overlay is one function registered by name:

    @overlay("My thing", default=True)
    def my_thing(cam, data):
        P = ...                                     # (N, 3) base-frame points
        return [Points(project_base(cam, P), color=(255, 0, 0, 255))]

cam is a deploy.vision.camera_model.CameraModel (at the published image size); data is a dict the cameras dock
builds each refresh (keys below, any may be None). Return a list of primitives in pixel coordinates (u right,
v down, the image's own); NaN rows are skipped by the dock. The dock shows one checkbox per registered overlay,
in registration order, initially `default`.

data keys: objects = (t_recv, stamp, xyz (N, 3) base frame NaN = lost, obj_id (N,)) | None; prompts = [names] in
obj_id order; arm_pos (3,) / arm_quat (4,) | None (measured flange pose); hand_q (17,) | None; policy_arm (3,) |
None (the policy's flange target); policy_debug: the newest /policy/debug dict | None; policy_status: str | None; robot_hand: kinematics RobotHand; now: wall time s.
"""
from dataclasses import dataclass, field

import numpy as np

# --- primitives ----------------------------------------------------------------------------------------


@dataclass
class Points:
    uv: np.ndarray                  # (N, 2) pixels, NaN = skip
    color: object = (255, 255, 255, 255)   # one RGBA tuple or (N, 4) uint8
    size: float = 5.0
    symbol: str = "o"               # pyqtgraph symbol: o, s, t, d, +, x, star


@dataclass
class Marker:
    uv: np.ndarray                  # (2,) pixel
    text: str = ""
    color: tuple = (255, 255, 255, 255)
    symbol: str = "+"
    size: float = 18.0


@dataclass
class Polyline:
    uv: np.ndarray                  # (N, 2) pixels; a NaN row breaks the line
    color: tuple = (255, 255, 255, 255)
    width: float = 2.0


# --- registry --------------------------------------------------------------------------------------------


@dataclass
class Overlay:
    name: str
    fn: object
    default: bool = True
    tooltip: str = field(default="")


OVERLAYS = {}   # name -> Overlay, in registration order


def overlay(name, default=True):
    """Decorator: register fn(cam, data) -> [primitives] under `name` (its docstring becomes the checkbox tooltip)."""
    def deco(fn):
        OVERLAYS[name] = Overlay(name, fn, default, (fn.__doc__ or "").strip())
        return fn
    return deco


def project_base(cam, P_base, margin=0):
    """(N, 3) base-frame points -> (N, 2) pixels; NaN for NaN input, points behind the camera or off the image."""
    P = np.asarray(P_base, np.float64).reshape(-1, 3)
    uv = cam.project(cam.from_base(P))       # NaN for z <= 0 or NaN input
    uv[~cam.in_image(uv, margin)] = np.nan
    return uv


def render(cam, data, enabled):
    """{name: [primitives]} for the enabled overlays (a failing overlay yields an exception object instead)."""
    out = {}
    for name, ov in OVERLAYS.items():
        if not enabled.get(name):
            continue
        try:
            out[name] = ov.fn(cam, data) or []
        except Exception as e:  # noqa: BLE001  one broken overlay must not stop the others
            out[name] = e
    return out


# --- the overlays ----------------------------------------------------------------------------------------

OBJECT_COLORS = [(255, 140, 30), (40, 150, 255), (60, 200, 90), (230, 60, 200), (240, 220, 40), (150, 110, 255)]


def object_color(obj_id, alpha=255):
    r, g, b = OBJECT_COLORS[int(obj_id) % len(OBJECT_COLORS)]
    return (r, g, b, alpha)


def _object_points(data):
    obj = data.get("objects")
    if obj is None:
        return None, None
    xyz, ids = np.asarray(obj[2], np.float64), np.asarray(obj[3])
    ok = np.isfinite(xyz).all(1)
    return xyz[ok], ids[ok]


def prompt_name(data, i):
    prompts = data.get("prompts") or []
    return prompts[i] if 0 <= i < len(prompts) else f"object {i}"


@overlay("Object points")
def object_points(cam, data):
    """The tracker's object points (OBJECT_POINTS), coloured per object."""
    xyz, ids = _object_points(data)
    if xyz is None or not len(xyz):
        return []
    uv = project_base(cam, xyz)
    colors = np.array([object_color(i, 220) for i in ids], np.uint8).reshape(-1, 4)
    return [Points(uv, colors, size=4)]


@overlay("Centroids")
def centroids(cam, data):
    """Per object: the mean of its tracked points, labelled with the prompt and the number of tracked points."""
    xyz, ids = _object_points(data)
    if xyz is None:
        return []
    out = []
    for i in np.unique(ids):
        P = xyz[ids == i]
        uv = project_base(cam, P.mean(0))[0]
        if np.isfinite(uv).all():
            out.append(Marker(uv, f"{prompt_name(data, int(i))} ({len(P)} pts)", object_color(i), "+", 22))
    return out


HAND_COLOR = (255, 255, 255, 255)
TARGET_COLOR = (60, 220, 100, 255)
# keypoint order (kinematics.hand_points.KEYPOINT_NAMES): 5 tips (thumb..pinky), wrist, index knuckle, pinky knuckle
_HAND_LINES = [(5, 6), (6, 7), (7, 5), (5, 0), (6, 1), (6, 2), (7, 3), (7, 4)]


# full ORCA skeleton from the URDF: every joint's child-link origin, joined to its parent link's origin
_FINGER_COLOR = {"thumb": (255, 90, 90, 255), "index": (255, 200, 0, 255), "middle": (60, 220, 90, 255),
                 "ring": (40, 190, 255, 255), "pinky": (200, 100, 255, 255)}
_SKELETON = None


def _skeleton_model():
    """(OrcaHand, joints [(parent, child, name)], T_root_mount), built once."""
    global _SKELETON
    if _SKELETON is None:
        from kinematics.orca_kinematics import URDF_PATH, OrcaHand
        from kinematics.urdf import load_joints
        joints = load_joints(URDF_PATH)
        T_root_mount = next(j.origin for j in joints if j.child == "mount")
        _SKELETON = (OrcaHand(base="hand_root"), [(j.parent, j.child, j.name) for j in joints], T_root_mount)
    return _SKELETON


def _link_color(name):
    for f, c in _FINGER_COLOR.items():
        if name.startswith(f):
            return c
    return (255, 255, 255, 255)


@overlay("Robot skeleton")
def robot_skeleton(cam, data):
    """Every joint of the mounted ORCA from its URDF (mount, forearm, tower, wrist, all finger joints and
    fingertips, coloured per finger) from the measured arm pose + hand joints, plus the flange. Compare with the
    real hand to check the kinematics (joint signs/zeros, wrist, hand mount)."""
    pos, quat, q = data.get("arm_pos"), data.get("arm_quat"), data.get("hand_q")
    if pos is None or quat is None or q is None:
        return []
    from kinematics.hand_points import flange_to_palm
    from kinematics.transforms import pose_to_matrix
    model, joints, T_root_mount = _skeleton_model()
    q = np.nan_to_num(np.asarray(q, np.float64))
    # T_base_root: flange pose -> mount face (arm.T_flange_mount) -> URDF root; flange_to_palm(m, w) =
    # T_flange_mount @ inv(T_root_mount) @ T_root_palm(w), so T_flange_root = flange_to_palm(m, w) @ inv(T_root_palm(w))
    w = q[0]
    T_root_palm = model.transform("hand_root", "palm", q)
    T_base_root = pose_to_matrix(pos, quat) @ flange_to_palm(data["robot_hand"].T_flange_mount, w) @ np.linalg.inv(T_root_palm)
    origin = {"hand_root": T_base_root[:3, 3]}
    for parent, child, _ in joints:
        origin[child] = (T_base_root @ model.transform("hand_root", child, q))[:3, 3]
    names = list(origin)
    uv = dict(zip(names, project_base(cam, np.array([origin[n] for n in names]))))
    out = []
    flange_uv = project_base(cam, pos)[0]
    mount_uv = uv.get("mount")
    if mount_uv is not None:
        out.append(Polyline(np.array([flange_uv, mount_uv]), (255, 255, 255, 200), 2.0))
    for color in {_link_color(c) for _, c, _ in joints}:
        segs = []
        for parent, child, _ in joints:
            if _link_color(child) == color and parent in uv:
                segs += [uv[parent], uv[child], (np.nan, np.nan)]
        if segs:
            out.append(Polyline(np.array(segs), color, 2.0))
    pts = np.array([uv[c] for _, c, _ in joints])
    cols = np.array([_link_color(c) for _, c, _ in joints], np.uint8)
    out.append(Points(pts, cols, size=6))
    tips = [c for _, c, _ in joints if c.endswith("_fingertip")]
    out.append(Points(np.array([uv[t] for t in tips]), np.array([_link_color(t) for t in tips], np.uint8), 10, "o"))
    if np.isfinite(flange_uv).all():
        out.append(Marker(flange_uv, "flange", (255, 255, 255, 255), "s", 10))
    return out


@overlay("Robot keypoints", default=False)
def robot_keypoints(cam, data):
    """The mounted ORCA's 8 keypoints (tips, wrist, knuckles) from the measured arm pose + hand joints, the flange,
    and the policy's flange target (Preview / Running only)."""
    out = []
    pos, quat, q = data.get("arm_pos"), data.get("arm_quat"), data.get("hand_q")
    if pos is not None:
        if quat is not None and q is not None:
            kp = data["robot_hand"].keypoints(pos, quat, q, human=False)
            uv = project_base(cam, kp)
            segs = []
            for a, b in _HAND_LINES:
                segs += [uv[a], uv[b], (np.nan, np.nan)]
            out.append(Polyline(np.array(segs), (255, 255, 255, 170), 1.5))
            out.append(Points(uv, HAND_COLOR, size=7))
        uv = project_base(cam, pos)[0]
        if np.isfinite(uv).all():
            out.append(Marker(uv, "flange", (255, 255, 255, 255), "s", 10))
    tgt = data.get("policy_arm")
    if tgt is not None and data.get("policy_status") in ("preview", "running"):
        uv = project_base(cam, tgt)[0]
        if np.isfinite(uv).all():
            out.append(Marker(uv, "target", TARGET_COLOR, "x", 16))
    return out


_TIP_COLORS = np.array([(255, 80, 80, 255), (255, 200, 0, 255), (80, 220, 80, 255), (0, 200, 255, 255),
                        (200, 120, 255, 255)], np.uint8)       # thumb, index, middle, ring, pinky
_PALM_COLORS = np.array([(255, 255, 255, 255), (255, 150, 60, 255), (60, 160, 255, 255)], np.uint8)  # wrist, knuckles


def _plan_colors(k):
    """Colours for a plan of k keypoints: the fingertips (first 5 of 5 / 8), or the 3 palm points (palm policies)."""
    return _PALM_COLORS if k == 3 else _TIP_COLORS if k >= 5 else None


@overlay("Policy plan")
def policy_plan(cam, data):
    """Preview / Running: each fingertip's predicted path over the current plan (the policy's `chunk`, fading
    towards its end), this tick's targets (x) and the measured fingertips (o). Palm + grasp policies: the wrist and
    knuckles instead."""
    d = data.get("policy_debug")
    if not d or data.get("policy_status") not in ("preview", "running"):
        return []
    out = []
    chunk = d.get("chunk")
    if chunk is not None:
        C = np.asarray(chunk, np.float64)
        colors = _plan_colors(C.shape[1]) if C.ndim == 3 else None
        if colors is not None:
            for f in range(len(colors)):
                uv = project_base(cam, C[:, f])
                col = tuple(int(c) for c in colors[f][:3])
                out.append(Polyline(uv, col + (200,), 2.0))
                alpha = np.linspace(255, 60, len(uv)).astype(np.uint8)
                cols = np.repeat(colors[f][None], len(uv), 0)
                cols[:, 3] = alpha
                out.append(Points(uv, cols, 4))
    for key, size, shape in (("target", 12, "x"), ("keypoints_now", 8, "o")):
        P = d.get(key)
        colors = None if P is None else _plan_colors(len(P))
        if colors is not None:
            out.append(Points(project_base(cam, np.asarray(P, np.float64)[:len(colors)]), colors, size, shape))
    return out
