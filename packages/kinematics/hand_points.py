"""The robot hand's keypoints and keypoint targets -> robot commands (numpy only).

Keypoints are the hand points of the training data, in its order (dataset HAND_JOINTS = Aria landmarks
0-4, 5, 8, 17): 5 fingertips (thumb..pinky), wrist, index knuckle, pinky knuckle. On the ORCA: fingertip = the
URDF `<finger>_fingertip` point, wrist = the palm origin (the wrist joint), knuckle = the finger's MCP joint.
A 5-keypoint policy uses the first five, a palm policy the last three (keypoint_indices / KEYPOINT_SETS).

Keypoint targets -> commands (RobotHand.solve, ported from the simulation branch's PalmTriangleHand): the arm, the
ORCA forearm and the palm move as one rigid body whose control frame is the palm triangle (centroid of the wrist and
index/pinky knuckle keypoints, wrist_frame axes); each finger is solved on its own from its fingertip (HandIK). The ORCA
wrist is held at -65 deg (palm level with the forearm angled down) and takes the palm's pitch first, the arm the rest.
On the 54 robot-frame demos that makes 74 % of the implied flange poses reachable by the Panda (41 % at wrist 0).

Frames: the controller commands the flange (arm_kinematics.FLANGE, frame contract.ARM_FRAME = robot base); the
ORCA hangs off it through the adapter plate (station.yaml arm.T_flange_mount) and its forearm:
    T_base_palm = T_base_flange @ flange_to_palm(T_flange_mount, wrist)
Ported from the tele-op branch (arm_retarget.py, retarget.py), where the 45 deg plate yaw was confirmed by eye
at the robot. That the URDF's joint signs/zeros match orca_core's is still unverified (CLAUDE.md).
"""
import numpy as np

from . import hand
from .hand_ik import HandIK
from .orca_kinematics import FINGERS, URDF_PATH, OrcaHand
from .transforms import matrix_to_quat, pose_to_matrix, wrist_frame
from .urdf import load_joints, rpy_matrix

KEYPOINT_NAMES = ("thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip", "wrist", "index_knuckle",
                  "pinky_knuckle")
WRIST, INDEX_KNUCKLE, PINKY_KNUCKLE = 5, 6, 7
TIPS, PALM = (0, 1, 2, 3, 4), (WRIST, INDEX_KNUCKLE, PINKY_KNUCKLE)
# the hand subsets a policy can be trained on (imitate-il aina_fit.py IL_HANDS / metrics.HAND_SETS)
KEYPOINT_SETS = {"all8": tuple(range(8)), "tips": TIPS, "palm": PALM}


def keypoint_indices(spec):
    """station.yaml policy.model.keypoints -> indices into the 8 keypoints: 8 / 5 (the first k, as before),
    "all8" / "tips" / "palm" (KEYPOINT_SETS) or an explicit list."""
    if isinstance(spec, str):
        if spec not in KEYPOINT_SETS:
            raise ValueError(f"policy.model.keypoints {spec!r}: {', '.join(KEYPOINT_SETS)}, 5, 8 or a list of indices")
        return KEYPOINT_SETS[spec]
    if isinstance(spec, (int, np.integer)):
        if spec not in (5, 8):
            raise ValueError(f"policy.model.keypoints {spec}: 5 (fingertips) or 8, or a name ({', '.join(KEYPOINT_SETS)})")
        return tuple(range(int(spec)))
    idx = tuple(int(i) for i in spec)
    if not idx or len(set(idx)) != len(idx) or min(idx) < 0 or max(idx) > 7:
        raise ValueError(f"policy.model.keypoints {list(spec)}: distinct indices 0..7")
    return idx
# the knuckle (MCP) along OrcaHand.finger_points (thumb: cmc, abd, mcp, dip, tip; others: abd, mcp, pip, tip)
_KNUCKLE = {"thumb": 2, "index": 1, "middle": 1, "ring": 1, "pinky": 1}
_WRIST_I = hand.JOINT_NAMES.index("wrist")


def orca_mount_to_palm(model=None, wrist=0.0):
    """T_mount_palm (4x4): the palm frame seen from the ORCA's mount face (URDF link `mount`, centre of the
    forearm's flat bottom face) with the wrist joint at `wrist` (rad). At 0: palm origin 150.3 mm along the
    finger axis, axes aligned with the mount."""
    model = model or OrcaHand()
    T_root_mount = next(j.origin for j in load_joints(URDF_PATH) if j.child == "mount")
    q = np.zeros(hand.NUM_JOINTS)
    q[_WRIST_I] = wrist
    return np.linalg.inv(T_root_mount) @ model.transform("hand_root", "palm", q)


def mount_matrix(T_flange_mount):
    """T_flange_mount (4x4) from station.yaml arm.T_flange_mount = [x, y, z, roll, pitch, yaw] (m, deg, URDF rpy)."""
    v = np.asarray(T_flange_mount, dtype=np.float64)
    if v.shape != (6,):
        raise ValueError(f"T_flange_mount must be [x, y, z, roll, pitch, yaw], got {T_flange_mount!r}")
    T = np.eye(4)
    T[:3, :3] = rpy_matrix(*np.deg2rad(v[3:]))
    T[:3, 3] = v[:3]
    return T


def flange_to_palm(T_flange_mount, wrist=0.0, model=None):
    """T_flange_palm (4x4) from station.yaml arm.T_flange_mount = [x, y, z, roll, pitch, yaw] (m, deg)."""
    return mount_matrix(T_flange_mount) @ orca_mount_to_palm(model, wrist)


def orca_keypoints(q, model=None, palm_fixed_knuckles=False):
    """(8, 3) keypoints in the palm frame for joint vector q (17,), KEYPOINT_NAMES order.

    The ORCA's MCP joints sit after its abduction joints, so its knuckles move (and the palm frame built from them
    tilts) when the index or pinky spreads; a human's don't. palm_fixed_knuckles: take them at zero abduction (fixed
    in the palm), as retarget.orca_to_human does."""
    model = model or OrcaHand()
    pts = np.zeros((8, 3))
    for i, f in enumerate(FINGERS):
        pts[i] = model.finger_points(f, q)[-1]
    qk = np.zeros(hand.NUM_JOINTS) if palm_fixed_knuckles else q
    pts[INDEX_KNUCKLE] = model.finger_points("index", qk)[_KNUCKLE["index"]]
    pts[PINKY_KNUCKLE] = model.finger_points("pinky", qk)[_KNUCKLE["pinky"]]
    return pts


def palm_alignment(model=None):
    """R_palm_wf (3x3): the wrist frame built from the ORCA's own wrist and index/pinky knuckles
    (transforms.wrist_frame, the construction used on human landmarks), in the palm frame, at q = 0. A few
    degrees from identity; palm_from_keypoints undoes it so human keypoints give ORCA palm axes."""
    k = orca_keypoints(np.zeros(hand.NUM_JOINTS), model)
    return wrist_frame(k[WRIST], k[INDEX_KNUCKLE], k[PINKY_KNUCKLE])[:3, :3]


def palm_from_keypoints(pts, R_palm_wf):
    """T_ref_palm (4x4) from (8, 3) keypoints in frame ref: origin at the wrist keypoint, ORCA palm axes."""
    T = wrist_frame(pts[WRIST], pts[INDEX_KNUCKLE], pts[PINKY_KNUCKLE])
    T[:3, :3] = T[:3, :3] @ R_palm_wf.T
    return T


def transform_points(T, P):
    P = np.asarray(P, dtype=np.float64)
    return P @ T[:3, :3].T + T[:3, 3]


class HandScaler:
    """Human <-> ORCA hand size, in the palm frame (linear and exactly invertible).

    human knuckle = s_palm * ORCA knuckle (about the wrist); human tip of finger f = H_f + s_f * (ORCA tip - K_f),
    K_f = the ORCA's knuckle of f at q = 0, H_f = the human's knuckle of f in the palm frame (default s_palm * K_f;
    retarget.fit_scaler measures it: human knuckles don't sit where the scaled ORCA's do, and anchoring a finger at
    the wrong knuckle makes the ORCA straighten or over-curl it to reach the tip). All scales 1 (the default) =
    identity. The palm axes built from scaled keypoints are unchanged (uniform scale about the wrist).
    From the retarget/human-to-orca branch; load the fitted one with HandScaler.load (hand_scale.json)."""

    def __init__(self, s_palm=1.0, s_finger=(1.0,) * 5, model=None, knuckles_human=None):
        self.s_palm = float(s_palm)
        self.s_finger = np.asarray(s_finger, dtype=np.float64).reshape(5)
        model = model or OrcaHand()
        q0 = np.zeros(hand.NUM_JOINTS)
        self.K = np.array([model.finger_points(f, q0)[_KNUCKLE[f]] for f in FINGERS])
        self.H = self.s_palm * self.K if knuckles_human is None else \
            np.asarray(knuckles_human, dtype=np.float64).reshape(5, 3)

    @classmethod
    def load(cls, path, model=None):
        """From a JSON file {s_palm, s_finger, knuckles_human} (retarget.fit_scaler's output)."""
        import json
        d = json.loads(open(path).read())
        return cls(d.get("s_palm", 1.0), d.get("s_finger", (1.0,) * 5), model, d.get("knuckles_human"))

    @property
    def identity(self):
        return self.s_palm == 1.0 and np.all(self.s_finger == 1.0) and np.allclose(self.H, self.K)

    def orca_to_human(self, pts):
        pts = np.array(pts, dtype=np.float64)
        n = len(pts)
        pts[:5] = self.H + self.s_finger[:, None] * (pts[:5] - self.K)
        if n > 5:
            pts[5:] = self.s_palm * pts[5:]
        return pts

    def human_to_orca(self, pts):
        pts = np.array(pts, dtype=np.float64)
        n = len(pts)
        pts[:5] = self.K + (pts[:5] - self.H) / self.s_finger[:, None]
        if n > 5:
            pts[5:] = pts[5:] / self.s_palm
        return pts


def _kabsch(A, B):
    """(R, t) minimising sum |R a + t - b|^2 over corresponding rows of A, B (N, 3)."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def _limit_rotation(R_from, R_to, max_rad):
    """R_to, or the rotation max_rad from R_from towards it (geodesic) if R_to is farther."""
    dR = R_from.T @ R_to
    ang = float(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
    if max_rad is None or ang <= max_rad or ang < 1e-9:
        return R_to, ang
    w = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / (2 * np.sin(ang))
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    a = max_rad
    return R_from @ (np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K), ang


class RobotHand:
    """The mounted ORCA: its keypoints from the measured state, and keypoint targets -> commands.

    Fixed wrist: the policy never moves the ORCA wrist; it is commanded at wrist_q (hand.NEUTRAL, the middle of its
    range) and the arm takes the palm's whole orientation, pitch included. The flange pose is derived from the target
    palm pose through arm.T_flange_mount (bracket + adapter) and the wrist at its actual (measured) angle."""

    def __init__(self, T_flange_mount, scaler=None, ik=None, wrist_q=None, palm_offset=None, model=None):
        """T_flange_mount: station.yaml arm.T_flange_mount. wrist_q: the fixed ORCA wrist angle (rad, default
        hand.NEUTRAL). palm_offset: optional 4x4 applied to the palm pose built from target keypoints (human wrist
        landmark vs the ORCA wrist joint)."""
        self.model = model or OrcaHand()
        self.T_flange_mount = list(T_flange_mount)
        self.scaler = scaler or HandScaler(model=self.model)
        self.ik = ik or HandIK(self.model)
        self.wrist_q = float(hand.NEUTRAL_RAD[_WRIST_I] if wrist_q is None else wrist_q)
        self.wrist_index = _WRIST_I
        self.palm_offset = np.eye(4) if palm_offset is None else np.asarray(palm_offset, dtype=np.float64)
        self.R_palm_wf = palm_alignment(self.model)
        # the palm triangle in the palm frame, at q = 0 (knuckles at zero abduction: fixed in the palm)
        self.T_palm_tri = self.triangle_pose(orca_keypoints(np.zeros(hand.NUM_JOINTS), self.model))
        self._T_flange_palm = {}

    def flange_to_palm(self, wrist):
        key = round(float(wrist), 6)
        if key not in self._T_flange_palm:
            if len(self._T_flange_palm) > 256:
                self._T_flange_palm.clear()
            self._T_flange_palm[key] = flange_to_palm(self.T_flange_mount, key, self.model)
        return self._T_flange_palm[key]

    def palm_pose(self, flange_pos, flange_quat, q):
        """T_base_palm (4x4) from the flange pose and the measured joints (uses the measured wrist angle)."""
        return pose_to_matrix(flange_pos, flange_quat) @ self.flange_to_palm(q[_WRIST_I])

    def keypoints(self, flange_pos, flange_quat, q, human=True):
        """(8, 3) keypoints in the robot base frame. human: through HandScaler.orca_to_human (what a policy
        trained on human hands should see)."""
        pts = orca_keypoints(q, self.model)
        if human:
            pts = self.scaler.orca_to_human(pts)
        return transform_points(self.palm_pose(flange_pos, flange_quat, q), pts)

    @staticmethod
    def triangle_pose(pts):
        """T_ref_tri (4x4) from (>= 8, 3) keypoints in frame ref: wrist_frame axes (+z towards the knuckles, +x
        index -> pinky, +y out of the palm), origin at the centroid of the wrist and index/pinky knuckles."""
        T = wrist_frame(pts[WRIST], pts[INDEX_KNUCKLE], pts[PINKY_KNUCKLE])
        T[:3, 3] = np.asarray(pts, dtype=np.float64)[[WRIST, INDEX_KNUCKLE, PINKY_KNUCKLE]].mean(0)
        return T

    def solve(self, targets, q_prev, T_base_palm=None, wrist_meas=None):
        """Keypoint targets (K, 3) in the base frame -> (flange_pos, flange_quat, hand_q (17,), tip errors (5,) m).

        K = 8: the palm pose comes from the wrist and knuckle targets (the palm triangle), its whole orientation
        included; the flange pose puts the palm there through arm.T_flange_mount at the wrist's actual angle
        (wrist_meas, the measured wrist, else the fixed wrist_q), so the arm takes all of the pitch. K = 5 (fingertips
        only): pass T_base_palm (e.g. the current palm pose: the arm holds, only the fingers move). Either way the
        wrist is commanded at the fixed wrist_q. Fingertips are moved into the palm frame, scaled to the ORCA
        (HandScaler.human_to_orca) and solved finger by finger with HandIK (warm start q_prev)."""
        targets = np.asarray(targets, dtype=np.float64)
        if len(targets) >= 8:
            # the triangle in the palm frame at the current finger abduction (the knuckles move a little with it)
            q_ref = np.asarray(q_prev, dtype=np.float64) if q_prev is not None and np.isfinite(q_prev).all() else None
            T_palm_tri = self.T_palm_tri if q_ref is None else self.triangle_pose(orca_keypoints(q_ref, self.model))
            T_base_palm = self.triangle_pose(targets) @ np.linalg.inv(T_palm_tri) @ self.palm_offset
        elif T_base_palm is None:
            raise ValueError("fingertip-only targets need T_base_palm (the palm pose to keep)")
        wrist_geom = self.wrist_q if wrist_meas is None or not np.isfinite(wrist_meas) else float(wrist_meas)
        pts_palm = self.scaler.human_to_orca(transform_points(np.linalg.inv(T_base_palm), targets[:8]))
        res = self.ik.solve(pts_palm[:5], q_start=q_prev, wrist_q=self.wrist_q)
        T_base_flange = T_base_palm @ np.linalg.inv(self.flange_to_palm(wrist_geom))
        return T_base_flange[:3, 3].copy(), matrix_to_quat(T_base_flange[:3, :3]), res.q, res.error

    def solve_palm(self, targets, q_hand, wrist_meas=None, human=True):
        """Palm-only targets (3, 3) = wrist, index knuckle, pinky knuckle in the base frame (a palm + grasp policy)
        -> (flange_pos, flange_quat, hand_q (17,), T_base_palm). The palm pose is the target triangle against the
        hand's own triangle at q_hand (human: the HandScaler-sized one, as RobotHand.keypoints(human=True) measures
        it, so feeding back the measured palm keypoints holds the flange exactly); the flange as in solve(). The
        fingers are not solved: hand_q = q_hand (e.g. the grasp posture) with the wrist at the fixed wrist_q."""
        targets = np.asarray(targets, dtype=np.float64)
        if targets.shape != (3, 3):
            raise ValueError(f"solve_palm: targets (3, 3) wrist + knuckles, got {targets.shape}")
        q = np.asarray(q_hand, dtype=np.float64).copy()
        q[_WRIST_I] = self.wrist_q
        own = orca_keypoints(q, self.model)
        if human:
            own = self.scaler.orca_to_human(own)
        full = np.zeros((8, 3))
        full[list(PALM)] = targets
        T_base_palm = self.triangle_pose(full) @ np.linalg.inv(self.triangle_pose(own)) @ self.palm_offset
        wrist_geom = self.wrist_q if wrist_meas is None or not np.isfinite(wrist_meas) else float(wrist_meas)
        T_base_flange = T_base_palm @ np.linalg.inv(self.flange_to_palm(wrist_geom))
        return T_base_flange[:3, 3].copy(), matrix_to_quat(T_base_flange[:3, :3]), q, T_base_palm

    def solve_tips(self, targets, q_prev, T_base_palm, wrist_meas=None, iters=2, max_rot_rad=None, retarget=None):
        """Fingertip-only targets (>= 5, 3; rows 5+ ignored), base frame -> the palm pose AND the finger joints
        (deploy_fingertip_policies.md option A). -> (flange_pos, flange_quat, hand_q (17,), tip errors (5,) m,
        T_base_palm target, palm rotation asked for (rad)).

        The rigid motion that best maps the hand's fingertips at q_prev (in the palm frame, human-sized like the
        policy's inputs) onto the targets (Kabsch, 5 points) gives the palm target; its rotation away from
        T_base_palm (the current, measured palm pose) is limited to max_rot_rad per call (the fit is noisy when
        the fingers close); the translation then puts the fingertips' centroid on the targets'. The fingers are
        solved in that palm frame (HandIK), and the fit is repeated `iters` times with the new finger shape. No
        state between calls: everything starts from the measured palm and q_prev. The wrist is commanded at the
        fixed wrist_q; the flange goes through arm.T_flange_mount at wrist_meas (measured), else wrist_q.
        retarget: a kinematics.retarget.HumanToOrca (same scaler as this RobotHand) solves the fingers instead of
        the plain HandIK: human joint ranges, rest / smoothness pulls, the thumb prior and curl. It keeps the last
        tick's solution for its smoothness pull (reset it at the start of a run)."""
        tgt = np.asarray(targets, dtype=np.float64)[:5]
        if not np.isfinite(tgt).all():
            raise ValueError("fingertip targets contain NaN")
        T_cur = np.asarray(T_base_palm, dtype=np.float64)
        q = np.asarray(q_prev if q_prev is not None else hand.NEUTRAL_RAD, dtype=np.float64).copy()
        q[_WRIST_I] = self.wrist_q
        T, ang, res = T_cur, 0.0, None
        for rnd in range(1 + max(0, int(iters))):
            tips = self.scaler.orca_to_human(orca_keypoints(q, self.model))[:5]     # palm frame, this finger shape
            R, _ = _kabsch(tips, tgt)
            R, ang_i = _limit_rotation(T_cur[:3, :3], R, max_rot_rad)
            ang = ang_i if res is None else ang
            T = np.eye(4)
            T[:3, :3] = R
            T[:3, 3] = tgt.mean(0) - R @ tips.mean(0)
            if retarget is None:
                res = self.ik.solve(self.scaler.human_to_orca(transform_points(np.linalg.inv(T), tgt)), q_start=q,
                                    wrist_q=self.wrist_q)
            else:
                last = rnd == max(0, int(iters))
                res = retarget.solve_in_palm(T, tgt, wrist_q=self.wrist_q, commit=last)
                res.error = res.tip_error
            q = res.q
        wrist_geom = self.wrist_q if wrist_meas is None or not np.isfinite(wrist_meas) else float(wrist_meas)
        T_base_flange = T @ np.linalg.inv(self.flange_to_palm(wrist_geom))
        return T_base_flange[:3, 3].copy(), matrix_to_quat(T_base_flange[:3, :3]), res.q, res.error, T, ang
