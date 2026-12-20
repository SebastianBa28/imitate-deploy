"""The human hand as Aria hand tracking sees it: 21 landmarks -> our 8 keypoints, finger lengths, joint angles.

Aria landmark order (projectaria_tools HandLandmark): 0-4 fingertips (thumb..pinky), 5 wrist, 6 thumb
intermediate (MCP), 7 thumb distal (IP), then per finger proximal (MCP) / intermediate (PIP) / distal (DIP):
index 8-10, middle 11-13, ring 14-16, pinky 17-19, 20 palm centre.

Joint angles use one construction for the human landmarks and for the ORCA's own joint points (finger_angles), in
the palm frame (orca_kinematics: +z along the fingers, +x index -> pinky, +y the palm side, which fingers curl
towards), so a map fitted on the ORCA's own FK (AngleMap) turns human angles into ORCA joint angles. Thumb angles are
not estimated (no CMC landmark, and its four ORCA joints don't map one to one).
"""
import numpy as np

from . import hand
from .orca_kinematics import FINGERS, OrcaHand

NUM_LANDMARKS = 21
WRIST = 5
KEYPOINTS_21 = (0, 1, 2, 3, 4, 5, 8, 17)   # hand_points.KEYPOINT_NAMES order
# per finger: knuckle (MCP), PIP, DIP, tip; the thumb: MCP, IP, tip
CHAINS_21 = {
    "thumb": (6, 7, 0),
    "index": (8, 9, 10, 1),
    "middle": (11, 12, 13, 2),
    "ring": (14, 15, 16, 3),
    "pinky": (17, 18, 19, 4),
}
BONES_21 = [(5, 6), (6, 7), (7, 0)] + [(a, b) for f in FINGERS[1:] for a, b in
                                       zip((5,) + CHAINS_21[f][:-1], CHAINS_21[f])] + [(8, 11), (11, 14), (14, 17)]
# the ORCA joint each finger angle drives: (abd, mcp, pip) per finger
ANGLE_JOINTS = {f: (f"{f}_abd", f"{f}_mcp", f"{f}_pip") for f in FINGERS[1:]}


def keypoints8(landmarks):
    """(..., 21, 3) Aria landmarks -> (..., 8, 3) training keypoints."""
    return np.asarray(landmarks)[..., KEYPOINTS_21, :]


def finger_lengths(landmarks):
    """(..., 21, 3) -> (..., 5) length (m) of each finger from its knuckle (MCP) to the tip along its bones."""
    L = np.asarray(landmarks, dtype=np.float64)
    out = []
    for f in FINGERS:
        c = L[..., CHAINS_21[f], :]
        out.append(np.linalg.norm(np.diff(c, axis=-2), axis=-1).sum(-1))
    return np.stack(out, axis=-1)


def palm_length(pts8):
    """(..., 8, 3) keypoints -> (...) mean wrist-to-knuckle distance (index and pinky), m."""
    p = np.asarray(pts8, dtype=np.float64)
    return (np.linalg.norm(p[..., 6, :] - p[..., 5, :], axis=-1) + np.linalg.norm(p[..., 7, :] - p[..., 5, :], axis=-1)) / 2


def _signed_angle(v0, v1, axis):
    """Angle (rad) from v0 to v1 about `axis`, both projected onto the plane normal to it."""
    axis = axis / np.linalg.norm(axis)
    a = v0 - np.dot(v0, axis) * axis
    b = v1 - np.dot(v1, axis) * axis
    return float(np.arctan2(np.dot(axis, np.cross(a, b)), np.dot(a, b)))


def finger_angles(wrist, mcp, pip, tip):
    """(abd, mcp flexion, pip flexion) in rad from four points in the palm frame. Flexion is + towards the palm (+y),
    abduction + towards the thumb side (-x), as the ORCA joints. pip is the chord angle PIP -> tip (a human's PIP and
    DIP together; the ORCA's distal part is one rigid piece). abd is ill-defined with the knuckle bent ~90 deg:
    use abd_confidence."""
    y = np.array([0.0, 1.0, 0.0])
    meta, u1, u2 = mcp - wrist, pip - mcp, tip - pip
    flex_mcp = _signed_angle(meta, u1, np.cross(meta, y))
    flex_pip = _signed_angle(u1, u2, np.cross(u1, y))
    abd = _signed_angle(meta, u1, -y)
    return abd, flex_mcp, flex_pip


def abd_confidence(flex_mcp):
    """Weight in [0, 1] for an abduction read at this knuckle flexion (rad): 1 straight, 0 at 90 deg."""
    return float(np.cos(np.clip(flex_mcp, 0.0, np.pi / 2)) ** 2)


def _features(ang):
    """(n, 3) finger angles (abd, mcp, pip) -> (n, 8) regression features for AngleMap."""
    s, f1, f2 = np.atleast_2d(ang).T
    return np.stack([s, f1, f2, s * f1, s * f2, f1 * f2, np.sin(f1), np.ones(len(s))], axis=1)


class AngleMap:
    """Human finger angles -> ORCA joint angles (rad), per finger, fitted on the ORCA's own FK.

    finger_angles on the ORCA's joint points is close to its joint angles for flexion but not for abduction: its
    abduction axes are tilted, so bending the knuckle changes the measured spread. A small polynomial in the three
    angles (_features), least squares over random in-range poses, maps them back to within ~1 deg (pinky ~3)."""

    def __init__(self, model=None, n=1500, seed=0):
        self.model = model or OrcaHand()
        rng = np.random.default_rng(seed)
        self.W, self.residual_deg = {}, {}
        for f in FINGERS[1:]:
            idx = [hand.JOINT_NAMES.index(j) for j in ANGLE_JOINTS[f]]
            qs = rng.uniform(hand.LOWER_RAD[idx], hand.UPPER_RAD[idx], size=(n, 3))
            qs[:, 1] = np.clip(qs[:, 1], -0.3, 1.3)       # abduction is only readable with the knuckle not curled
            X = _features(np.array([self._orca_angles(f, idx, q) for q in qs]))
            self.W[f], *_ = np.linalg.lstsq(X, qs, rcond=None)
            rms = np.sqrt(np.mean((X @ self.W[f] - qs) ** 2, axis=0))
            self.residual_deg.update(zip(ANGLE_JOINTS[f], np.rad2deg(rms)))

    def _orca_angles(self, f, idx, qf):
        q = np.zeros(hand.NUM_JOINTS)
        q[idx] = qf
        p = self.model.finger_points(f, q)               # abd, mcp, pip, tip
        return finger_angles(np.zeros(3), p[1], p[2], p[3])

    def human_q(self, landmarks_palm):
        """(21, 3) landmarks in the ORCA palm frame (human scale is fine: angles only) -> (q (17,), weight (17,)):
        the ORCA angles a human pose implies, NaN where not estimated (thumb, wrist); weight in [0, 1] (abduction
        fades out as the knuckle bends)."""
        L = np.asarray(landmarks_palm, dtype=np.float64)
        q = np.full(hand.NUM_JOINTS, np.nan)
        w = np.zeros(hand.NUM_JOINTS)
        if not np.all(np.isfinite(L)):
            return q, w
        for f in FINGERS[1:]:
            m, p, _, t = CHAINS_21[f]
            ang = finger_angles(L[WRIST], L[m], L[p], L[t])
            qf = _features(ang)[0] @ self.W[f]
            for k, j in enumerate(ANGLE_JOINTS[f]):
                i = hand.JOINT_NAMES.index(j)
                q[i] = qf[k]
                w[i] = abd_confidence(ang[1]) if k == 0 else 1.0
        return q, w
