"""Human hand keypoints <-> ORCA joints, with human-like finger postures (numpy only).

From the retarget/human-to-orca branch (d0ce4df, d1f0116; imitate_common -> kinematics); CHANGED (deploy):
HumanToOrca.solve_in_palm for fingertip-only policies (the palm comes from RobotHand.solve_tips' fit).

The policy only sees human keypoints (hand_points.KEYPOINT_NAMES: 5 tips, wrist, index/pinky knuckle); this
module sits at its edges:
    orca_to_human(q)          robot joints -> the 8 keypoints, human-sized (the policy's input)
    HumanToOrca()(keypoints)  8 predicted keypoints -> 17 ORCA joints (the policy's output)

HumanToOrca: the palm frame comes from the wrist and knuckles (hand_points.palm_from_keypoints), the fingertips are
scaled to the ORCA (HandScaler) and each finger is solved by HandIK on its fingertip, with
  (a) joint limits narrowed to what a human finger does (HUMAN_ROM_DEG: no backwards PIPs, knuckles hyperextended
      at most 15 deg, the spread a human hand shows; measured on our demos),
  (b) a pull towards a relaxed rest posture (REST_DEG); a finger's spread is pulled harder the more its knuckle
      is bent (a curled human finger cannot splay),
  (c) a pull towards the previous solution (smoothness between frames),
  (d) optionally, a pull towards the joint angles the full 21-landmark human hand shows (human_hand.AngleMap);
      only live hand tracking has those, the policy's 8 keypoints don't,
  (e) with 21 landmarks, the thumb's two phalanges (MCP -> IP -> tip) aimed along the human's: the ORCA thumb
      has four joints for its tip, and left to the rest pull the solver swings its base (thumb_cmc) first and
      parks it on its -45 deg stop (16 % of frames; 7 % with this); matching joint *positions* instead fails, the
      ORCA's thumb proportions are too different,
  (f) with 8 keypoints only (the policy), the thumb pulled towards ThumbPrior: the posture (e) gave for the
      nearest tip targets in recordings with 21 landmarks (packages/retarget/thumb_prior.json).
All pulls are quadratic in the joints, so they add into one posture reference and weight for HandIK: cost =
|tip - target|^2 + sum_k w_k |q - r_k|^2 (m^2, weights in m^2 per rad^2: 1e-5 makes 1 rad cost like ~3 mm).
The fingertips win; the pulls decide what the tips leave open (the thumb's fourth joint, unreachable targets, near
straight fingers) and keep a joint from snapping between solutions.

Joint signs (hand.JOINT_NAMES, palm frame): mcp/pip + = flexion (towards +y, the palm side); abd + = towards the
thumb side (-x). hand.NEUTRAL_DEG's spread is not a human one (its pinky sits ~25 deg further towards the ring
finger than the operator's ever did); REST_DEG uses the measured one.
"""
from dataclasses import dataclass

import numpy as np

from . import hand
from .hand_ik import HandIK
from .hand_points import HandScaler, orca_keypoints, palm_alignment, palm_from_keypoints, transform_points
from .orca_kinematics import FINGERS, OrcaHand

# Human-like ranges, degrees, in the ORCA's joint conventions, clipped to its ROMs. Fingers: the 1st-99th percentile
# of the angles the operator's hand showed in six Aria demos (human_hand.AngleMap; Nov 20 recordings) widened by
# ~5 deg; PIPs never bend backwards (the human's 1st percentile is +13..+23 deg), knuckles at most 15 deg (passive
# hyperextension is normal), a fist past the ORCA's 107 deg PIP stays at its limit. Thumb (not measurable from the
# landmarks): the ORCA's range with the extremes taken off, except the CMC's lower end: the operator's thumb needs all
# of it, and a -35 stop made the CMC park there and pop off it.
HUMAN_ROM_DEG = {
    "wrist": hand.ROM_DEG["wrist"],
    "thumb_cmc": (-45, 33), "thumb_abd": (-18, 55), "thumb_mcp": (-10, 85), "thumb_dip": (-15, 90),
    "index_abd": (-25, 15), "index_mcp": (-15, 90), "index_pip": (0, 107),
    "middle_abd": (-22, 6), "middle_mcp": (-15, 90), "middle_pip": (0, 107),
    "ring_abd": (-22, 6), "ring_mcp": (-15, 90), "ring_pip": (0, 107),
    "pinky_abd": (-19, 13), "pinky_mcp": (-15, 90), "pinky_pip": (0, 107),
}
# a relaxed hand: the medians of the same demos (spread as the operator held it, knuckles 15, PIPs 40), the thumb as
# in hand.NEUTRAL_DEG
REST_DEG = dict(hand.NEUTRAL_DEG, wrist=0, index_abd=-1, middle_abd=-4, ring_abd=-5, pinky_abd=-5)
REST_DEG.update({f"{f}_{j}": v for f in FINGERS[1:] for j, v in (("mcp", 15), ("pip", 40))})

HUMAN_LOWER_RAD = np.deg2rad([HUMAN_ROM_DEG[j][0] for j in hand.JOINT_NAMES])
HUMAN_UPPER_RAD = np.deg2rad([HUMAN_ROM_DEG[j][1] for j in hand.JOINT_NAMES])
REST_RAD = np.deg2rad([REST_DEG[j] for j in hand.JOINT_NAMES])

_J = {n: i for i, n in enumerate(hand.JOINT_NAMES)}
_ABD = np.array([_J[f"{f}_abd"] for f in FINGERS[1:]])
_MCP = np.array([_J[f"{f}_mcp"] for f in FINGERS[1:]])
_THUMB = np.array([_J[j] for j in hand.JOINT_NAMES if j.startswith("thumb")])
_THUMB_BASE = np.array([_J["thumb_cmc"], _J["thumb_abd"]])
_THUMB_BASE_SHARE = np.array([1.0, 0.5])
_THUMB_CURL = np.array([_J["thumb_mcp"], _J["thumb_dip"]])


@dataclass
class Weights:
    """Posture pulls, m^2 per rad^2 (see the module docstring)."""
    rest: float = 2e-6            # every finger joint towards REST_DEG
    rest_thumb: float = 1e-5      # the thumb has a spare joint: rest decides it
    rest_abd_bent: float = 1e-3   # extra pull of a finger's spread to rest, times sin^2(knuckle flexion): a curled
                                  # finger past the PIP limit otherwise swings sideways to shave off tip error
    smooth: float = 5e-6          # towards the previous frame's solution
    thumb_base_smooth: float = 3e-5   # extra smoothness for thumb_cmc (half for thumb_abd): being at the root, they
                                      # move the tip most per degree, so the solver swings them first
    thumb_base_rest: float = 0.0      # extra pull of the same to rest; >0 makes the upper thumb joints bend
                                      # backwards to reach the tip instead (tried 3e-5: 22 % of frames)
    angles: float = 3e-5          # towards the human joint angles (only with 21 landmarks)
    thumb_bones: float = 0.3      # (e) aim the thumb's two phalanges along the human's (21 landmarks; unitless:
                                  # 1 = a bone off by 1 rad costs like its length in tip error)
    thumb_prior: float = 1e-4     # (f) the thumb's joints towards ThumbPrior's posture for its tip target
    thumb_curl: float = 1e-3      # (g) ThumbCurl "pull": 1 rad off the curve costs like ~30 mm of tip error

    @classmethod
    def none(cls):
        """No pulls at all: the plain fingertip IK (the baseline)."""
        return cls(**{k: 0.0 for k in cls.__dataclass_fields__})


class ThumbPrior:
    """The thumb's posture as a function of its tip target (ORCA palm frame): Gaussian-kernel average of the thumb
    joints that retargeting with 21 landmarks (e) gave for recorded tip targets (thumb_prior.py builds it). Smooth
    in the target; confidence fades to 0 away from the recorded targets (then rest decides, as before)."""

    def __init__(self, tips, q, bandwidth=0.008):
        self.tips = np.asarray(tips, dtype=np.float64).reshape(-1, 3)
        self.q = np.asarray(q, dtype=np.float64).reshape(-1, len(_THUMB))
        self.bandwidth = float(bandwidth)

    @classmethod
    def load(cls, path):
        import json
        d = json.loads(open(path).read())
        return cls(d["tips"], d["q"], d.get("bandwidth", 0.008))

    def save(self, path, **meta):
        import json
        d = dict(meta, joints=[hand.JOINT_NAMES[i] for i in _THUMB], bandwidth=self.bandwidth,
                 tips=np.round(self.tips, 5).tolist(), q=np.round(self.q, 4).tolist())
        open(path, "w").write(json.dumps(d))

    def __call__(self, tip):
        """tip (3,) -> (q (4,) rad for thumb_cmc/abd/mcp/dip, confidence in [0, 1])."""
        d2 = np.sum((self.tips - tip) ** 2, axis=1) / (2 * self.bandwidth ** 2)
        w = np.exp(-(d2 - d2.min()))
        q = w @ self.q / w.sum()
        return q, float(np.exp(-d2.min()))       # 1 on a recorded target, 0.6 one bandwidth away


@dataclass
class ThumbCurl:
    """(g) A curled thumb when it opposes: Aria's thumb skeleton stays nearly flat (MCP 8-18 deg, IP ~10 deg flexed
    wherever the tip is), so (e)/(f) copy a flat thumb and the ORCA presses its pad flat against the object. Here
    the thumb's MCP and IP angles follow a fixed curve of the opposition o = how far the tip target sits in front
    of the palm (+y, ORCA palm frame), smoothstep from y_open to y_closed: o = 0 -> `open`, 1 -> `closed`.
    mode "pull": a strong posture pull towards the curve (weight Weights.thumb_curl * (0.1 + 0.9 o)); "lock": the
    two joints are set from the curve and only thumb_cmc/thumb_abd reach the tip."""
    mode: str = "pull"
    y_open: float = 0.055
    y_closed: float = 0.085
    open: tuple = (20.0, 10.0)     # (thumb_mcp, thumb_dip) deg
    closed: tuple = (50.0, 50.0)   # reached ~28 / 33 deg with the tip still pulling (Yannick's 54 demos)

    def opposition(self, tip):
        x = np.clip((tip[1] - self.y_open) / (self.y_closed - self.y_open), 0.0, 1.0)
        return float(x * x * (3 - 2 * x))

    def __call__(self, tip):
        """tip (3,) -> ((thumb_mcp, thumb_dip) rad, opposition)."""
        o = self.opposition(tip)
        return np.deg2rad((1 - o) * np.array(self.open) + o * np.array(self.closed)), o


@dataclass
class RetargetResult:
    q: np.ndarray          # (17,) rad, hand.JOINT_NAMES order
    tip_error: np.ndarray  # (5,) m, ORCA-scale distance from each fingertip to its target
    at_limit: np.ndarray   # (17,) bool, joint within 1 deg of its (human) limit
    T_ref_palm: np.ndarray  # 4x4, the palm frame built from the keypoints, in the keypoints' frame
    targets_palm: np.ndarray  # (5, 3) ORCA-scale fingertip targets in the palm frame


class HumanToOrca:
    def __init__(self, scaler=None, weights=None, human_rom=True, model=None, palm_offset=None, thumb_prior=None,
                 thumb_curl=None):
        """scaler: HandScaler (human <-> ORCA size; default identity, fit one with fit_scaler). human_rom: False
        solves in the full hand.py ROMs (and with weights=Weights.none() gives the plain fingertip IK, the
        baseline). palm_offset: optional 4x4 applied to the palm frame built from the keypoints. thumb_prior:
        ThumbPrior for (f), used when no 21 landmarks are given. thumb_curl: ThumbCurl for (g), applied after
        (e)/(f) (it overrides their thumb_mcp/thumb_dip)."""
        self.thumb_prior = thumb_prior
        self.thumb_curl = thumb_curl
        self.model = model or OrcaHand()
        self.scaler = scaler or HandScaler(model=self.model)
        self.w = weights or Weights()
        lower, upper = (HUMAN_LOWER_RAD, HUMAN_UPPER_RAD) if human_rom else (hand.LOWER_RAD, hand.UPPER_RAD)
        self.ik = HandIK(self.model, lower=lower, upper=upper, restart_tol=0.01)
        self.R_palm_wf = palm_alignment(self.model)
        self.palm_offset = np.eye(4) if palm_offset is None else np.asarray(palm_offset, dtype=np.float64)
        self._angle_map = None
        self.reset()

    def reset(self):
        """Forget the previous frame (the next solve starts from rest)."""
        self.q_prev = np.clip(REST_RAD, self.ik.lower, self.ik.upper)

    @property
    def angle_map(self):
        if self._angle_map is None:
            from .human_hand import AngleMap
            self._angle_map = AngleMap(self.model)
        return self._angle_map

    def posture(self, q_prev, q_human=None, w_human=None, q_thumb=None, w_thumb=0.0, extra=()):
        """(q_ref, weight) (17,) each: the rest, smoothness and human-angle pulls combined into one."""
        w = self.w
        w_rest = np.full(hand.NUM_JOINTS, float(w.rest))
        w_rest[_THUMB] = w.rest_thumb
        w_rest[_ABD] += w.rest_abd_bent * np.sin(np.clip(q_prev[_MCP], 0, np.pi / 2)) ** 2
        w_rest[_THUMB_BASE] += w.thumb_base_rest * _THUMB_BASE_SHARE
        w_smooth = np.full(hand.NUM_JOINTS, float(w.smooth))
        w_smooth[_THUMB_BASE] += w.thumb_base_smooth * _THUMB_BASE_SHARE
        parts = [(REST_RAD, w_rest), (q_prev, w_smooth)]
        if q_human is not None:
            ok = np.isfinite(q_human)
            wh = np.where(ok, w.angles * (np.ones(hand.NUM_JOINTS) if w_human is None else w_human), 0.0)
            parts.append((np.where(ok, q_human, 0.0), wh))
        if q_thumb is not None and np.any(np.asarray(w_thumb) > 0):
            r, wt = np.zeros(hand.NUM_JOINTS), np.zeros(hand.NUM_JOINTS)
            r[_THUMB], wt[_THUMB] = q_thumb, w_thumb
            parts.append((r, wt))
        parts += list(extra)
        W = sum(p[1] for p in parts)
        ref = sum(p[0] * p[1] for p in parts) / np.where(W > 0, W, 1.0)
        return np.where(W > 0, ref, q_prev), W

    def __call__(self, keypoints, landmarks21=None, wrist_q=0.0, aux=None):
        """keypoints: (8, 3) human keypoints in any frame (KEYPOINT_NAMES order). landmarks21: (21, 3) Aria
        landmarks in the same frame, optional, for (d) and (e); without them the thumb prior (f) is used. aux:
        extra HandIK point/bone targets (HandIK.solve). Returns a RetargetResult; keeps its q for the next call's
        smoothness."""
        kp = np.asarray(keypoints, dtype=np.float64)
        T = palm_from_keypoints(kp, self.R_palm_wf) @ self.palm_offset
        return self._solve(T, kp, landmarks21, wrist_q, aux)

    def solve_in_palm(self, T_ref_palm, tips, wrist_q=0.0, q_prev=None, commit=True):
        """(CHANGED, deploy) Fingertip-only: 5 human fingertip targets (>= 5, 3) in frame ref and a palm pose
        T_ref_palm found elsewhere (RobotHand.solve_tips' fit) -> RetargetResult. q_prev: warm start and smoothness
        reference (default: the last committed solution); commit: keep this solution for the next call (false for
        the inner rounds of an iterative fit). The thumb uses the prior (f) and curl (g), as with 8 keypoints."""
        return self._solve(np.asarray(T_ref_palm, dtype=np.float64), np.asarray(tips, dtype=np.float64)[:5],
                           None, wrist_q, None, q_prev, commit)

    def _solve(self, T, kp, landmarks21, wrist_q, aux, q_prev=None, commit=True):
        T_inv = np.linalg.inv(T)
        q_prev = self.q_prev if q_prev is None else np.clip(np.asarray(q_prev, np.float64), self.ik.lower, self.ik.upper)
        targets = self.scaler.human_to_orca(transform_points(T_inv, kp))[:5]
        q_human = w_human = q_thumb = None
        w_thumb = 0.0
        aux = dict(aux or {})
        if landmarks21 is not None:
            L = transform_points(T_inv, landmarks21)
            if self.w.angles > 0:
                q_human, w_human = self.angle_map.human_q(L)
            if self.w.thumb_bones > 0 and np.all(np.isfinite(L[[6, 7, 0]])):
                aux.setdefault("thumb", []).extend(self._thumb_bones(L))
        elif self.thumb_prior is not None and self.w.thumb_prior > 0 and np.all(np.isfinite(targets[0])):
            q_thumb, conf = self.thumb_prior(targets[0])
            w_thumb = np.full(len(_THUMB), self.w.thumb_prior * conf)
            if self.thumb_curl is not None:       # (g) decides the curl; the prior keeps the base
                w_thumb[2:] = 0.0
        extra, lock = [], None
        if self.thumb_curl is not None and np.all(np.isfinite(targets[0])):
            qc, o = self.thumb_curl(targets[0])
            if self.thumb_curl.mode == "lock":
                lock = dict(zip(_THUMB_CURL, qc))
                aux.pop("thumb", None)
            else:
                r, wc = np.zeros(hand.NUM_JOINTS), np.zeros(hand.NUM_JOINTS)
                r[_THUMB_CURL], wc[_THUMB_CURL] = qc, self.w.thumb_curl * (0.1 + 0.9 * o)
                extra.append((r, wc))
        q_ref, W = self.posture(q_prev, q_human, w_human, q_thumb, w_thumb, extra)
        res = self.ik.solve(targets, q_start=q_prev, wrist_q=wrist_q, q_ref=q_ref, posture_weight=W, aux=aux,
                            lock=lock)
        if commit:
            self.q_prev = res.q.copy()
        tol = np.deg2rad(1.0)
        at_limit = (res.q <= self.ik.lower + tol) | (res.q >= self.ik.upper - tol)
        at_limit[_J["wrist"]] = False
        return RetargetResult(q=res.q, tip_error=res.error, at_limit=at_limit, T_ref_palm=T, targets_palm=targets)


    def _thumb_bones(self, L):
        """(e): HandIK bone targets for the ORCA thumb's MCP -> IP -> tip, along the human's landmarks 6 -> 7 -> 0
        (palm frame), at the ORCA's bone lengths."""
        if not hasattr(self, "_thumb_len"):
            P = self.model.finger_points("thumb", np.zeros(hand.NUM_JOINTS))
            self._thumb_len = np.linalg.norm(P[3] - P[2]), np.linalg.norm(P[4] - P[3])
        out = []
        for (a, b), (ha, hb), n in zip(((2, 3), (3, 4)), ((6, 7), (7, 0)), self._thumb_len):
            u = L[hb] - L[ha]
            out.append(((a, b), n * u / np.linalg.norm(u), self.w.thumb_bones))
        return out


def orca_to_human(q, scaler=None, model=None):
    """(8, 3) keypoints of the ORCA at joints q (17,) in its palm frame, scaled to the human hand (the policy's
    input), knuckles fixed in the palm like a human's (orca_keypoints palm_fixed_knuckles). Place them in the robot
    frame with the palm pose (hand_points.RobotHand.palm_pose)."""
    scaler = scaler or HandScaler(model=model)
    return scaler.orca_to_human(orca_keypoints(q, model, palm_fixed_knuckles=True))


def fit_scaler(landmarks, model=None):
    """HandScaler from Aria landmarks (T, 21, 3) of one person (NaN frames skipped): palm scale = median wrist ->
    index/pinky knuckle distance over the ORCA's, finger scales = median bone length knuckle -> tip over the ORCA's
    (knuckle -> tip with the finger straight), human knuckles = median MCP landmark in the palm frame built from the
    8 keypoints. Bone lengths and knuckles barely depend on the pose, so any motion works."""
    from .human_hand import CHAINS_21, finger_lengths, keypoints8, palm_length

    model = model or OrcaHand()
    L = np.asarray(landmarks, dtype=np.float64).reshape(-1, 21, 3)
    L = L[np.isfinite(L).all((1, 2))]
    if len(L) == 0:
        raise ValueError("fit_scaler: no complete hand in the landmarks")
    q0 = np.zeros(hand.NUM_JOINTS)
    orca_palm = palm_length(orca_keypoints(q0, model))
    knuckle = {"thumb": 2, "index": 1, "middle": 1, "ring": 1, "pinky": 1}    # as hand_points._KNUCKLE
    orca_len = np.array([np.linalg.norm(np.diff(model.finger_points(f, q0)[knuckle[f]:], axis=0), axis=1).sum()
                         for f in FINGERS])
    s_palm = float(np.median(palm_length(keypoints8(L))) / orca_palm)
    s_finger = np.median(finger_lengths(L), axis=0) / orca_len
    R = palm_alignment(model)
    mcp = [CHAINS_21[f][0] for f in FINGERS]
    H = []
    for lm in L[:: max(1, len(L) // 2000)]:
        try:
            H.append(transform_points(np.linalg.inv(palm_from_keypoints(keypoints8(lm), R)), lm[mcp]))
        except ValueError:
            continue
    return HandScaler(s_palm, s_finger, model=model, knuckles_human=np.median(H, axis=0))


class OneEuro:
    """One-euro low-pass filter on an array (Casiez et al. 2012): smooths jitter at rest, little lag in fast moves.
    min_cutoff (Hz) sets the smoothing at rest, beta how fast the cutoff rises with speed (per m/s)."""

    def __init__(self, min_cutoff=1.5, beta=5.0, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        x = np.asarray(x, dtype=np.float64)
        if self.x is None or not np.all(np.isfinite(self.x)) or t <= self.t:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return x.copy()
        dt = t - self.t
        dx = (x - self.x) / dt
        self.dx = self.dx + self._alpha(self.d_cutoff, dt) * (dx - self.dx)
        cutoff = self.min_cutoff + self.beta * np.linalg.norm(self.dx, axis=-1, keepdims=True)
        self.x = self.x + self._alpha(cutoff, dt) * (x - self.x)
        self.t = t
        return self.x.copy()


class RetargetStats:
    """Running fingertip error and joint-limit statistics over many frames."""

    def __init__(self):
        self.err, self.at_limit, self.q = [], [], []

    def add(self, res, scale=None):
        """scale: (5,) human-per-ORCA finger scales, to report errors in human mm (default ORCA mm)."""
        e = res.tip_error if scale is None else res.tip_error * scale
        self.err.append(e)
        self.at_limit.append(res.at_limit)
        self.q.append(res.q)

    def summary(self):
        err = np.array(self.err) * 1000
        lim = np.array(self.at_limit)
        q = np.array(self.q)
        return {
            "frames": len(err),
            "tip_error_mm_median": dict(zip(FINGERS, np.nanmedian(err, 0).round(1).tolist())),
            "tip_error_mm_p90": dict(zip(FINGERS, np.nanpercentile(err, 90, 0).round(1).tolist())),
            "at_limit_pct": {j: round(100 * float(v), 1) for j, v in zip(hand.JOINT_NAMES, lim.mean(0)) if v > 0},
            "frames_any_limit_pct": round(100 * float(lim.any(1).mean()), 1),
            "mean_abs_step_deg": round(float(np.rad2deg(np.abs(np.diff(q, axis=0))).mean()), 2) if len(q) > 1 else 0.0,
        }
