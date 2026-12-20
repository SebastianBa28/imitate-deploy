"""Fingertip IK for the ORCA hand (numpy only).

Each finger is solved on its own (a fingertip depends only on that finger's joints) by
Levenberg-Marquardt on |tip(q) - target|^2, clamped to the hand.py ROMs, starting from q_start (normally
last tick's solution). Small damped steps from the warm start pick one answer for the redundant thumb and
keep motion smooth. Clamping can trap a cold start against a limit (e.g. knuckle hyperextended, tip
joint fully curled), so a finger left more than `restart_tol` away is re-solved from a few fixed seeds
and the best result kept. Unreachable targets give the closest reachable pose; the leftover error per
finger is returned so it can be logged.

Targets are in the palm frame (see orca_kinematics). The ORCA `wrist` joint is not solved: it is set to
`wrist_q` (default 0) so the arm alone takes the wrist pose.
"""
from dataclasses import dataclass

import numpy as np

from . import hand
from .orca_kinematics import FINGERS, OrcaHand


@dataclass
class IKResult:
    q: np.ndarray        # (17,) rad, hand.JOINT_NAMES order
    error: np.ndarray    # (5,) m, distance from each fingertip to its target (NaN where the target was NaN)
    iters: int           # most iterations used by any finger, restarts included


class HandIK:
    def __init__(self, model=None, damping=1e-6, max_iters=30, tol=1e-4, restart_tol=2e-3, max_step=0.3,
                 wrist_q=0.0, posture_weight=0.0, lower=None, upper=None):
        """damping: Levenberg-Marquardt term (m^2 per rad^2) that keeps steps stable near singular poses.
        tol: stop a finger once its tip is closer than this (m) or its step is below 1e-6 rad.
        restart_tol: re-solve a finger from the fixed seeds if it ends further than this (m) from its target.
        max_step: largest joint change per iteration (rad); near a straight (singular) finger an uncapped step
        is huge and throws the joints into a limit corner they cannot leave.
        posture_weight: cost (m^2 per rad^2) of moving away from q_start, added to |tip - target|^2: a number,
        or (17,) per joint in hand.JOINT_NAMES order. 0 = pure fingertip fit. For streaming targets (teleop), a small value (1e-5: 1 rad costs like ~3 mm) keeps a
        slightly unreachable target from throwing a weakly constrained joint (abduction of a curled finger) from
        limit to limit between ticks, at the price of a little fingertip accuracy.
        lower, upper: (17,) joint limits (rad) to solve within, default the hand.py ROMs (retarget.py passes a
        tighter, human-like range)."""
        self.model = model or OrcaHand()
        self.damping, self.max_iters, self.tol, self.wrist_q = damping, max_iters, tol, wrist_q
        self.restart_tol, self.max_step = restart_tol, max_step
        self.posture_weight = np.broadcast_to(np.asarray(posture_weight, dtype=np.float64), (hand.NUM_JOINTS,)).copy()
        self.lower = hand.LOWER_RAD.copy() if lower is None else np.asarray(lower, dtype=np.float64).copy()
        self.upper = hand.UPPER_RAD.copy() if upper is None else np.asarray(upper, dtype=np.float64).copy()
        mid = (self.lower + self.upper) / 2
        self.seeds = [np.clip(np.zeros(hand.NUM_JOINTS), self.lower, self.upper),
                      np.clip(hand.NEUTRAL_RAD, self.lower, self.upper), mid]

    def solve(self, targets, q_start=None, lock=None, wrist_q=None, q_ref=None, posture_weight=None, aux=None):
        """targets: (5, 3) fingertip positions in the palm frame, FINGERS order; a NaN row keeps that finger at
        q_start. q_start: (17,) warm start, default hand.NEUTRAL_RAD. lock: {joint index: angle (rad)} joints set
        from elsewhere (clamped to the ROMs) and not solved; the finger's other joints reach its target around
        them (teleop sets the thumb IP from the operator's own IP angle this way). wrist_q: the ORCA wrist angle for
        this call (rad, clamped to its ROM), default self.wrist_q; fingertip targets are in the palm frame, so it
        does not change the finger solution. q_ref, posture_weight: for this call only, the posture the joints are
        pulled towards (default q_start) and the pull's weight (default self.posture_weight). aux: {finger:
        [(point, target (3,), weight), ...]} extra targets along a finger, each adding weight * |p - target|^2 to
        that finger's cost: point = an index into OrcaHand.finger_points, or a pair (a, b) for the vector p_b - p_a
        (a bone; retarget.py aims the thumb's bones along the human's); a NaN target is skipped. The returned error
        is the tip's."""
        targets = np.asarray(targets, dtype=np.float64)
        if targets.shape != (len(FINGERS), 3):
            raise ValueError(f"targets must be (5, 3), got {targets.shape}")
        q_start = hand.NEUTRAL_RAD if q_start is None else np.asarray(q_start, dtype=np.float64)
        lower, upper = self.lower.copy(), self.upper.copy()
        for i, v in (lock or {}).items():
            lower[i] = upper[i] = np.clip(v, self.lower[i], self.upper[i])   # pinned: the solver never moves it
        q = np.clip(np.where(np.isfinite(q_start), q_start, hand.NEUTRAL_RAD), lower, upper)
        q_ref = q.copy() if q_ref is None else np.clip(np.asarray(q_ref, dtype=np.float64), lower, upper)
        weight = self.posture_weight if posture_weight is None else np.broadcast_to(
            np.asarray(posture_weight, dtype=np.float64), (hand.NUM_JOINTS,))
        error = np.full(len(FINGERS), np.nan)
        most = 0
        for i, f in enumerate(FINGERS):
            if not np.all(np.isfinite(targets[i])):
                continue
            idx = self.model.finger_idx[f]
            lo, hi = lower[idx], upper[idx]
            w, r = weight[idx], q_ref[idx]
            ax = [(k, np.asarray(t, dtype=np.float64), float(wk)) for k, t, wk in (aux or {}).get(f, ())
                  if wk > 0 and np.all(np.isfinite(t))]
            qf, err, n = self._solve_finger(f, targets[i], q[idx], lo, hi, w, r, ax)
            for seed in self.seeds if err > self.restart_tol else ():
                qs, es, ns = self._solve_finger(f, targets[i], np.clip(seed[idx], lo, hi), lo, hi, w, r, ax)
                n += ns
                if es < err:
                    qf, err = qs, es
                if err <= self.restart_tol:
                    break
            q[idx] = qf
            error[i] = err
            most = max(most, n)
        i = self.model.joint_index["wrist"]
        q[i] = self.wrist_q if wrist_q is None else np.clip(wrist_q, self.lower[i], self.upper[i])
        return IKResult(q=q, error=error, iters=most)

    def _step(self, J, e, q, lo, hi, q_ref, w):
        """LM step that keeps joints sitting at a limit fixed when the step would push them past it,
        and re-solves the remaining joints (plain clipping would stall there). With posture_weight, also pulls
        towards q_ref (the warm start)."""
        free = np.ones(len(q), dtype=bool)
        for _ in range(len(q)):
            dq = np.zeros(len(q))
            Jf = J[:, free]
            rhs = Jf.T @ e + (w * (q_ref - q))[free]
            dq[free] = np.linalg.solve(Jf.T @ Jf + np.diag(self.damping + w[free]), rhs)
            big = np.max(np.abs(dq))
            if big > self.max_step:
                dq *= self.max_step / big
            pinned = free & (((q <= lo) & (dq < 0)) | ((q >= hi) & (dq > 0)))
            if not pinned.any():
                return dq
            free &= ~pinned
            if not free.any():
                return np.zeros(len(q))
        return dq

    def _solve_finger(self, finger, target, q0, lo, hi, w, q_ref=None, aux=()):
        q = q0.copy()
        q_ref = q0 if q_ref is None else q_ref
        for it in range(1, self.max_iters + 1):
            if aux:
                pts, Jp = self.model.finger_points_jac(finger, q)
                p, J = pts[-1], Jp[-1]
                e = target - p
                es, Js = [e], [J]
                for k, t, wk in aux:
                    a, b = (None, k) if np.isscalar(k) else k
                    es.append(np.sqrt(wk) * (t - pts[b] + (0 if a is None else pts[a])))
                    Js.append(np.sqrt(wk) * (Jp[b] - (0 if a is None else Jp[a])))
                e_all, J_all = np.concatenate(es), np.concatenate(Js)
            else:
                p, J = self.model.finger_fk(finger, q, jacobian=True)
                e = e_all = target - p
                J_all = J
                if np.linalg.norm(e) < self.tol:
                    return q, float(np.linalg.norm(e)), it - 1
            q_new = np.clip(q + self._step(J_all, e_all, q, lo, hi, q_ref, w), lo, hi)
            step = np.max(np.abs(q_new - q))
            q = q_new
            if step < 1e-6:
                break
        p = self.model.finger_fk(finger, q)
        return q, float(np.linalg.norm(target - p)), it
