"""Turning predicted keypoint chunks into one target per tick (no torch, no ROS).

A chunk predicted at time t0 holds positions for t0 + dt, t0 + 2 dt, ... (absolute keypoints, so chunks from
different ticks can be averaged point by point). TemporalEnsembler blends every chunk younger than window_s at
the query time (linear interpolation inside each chunk), weight exp(-k * age / dt): k > 0 favours newer chunks,
k = 0 is a plain mean, k < 0 favours older ones (ACT's choice, smoother but laggier).
A chunk added with scale s is played s times slower (each step lasts dt * s); window_s, k and ramp_s then count in
the plan's own time (training-data seconds / steps), i.e. window_s * s real seconds, age in steps of dt * s.
"""
from collections import deque

import numpy as np


class TemporalEnsembler:
    def __init__(self, window_s=1.0, k=0.5, ramp_s=0.0):
        self.window_s, self.k, self.ramp_s = float(window_s), float(k), float(ramp_s)
        self.chunks = deque()

    def reset(self):
        self.chunks.clear()

    def add(self, t0, chunk, dt, start=None, scale=1.0):
        """chunk (T, K, 3) predicted at time t0 for t0 + dt * scale * (1..T). start (K, 3): the keypoints at t0 (step
        0): queries between t0 and the first step interpolate from it instead of returning the first step.
        scale > 1 stretches the plan in time (played that many times slower); window_s, k and ramp_s are in plan
        time, so they stretch with it."""
        c = np.asarray(chunk, dtype=np.float64)
        s0 = None if start is None else np.asarray(start, dtype=np.float64)
        self.chunks.append((float(t0), float(dt) * float(scale), c, s0, float(scale)))
        window = self.window_s * float(scale)
        while self.chunks and self.chunks[-1][0] - self.chunks[0][0] > window:
            self.chunks.popleft()

    @staticmethod
    def _at(t0, dt, chunk, tau, start=None):
        """Position at time tau inside one chunk, None past its end. Before its first step: interpolated from start
        (the keypoints at t0) when given, else clamped to the first step."""
        x = (tau - t0) / dt - 1.0                    # fractional index into chunk
        T = len(chunk)
        if x > T - 1:
            return None
        if x <= 0:
            if start is None or x == 0:
                return chunk[0]
            f = min(1.0, -x)                         # 1 at t0 (or before) -> start, 0 at the first step
            return f * start + (1 - f) * chunk[0]
        i = int(np.floor(x))
        f = x - i
        return chunk[i] if f == 0 else (1 - f) * chunk[i] + f * chunk[min(i + 1, T - 1)]

    def query(self, tau, now=None):
        """Blended (K, 3) target for time tau, or None with no chunk covering tau. now: the current time, for the
        fade-in (ramp_s > 0: a chunk's weight is also scaled by (now - t0 + dt) / ramp_s, capped at 1, so a new chunk
        takes over over ramp_s instead of at once); without it chunks enter at full weight. dt, ramp_s: plan time."""
        if not self.chunks:
            return None
        t_new = self.chunks[-1][0]
        acc, wsum = None, 0.0
        for t0, dt, chunk, start, scale in self.chunks:
            p = self._at(t0, dt, chunk, tau, start)
            if p is None:
                continue
            w = np.exp(-self.k * (t_new - t0) / dt)          # age in plan steps
            if self.ramp_s > 0 and now is not None:
                w *= min(1.0, max(now - t0 + dt, 0.0) / (self.ramp_s * scale))
            acc = w * p if acc is None else acc + w * p
            wsum += w
        return None if acc is None else acc / wsum

    def spread(self, tau):
        """Largest distance (m) between the chunks' predictions for tau: how much consecutive ticks disagree."""
        pts = [p for t0, dt, c, s0, _ in self.chunks if (p := self._at(t0, dt, c, tau, s0)) is not None]
        if len(pts) < 2:
            return 0.0
        P = np.stack(pts)
        return float(np.max(np.linalg.norm(P - P.mean(0), axis=-1)))


class ChunkPlayer:
    """Plays predicted plans step by step (deploy_fingertip_policies.md section 5: `chunk:5,5,3`, the closed-loop
    tests' executor; the reference palm_track.py was not available, so this is a reading of its description).

    One step per policy tick. A plan (T, K, 3) predicted at a tick holds the targets for the next T ticks.
    - execute: a new plan every `execute` ticks (the first at once).
    - anchor: the plan is shifted so its first step starts at the current keypoints, the shift fading out
      linearly over its first `anchor` steps (0 = no anchoring).
    - cross: a new plan is blended in over `cross` ticks (weight 1/(cross+1) .. 1) against the previous plan at
      the same time; 0 = it replaces the previous one at once.
    need_plan() says when act() must predict; add() hands the plan over; step() gives this tick's target."""

    def __init__(self, execute=5, anchor=5, cross=3):
        self.execute, self.anchor, self.cross = int(execute), int(anchor), int(cross)
        if self.execute < 1:
            raise ValueError("chunk.execute must be >= 1")
        self.reset()

    def reset(self):
        self.plan = self.prev = None        # (plan (T,K,3), steps played)
        self.since = 0                      # ticks since the current plan came in

    def need_plan(self):
        return self.plan is None or self.since >= self.execute

    def _anchored(self, plan, now):
        plan = np.asarray(plan, dtype=np.float64).copy()
        if self.anchor > 0 and now is not None:
            off = np.asarray(now, dtype=np.float64) - plan[0]
            n = min(self.anchor, len(plan))
            w = 1.0 - np.arange(n) / self.anchor              # 1 at step 0 -> 1/anchor
            plan[:n] += w[:, None, None] * off[None]
        return plan

    def add(self, plan, now=None):
        """A new plan (T, K, 3) for the next T ticks; now (K, 3) = the current keypoints (for anchoring)."""
        self.prev = self.plan if self.cross > 0 else None
        self.plan = [self._anchored(plan, now), 0]
        self.since = 0

    @staticmethod
    def _take(entry):
        plan, i = entry
        return plan[min(i, len(plan) - 1)]

    def step(self):
        """This tick's (K, 3) target; advances the plans by one step."""
        if self.plan is None:
            return None
        tgt = self._take(self.plan)
        if self.prev is not None and self.since < self.cross:
            w = (self.since + 1) / (self.cross + 1)
            tgt = w * tgt + (1 - w) * self._take(self.prev)
            self.prev[1] += 1
        else:
            self.prev = None
        self.plan[1] += 1
        self.since += 1
        return tgt

    def remaining(self):
        """The current plan from this tick on (for drawing)."""
        if self.plan is None:
            return None
        plan, i = self.plan
        return plan[min(i, len(plan) - 1):]
