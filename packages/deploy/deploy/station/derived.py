"""Tracking errors and arm lag computed from the station's series (numpy only: no ROS, no Qt).

Ports of the web dashboard's updateDerived / armLag (web/app.js). Derived.update() is incremental: each call
handles only the measurements that arrived since the previous one, so it is cheap at the GUI rate. It writes:
    derived.arm_err   |arm.cmd - arm.pos| (m), one sample per arm.pos measurement, against the command in force
                      at that moment (the newest arm.cmd at or before it)
    derived.hand_err  mean fingertip distance (m, palm frame) between hand.q and the hand.cmd in force, one sample
                      per hand.q measurement
The GUI panels share one Derived per context: derived.for_context(ctx).update(now).
"""
import math

import numpy as np

LAG_SEARCH_S = 3.0      # how far back arm_lag looks for the command matching the arm's position
LAG_MIN_MOVE_M = 0.003  # commands that moved less than this over the window: nothing to lag behind
LAG_MATCH_M = 0.003     # nearest command further than this: behind by more than the window, or off path
FIRST_BACKLOG_S = 10.0  # the first update only looks this far back


class _Follower:
    """The command in force for a stream of measurements: new commands are read incrementally."""

    def __init__(self, name):
        self.name = name
        self.cursor = -math.inf     # newest command time read
        self.t = np.empty(0)
        self.v = None

    def read(self, store, t_first):
        """Load the commands newer than the cursor, keeping the last one at or before t_first."""
        t, v = store.window(self.name, self.cursor if math.isfinite(self.cursor) else -math.inf)
        if len(t):
            t, v = t[t > self.cursor], v[t > self.cursor]
        if len(t):
            self.cursor = t[-1]
            if self.v is None:
                self.t, self.v = t, v
            else:
                self.t, self.v = np.concatenate([self.t, t]), np.vstack([self.v, v])
        if self.v is not None and len(self.t) > 1:   # drop commands superseded before t_first
            keep = max(0, int(np.searchsorted(self.t, t_first, side="right")) - 1)
            self.t, self.v = self.t[keep:], self.v[keep:]

    def at(self, ts):
        """(index into self.t/self.v, or -1 where no command was in force yet) for each time in ts."""
        if self.v is None:
            return np.full(len(ts), -1)
        return np.searchsorted(self.t, ts, side="right") - 1


class Derived:
    def __init__(self, store, model):
        """store: SeriesStore; model: robot_model.RobotModel (for the fingertip FK)."""
        self.store, self.model = store, model
        self.cursor = {"arm": None, "hand": None}
        self.cmd = {"arm": _Follower("arm.cmd"), "hand": _Follower("hand.cmd")}
        self._cmd_tips = {}   # hand.cmd time -> (5, 3) tips (FK once per command)
        for name, label in (("derived.arm_err", "cmd − measured"), ("derived.hand_err", "fingertip error")):
            if store.get(name) is None:
                store.define(name, 1, [label], "m")

    def _new(self, key, name, now):
        cur = self.cursor[key]
        t, v = self.store.window(name, (now - FIRST_BACKLOG_S) if cur is None else cur)
        if len(t) and cur is not None:
            t, v = t[t > cur], v[t > cur]
        return t, v

    def update(self, now):
        # arm: distance to the command in force at each new measurement
        t, v = self._new("arm", "arm.pos", now)
        if len(t):
            self.cursor["arm"] = t[-1]
            f = self.cmd["arm"]
            f.read(self.store, t[0])
            idx = f.at(t)
            ok = idx >= 0
            if ok.any():
                d = np.linalg.norm(f.v[idx[ok]] - v[ok], axis=1)
                for ti, di in zip(t[ok], d):
                    if np.isfinite(di):
                        self.store.add("derived.arm_err", ti, [di])

        # hand: mean fingertip distance, achieved vs the command in force
        t, v = self._new("hand", "hand.q", now)
        if len(t):
            self.cursor["hand"] = t[-1]
            f = self.cmd["hand"]
            f.read(self.store, t[0])
            idx = f.at(t)
            ok = idx >= 0
            if ok.any():
                tips = self.model.fingertips(v[ok])                       # (n, 5, 3)
                cmd_tips = np.stack([self._tips_of(f, i) for i in idx[ok]])
                err = np.linalg.norm(tips - cmd_tips, axis=2).mean(axis=1)
                for ti, e in zip(t[ok], err):
                    if np.isfinite(e):
                        self.store.add("derived.hand_err", ti, [e])

    def _tips_of(self, follower, i):
        key = follower.t[i]
        tips = self._cmd_tips.get(key)
        if tips is None:
            if len(self._cmd_tips) > 64:
                self._cmd_tips.clear()
            tips = self._cmd_tips[key] = self.model.fingertips(follower.v[i])[0]
        return tips


def arm_lag(store, measured, t_now):
    """How long ago the commanded position was where the arm is now (app.js armLag).
    Returns None when there is no command or the commands are not moving (settled), math.inf when the nearest
    command in the last LAG_SEARCH_S is further than LAG_MATCH_M (behind by more than that, or off the path),
    else the lag in seconds."""
    if measured is None or not np.all(np.isfinite(measured)):
        return None
    t, v = store.window("arm.cmd", t_now - LAG_SEARCH_S)
    ok = np.all(np.isfinite(v), axis=1) if len(t) else np.zeros(0, bool)
    t, v = t[ok], v[ok]
    if not len(t):
        return None
    moved = np.linalg.norm(np.diff(v, axis=0), axis=1).sum() if len(v) > 1 else 0.0
    d = np.linalg.norm(v - np.asarray(measured), axis=1)
    # newest-first scan in the JS keeps the first (newest) of equal minima
    i = len(d) - 1 - int(np.argmin(d[::-1]))
    if moved < LAG_MIN_MOVE_M:
        return None
    if d[i] > LAG_MATCH_M:
        return math.inf
    return max(0.0, t_now - t[i])


def for_context(ctx):
    """The context's shared Derived (created on first use, with its own RobotModel)."""
    d = getattr(ctx, "_derived", None)
    if d is None:
        from deploy.station import robot_model
        d = ctx._derived = Derived(ctx.store, robot_model.for_context(ctx))
        d._last = -math.inf
    return d


def update(ctx, now, min_period_s=1 / 30):
    """Update the shared Derived at most every min_period_s (both robot panels and the metrics panel may call it)."""
    d = for_context(ctx)
    if now - d._last >= min_period_s:
        d._last = now
        d.update(now)
    return d
