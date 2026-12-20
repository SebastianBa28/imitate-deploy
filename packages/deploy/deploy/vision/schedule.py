"""Which camera frames the tracker processes: a fixed tick rate, the same ticks for every camera (no ROS, no torch).

The tracker must see frames at a steady rate (vision.tracker.fps, 10 = the training data's), but a CoTracker window
call blocks the worker for ~0.35-0.55 s per camera. Taking "the newest frame" after such a call skipped the frames
in between (the live tracker ran at 5-6.5 Hz instead of 10). Instead, every camera's frames are kept for a short
history; ticks are scheduled at t0 + k * period, and each tick picks, for every camera, the first frame at or after
its time. After a long call the worker works through the missed ticks (each costs ~2 ms between window calls).

If the worker falls further behind than max_lag_s (the GPU can't keep up on average: e.g. two cameras whose window
calls together take longer than 8 ticks), the oldest ticks are dropped, which bounds the latency.

All cameras get the same ticks (lockstep: their CoTracker windows commit on the same tick and fuse). A camera with
no new frame for stall_s is left out until it sends again, so it can't stall the others.
"""
import threading
from collections import deque


class TickScheduler:
    def __init__(self, cams, period, max_lag_s=0.6, stall_s=1.0, tol_s=0.017, history_s=None):
        """cams: camera names. period: s between ticks. tol_s: a frame up to this much before a tick's time counts
        for it (half a 30 Hz frame: the nearest frame, not always the next one)."""
        self.cams, self.period = list(cams), float(period)
        self.max_lag_s, self.stall_s, self.tol_s = float(max_lag_s), float(stall_s), float(tol_s)
        self.history_s = float(history_s if history_s is not None else max_lag_s + 0.5)
        self.lock = threading.Lock()
        self.hist = {c: deque() for c in self.cams}     # (t, item), increasing t
        self.t_next = None
        self.last = {c: float("-inf") for c in self.cams}     # time of the frame used last, per camera
        self.newest = {c: float("-inf") for c in self.cams}   # time of the newest frame received, per camera
        self.dropped = 0
        self.tracking = list(self.cams)

    def add(self, cam, t, item):
        """A new frame of `cam` (capture time t, s). Thread-safe."""
        with self.lock:
            if t <= self.newest[cam]:
                return
            self.newest[cam] = t
            h = self.hist[cam]
            h.append((t, item))
            while h and h[0][0] < t - self.history_s:
                h.popleft()

    def start(self, t0):
        """Tracking started on frames captured at t0 ({cam: t}, only the cameras that track): the first tick is one
        period after the newest. Ticks then wait for exactly these cameras (unless one stalls)."""
        with self.lock:
            self.tracking = [c for c in self.cams if c in t0]
            for c in self.cams:
                self.last[c] = t0.get(c, float("-inf"))
            self.t_next = max(t0.values()) + self.period
            self.dropped = 0

    def stop(self):
        with self.lock:
            self.t_next = None

    def next(self, now):
        """The next tick if every active camera has a frame for it, else None (wait).
        Returns (t_tick, {cam: (t, item)}, info) with info = {"dropped": ticks dropped so far (total),
        "lag": newest frame - this tick's frame, s (max over cameras), "stalled": [cams left out]}."""
        with self.lock:
            if self.t_next is None:
                return None
            active = [c for c in self.tracking if now - self.newest[c] < self.stall_s]
            if not active:
                return None
            stalled = [c for c in self.tracking if c not in active]
            newest = min(self.newest[c] for c in active)
            behind = newest - self.t_next - self.max_lag_s
            if behind > 0:                                    # too far behind: drop the oldest ticks
                k = int(behind // self.period) + 1
                self.t_next += k * self.period
                self.dropped += k
            picks = {}
            for c in active:
                f = next(((t, it) for t, it in self.hist[c]
                          if t >= self.t_next - self.tol_s and t > self.last[c]), None)
                if f is None:
                    return None                               # this camera's frame for the tick isn't here yet
                picks[c] = f
            t_tick = self.t_next
            self.t_next += self.period
            for c, (t, _) in picks.items():
                self.last[c] = t
                h = self.hist[c]
                while h and h[0][0] <= t:                     # never needed again
                    h.popleft()
            lag = max(self.newest[c] - picks[c][0] for c in active)
            return t_tick, picks, {"dropped": self.dropped, "lag": lag, "stalled": stalled}
