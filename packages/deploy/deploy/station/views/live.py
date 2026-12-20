"""Live values: a few numbers shown as they arrive (no plots), under the Arm and Hand cards.

    Wrist error     |commanded - measured| wrist keypoint (mm): RobotHand.keypoints at the arm command + hand command
                    vs at the measured flange pose + hand joints (so both the flange and the ORCA wrist joint count)
    Fit <object>    tracker pose fit per object (metric.tracker.fit.<prompt>), red below vision.fp.fit_min
    Tracker latency metric.tracker.lag (s, shown in ms): frame time to published points
    Grasp           policy grasp probability (metric.policy.grasp_p) + the hand's grasp mode, from grasp_on and grip
                    as PointTrackPolicy._grasp_state: open | closing | closed | opening
A value older than STALE_S shows "–".
"""
import numpy as np
from PySide6.QtWidgets import QGridLayout, QWidget

from deploy.station import theme
from deploy.station.views.base import StationCard

STALE_S = 2.0
LABEL_STYLE = "font-size: 16px;"
VALUE_STYLE = "font-size: 36px; font-weight: 600;"
WRIST = 5          # kinematics.hand_points.KEYPOINT_NAMES index of "wrist"


def grasp_mode(on, grip):
    if on is None or grip is None:
        return None
    if on >= 0.5:
        return "closed" if grip >= 1.0 else "closing"
    return "open" if grip <= 0.0 else "opening"


class LiveValuesDock(StationCard):
    TITLE = "Live values"
    MIN_PERIOD_S = 0.1

    def __init__(self, ctx):
        super().__init__(ctx)
        vc = ctx.conf.get("vision") or {}
        fc = vc.get("fp") or {}
        self.fit_min = float(fc.get("fit_min", 0.5))
        self.objects = self._labels()
        self.r_wrist = theme.readout("Wrist error")
        self.r_fit = [theme.readout(f"{label} fit") for _, label in self.objects]
        self.r_lag = theme.readout("Tracker latency")
        self.r_grasp = theme.readout("Grasp confidence")
        self.r_mode = theme.readout("Grasp mode")
        items = [self.r_wrist, *self.r_fit, self.r_lag, self.r_grasp, self.r_mode]
        for r in items:
            r.label.setStyleSheet(LABEL_STYLE)
            r.value.setStyleSheet(VALUE_STYLE)
            r.layout().setSpacing(4)
        body = QWidget()
        grid = QGridLayout(body)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(32)
        grid.setVerticalSpacing(24)
        cols = 3
        for i, r in enumerate(items):
            grid.addWidget(r, i // cols, i % cols)
        for c in range(cols):
            grid.setColumnStretch(c, 1)
        grid.setRowStretch((len(items) + cols - 1) // cols, 1)
        self.setWidget(body)

    def _labels(self):
        """(prompt, label) per object: the meshes' names (cube, tray) when known, else the prompts."""
        names = self.ctx.object_names
        return [(p, (names[i] if i < len(names) else p).capitalize()) for i, p in enumerate(self.ctx.prompts)]

    def _metric(self, name, now):
        t, v = self.ctx.store.last(name)
        if t is None or now - t > STALE_S:
            return None
        x = float(np.asarray(v).reshape(-1)[0])
        return x if np.isfinite(x) else None

    def _wrist_err_mm(self, now):
        store = self.ctx.store
        series = [store.last(n) for n in ("arm.cmd", "arm.cmd_quat", "hand.cmd", "arm.pos", "arm.quat", "hand.q")]
        if any(t is None or now - t > STALE_S for t, _ in series):
            return None
        (_, cp), (_, cq), (_, ch), (_, mp), (_, mq), (_, mh) = series
        rh = self.ctx.robot_hand
        try:
            w_cmd = rh.keypoints(cp, cq, ch, human=False)[WRIST]
            w_meas = rh.keypoints(mp, mq, mh, human=False)[WRIST]
        except Exception:  # noqa: BLE001  (a NaN joint or a bad quaternion: nothing to show)
            return None
        d = float(np.linalg.norm(np.asarray(w_cmd) - np.asarray(w_meas)) * 1e3)
        return d if np.isfinite(d) else None

    @staticmethod
    def _set(r, text, color=None):
        r.set(text)
        style = VALUE_STYLE + (f" color: {color};" if color else "")
        if r.value.styleSheet() != style:
            r.value.setStyleSheet(style)

    def refresh(self, now):
        objs = self._labels()                     # a profile switch changes the objects (same count: two)
        if objs != self.objects and len(objs) == len(self.r_fit):
            self.objects = objs
            for (_, label), r in zip(objs, self.r_fit):
                r.label.setText(f"{label} fit")
        w = self._wrist_err_mm(now)
        self._set(self.r_wrist, "–" if w is None else f"{w:.1f} mm")
        for (prompt, _), r in zip(self.objects, self.r_fit):
            f = self._metric(f"metric.tracker.fit.{prompt}", now)
            self._set(r, "–" if f is None else f"{f:.2f}",
                      None if f is None else (theme.CRITICAL if f < self.fit_min else theme.GOOD))
        lag = self._metric("metric.tracker.lag", now)
        self._set(self.r_lag, "–" if lag is None else f"{lag * 1e3:.0f} ms")
        p = self._metric("metric.policy.grasp_p", now)
        self._set(self.r_grasp, "–" if p is None else f"{p:.2f}")
        mode = grasp_mode(self._metric("metric.policy.grasp_on", now), self._metric("metric.policy.grip", now))
        self._set(self.r_mode, mode or "–")
