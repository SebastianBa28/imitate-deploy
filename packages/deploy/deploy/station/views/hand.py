"""Hand card: the ORCA's finger skeletons in the palm frame (+z along the fingers, +x index -> pinky, +y out of the
palm): achieved (hand.q, theme.S1), commanded (hand.cmd, S2) and the policy's target (policy.hand, S3, only in
Preview/Running and < 1 s old), with the old dashboard's readouts, fingertip-error chart and hint. Port of the web
dashboard's Hand card (app.js drawHand).
"""
import math

import numpy as np
import pyqtgraph.opengl as gl
from PySide6.QtGui import QVector3D

from deploy.station import derived, robot_model, theme
from deploy.station.views.base import StationCard
from deploy.station.views.robot3d import (CHART_PERIOD_S, COMMANDED, GRID, MEASURED, POLICY, Label, age_text,
                                          card_body, dots, error_chart, framed, fresh_policy, line, make_view,
                                          update_chart)
from kinematics import hand
from kinematics.orca_kinematics import FINGERS


class HandDock(StationCard):
    TITLE = "Hand"
    GRID = (1, 2, 1, 1)

    def __init__(self, ctx):
        super().__init__(ctx)
        self.add_header_widget(theme.legend([("achieved", theme.S1), ("commanded", theme.S2),
                                             ("policy target", theme.S3)]))
        self.model = robot_model.for_context(ctx)
        # looking at the palm (from +y), fingers up
        self.view = make_view(QVector3D(0.0, 0.0, 0.1), 0.24, 12, 75)
        v = self.view
        grid = gl.GLGridItem(color=GRID, glOptions="translucent")
        grid.setSize(0.2, 0.2)
        grid.setSpacing(0.02, 0.02)
        grid.hide()           # the old view had no floor
        v.addItem(grid)
        for axis, c in zip(np.eye(3), [(0.85, 0.2, 0.2, 1), (0.2, 0.65, 0.2, 1), (0.2, 0.35, 0.85, 1)]):
            v.addItem(line(pos=np.array([np.zeros(3), 0.03 * axis]), color=c, width=2, mode="lines"))
        # drawn back to front: policy, commanded, achieved on top
        self.layers = {}
        for key, col, width in (("policy", POLICY, 2.0), ("cmd", COMMANDED, 2.0), ("q", MEASURED, 3.5)):
            lines = line(color=col, width=width, mode="lines")
            tips = dots(color=col, size=9 if width > 2.5 else 7)
            v.addItem(lines)
            v.addItem(tips)
            self.layers[key] = (lines, tips)
        self.thumb_label = v.add_label(Label(theme.MUTED, "thumb", dx=9, dy=4))

        self.r_err, self.r_jerr, self.r_age = (theme.readout(t) for t in
                                               ("Fingertip error", "Largest joint error", "Last command"))
        self.chart = error_chart("Fingertip error (mean)")
        hint = theme.hint("Palm frame, fingers up. Drag to rotate, double-click to reset.")
        self.setWidget(card_body(framed(v, 480), (self.r_err, self.r_jerr, self.r_age), self.chart, hint))
        self._key = None
        self._chart_t = -math.inf

    def _show(self, key, pose):
        lines, tips = self.layers[key]
        lines.setVisible(pose is not None)
        tips.setVisible(pose is not None)
        if pose is None:
            return
        fingers, tip_pts = pose
        segs = []
        for poly in [self.model.palm_outline(fingers)] + [fingers[f] for f in FINGERS]:
            segs += [p for a, b in zip(poly[:-1], poly[1:]) for p in (a, b)]
        lines.setData(pos=np.array(segs))
        tips.setData(pos=tip_pts)

    def _place_thumb(self, pose):
        """'thumb' level with the thumb tip, just outside the hand on the thumb's side (screen x via the camera), so
        it never sits on the fingers."""
        fingers, tips = pose
        tips = np.asarray(tips, float)
        az = math.radians(self.view.opts["azimuth"])
        right = np.array([-math.sin(az), math.cos(az), 0.0])     # the camera's screen-right in the palm frame
        pts = np.vstack([np.asarray(fingers[f], float) for f in FINGERS]
                        + [np.asarray(self.model.palm_outline(fingers), float), tips])
        x = pts @ right
        thumb_x = tips[0] @ right
        side = "right" if thumb_x >= tips[1:].mean(0) @ right else "left"
        edge = x.max() if side == "right" else x.min()
        self.thumb_label.place(tips[0] + (edge - thumb_x) * right, side=side)

    def refresh(self, now):
        ctx, store = self.ctx, self.ctx.store
        derived.update(ctx, now)
        if now - self._chart_t >= CHART_PERIOD_S:
            self._chart_t = now
            update_chart(self.chart, store, "derived.hand_err", now)
        a_t, a = store.last("hand.q")
        c_t, c = store.last("hand.cmd")
        pol = fresh_policy(ctx, "policy.hand", now)
        key = (a_t, c_t, pol and pol[0], math.floor(now * 4))
        if key == self._key:
            return
        self._key = key

        achieved = self.model.hand_pose(a)
        commanded = self.model.hand_pose(c)
        self._show("policy", self.model.hand_pose(pol[1]) if pol else None)
        self._show("cmd", commanded)
        self._show("q", achieved)
        shown = achieved or commanded
        self.thumb_label.setVisible(shown is not None)
        if shown is not None:
            self._place_thumb(shown)

        if achieved and commanded:
            d = np.linalg.norm(achieved[1] - commanded[1], axis=1)
            self.r_err.set(f"{d.mean() * 1000:.1f} mm (max {d.max() * 1000:.1f})")
        else:
            self.r_err.set("–")
        if a is not None and c is not None:
            e = np.abs(np.asarray(a) - np.asarray(c))
            e = np.where(np.isfinite(e), e, -1)
            i = int(np.argmax(e))
            self.r_jerr.set("–" if e[i] <= 0 else f"{np.degrees(e[i]):.1f}° {hand.JOINT_NAMES[i]}")
        else:
            self.r_jerr.set("–")
        self.r_age.set(age_text(c_t, now))

    def grab_gl(self, path):
        self.view.grabFramebuffer().save(path)
