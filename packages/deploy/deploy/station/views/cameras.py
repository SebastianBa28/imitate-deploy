"""Cameras card: the colour image of every camera in use, side by side, each a 4:3 "figure" with a caption
("<label> colour", fps), and switchable overlays (deploy/station/overlays.py)."""
from collections import deque

import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import QCheckBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from deploy.ros_util import image_to_numpy
from deploy.station import overlays
from deploy.station.imageutil import colorize_depth
from deploy.station import theme
from deploy.station.views.base import StationCard

STALE_S = 1.0          # robot state older than this is not drawn
OBJECTS_STALE_S = 5.0  # object points older than this are not drawn (the tracker refreshes every ~0.8 s)
FPS_WINDOW_S = 2.0
OVERLAY_IDLE_S = 0.2   # without new frames, overlays still refresh this often
ASPECT = 4 / 3         # figure width / height (the old page's img aspect-ratio)
KIND_TEXT = {"color": "colour", "depth": "depth"}


def _rgba(c):
    return tuple(int(x) for x in c)


class _ItemPool:
    """Reusable graphics items of one kind in a ViewBox: take() returns the next one (shown), finish() hides the rest."""

    def __init__(self, vb, make, z=10):
        self.vb, self.make, self.z, self.items, self.used = vb, make, z, [], 0

    def start(self):
        self.used = 0

    def take(self):
        if self.used == len(self.items):
            item = self.make()
            item.setZValue(self.z)
            self.vb.addItem(item)
            self.items.append(item)
        item = self.items[self.used]
        self.used += 1
        item.setVisible(True)
        return item

    def finish(self):
        for item in self.items[self.used:]:
            item.setVisible(False)


class _Figure(QFrame):
    """Rounded SURFACE_2 box that keeps ASPECT: its height follows its width (set on resize: heightForWidth does
    not reach through the page grid in the scroll area)."""

    def __init__(self, child):
        super().__init__()
        self.setObjectName("camFigure")
        self.setStyleSheet(f"QFrame#camFigure {{ background: {theme.SURFACE_2}; border: none; border-radius: 6px; }}")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMinimumWidth(160)
        self.setFixedHeight(int(round(400 / ASPECT)))
        self.child = child          # placed by hand: a layout lags behind setFixedHeight inside resizeEvent
        child.setParent(self)

    def resizeEvent(self, e):  # noqa: N802
        super().resizeEvent(e)
        self.sync()

    def sync(self):
        """Height from width, child to our size. Also called on refresh, in case a resize event was missed."""
        h = int(round(self.width() / ASPECT))
        if h != self.height():
            self.setFixedHeight(h)
        if self.child.size() != self.size():
            self.child.setGeometry(self.rect())


class CameraView(QWidget):
    """One channel (colour or depth) of one camera: image + overlays in a figure, caption underneath."""

    def __init__(self, ctx, cam, label, kind, checks):
        super().__init__()
        self.ctx, self.cam_name, self.kind = ctx, cam, kind
        self.channel = f"{cam}.{kind}"
        self.checks = checks        # overlay name -> QCheckBox (shared by all views, owned by the card)
        self.model = ctx.cams.get(cam)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)

        self.glw = pg.GraphicsLayoutWidget()
        self.glw.setBackground(None)
        self.glw.setStyleSheet("background: transparent; border: none;")
        self.glw.setFrameShape(QFrame.NoFrame)
        self.glw.ci.layout.setContentsMargins(0, 0, 0, 0)
        self.vb = self.glw.addViewBox()
        self.vb.setAspectLocked(True)
        self.vb.invertY(True)
        self.vb.setMenuEnabled(False)
        self.vb.setMouseEnabled(False, False)      # fixed view: no wheel zoom or drag pan (the wheel scrolls the page)
        self.vb.setDefaultPadding(0)
        self.image = pg.ImageItem()
        self.vb.addItem(self.image)
        self.figure = _Figure(self.glw)
        lay.addWidget(self.figure)

        cap = QHBoxLayout()
        cap.setContentsMargins(0, 0, 0, 0)
        name = QLabel(f"{label} {KIND_TEXT[kind]}")
        name.setStyleSheet(f"color: {theme.INK_2}; font-size: 12px;")
        name.setToolTip(f"{cam}: {'/'.join(('', cam, kind, 'image_raw'))}")
        cap.addWidget(name)
        cap.addStretch(1)
        self.status = QLabel()
        cap.addWidget(self.status)
        lay.addLayout(cap)
        self._status_state = None
        self._set_status("no frames", theme.CRITICAL)

        self.scatters = _ItemPool(self.vb, lambda: pg.ScatterPlotItem(pen=None))
        self.curves = _ItemPool(self.vb, lambda: pg.PlotCurveItem(connect="finite"), z=11)
        self.texts = _ItemPool(self.vb, lambda: pg.TextItem(anchor=(0, 1), fill=pg.mkBrush(0, 0, 0, 140)), z=13)
        self.marks = _ItemPool(self.vb, lambda: pg.ScatterPlotItem(), z=12)

        self.shown = None          # seq of the image on screen
        self.img_size = None       # (W, H)
        self._fitted = None        # (img_size, view w, view h) of the last range fit
        self.changes = deque()     # (t, seq) when a new frame was seen
        self.last_overlay = 0.0
        self.errors = {}

    def force(self):
        self.last_overlay = 0.0

    # --- refresh ------------------------------------------------------------------------------------
    def refresh(self, now, data):
        latest = self.ctx.bridge.latest_image(self.channel)
        new_frame = False
        if latest is not None:
            msg, seq = latest
            if not self.changes or self.changes[-1][1] != seq:
                self.changes.append((now, seq))
            if self.shown != seq:
                self._show(msg)
                self.shown = seq
                new_frame = True
        while self.changes and now - self.changes[0][0] > FPS_WINDOW_S:
            self.changes.popleft()
        self.figure.sync()
        self._fit()
        self._status(now, latest)
        if new_frame or now - self.last_overlay >= OVERLAY_IDLE_S:
            self.last_overlay = now
            self._overlays(data)

    def _show(self, msg):
        a = image_to_numpy(msg)
        img = colorize_depth(a) if a.dtype == np.uint16 else a
        if img.ndim == 2:
            img = np.repeat(img[..., None], 3, 2)
        self.image.setImage(img, autoLevels=False, levels=(0, 255))
        size = (img.shape[1], img.shape[0])
        if size != self.img_size:
            self.img_size = size
            self._fit()

    def _fit(self):
        """Whole image in view (again after a resize)."""
        key = (self.img_size, self.vb.width(), self.vb.height())
        if self.img_size and self.vb.width() > 1 and self.vb.height() > 1 and key != self._fitted:
            self._fitted = key
            self.vb.setRange(xRange=(0, self.img_size[0]), yRange=(0, self.img_size[1]), padding=0)

    def _set_status(self, text, color):
        if (text, color) != self._status_state:
            self._status_state = (text, color)
            self.status.setText(text)
            self.status.setStyleSheet(f"color: {color}; font-size: 12px;")

    def _status(self, now, latest):
        if latest is None:
            self._set_status("no frames", theme.CRITICAL)
        elif not self.changes or now - self.changes[-1][0] > STALE_S:
            self._set_status("no new frames", theme.CRITICAL)
        else:
            (t0, s0), (t1, s1) = self.changes[0], self.changes[-1]
            fps = (s1 - s0) / (t1 - t0) if t1 > t0 else 0.0
            w, h = self.img_size or (0, 0)
            self._set_status(f"{w}\u00d7{h} \u00b7 {fps:.1f} fps", theme.MUTED)

    def _overlays(self, data):
        for pool in (self.scatters, self.curves, self.texts, self.marks):
            pool.start()
        if self.model is not None:
            enabled = {n: cb.isChecked() for n, cb in self.checks.items()}
            # overlays work in the camera model's pixels; scale if the image has another size (+0.5: pixel centres)
            sx, sy = ((self.img_size[0] / self.model.size[0], self.img_size[1] / self.model.size[1])
                      if self.img_size else (1.0, 1.0))
            to_view = lambda uv: (np.asarray(uv, np.float64).reshape(-1, 2) + 0.5) * (sx, sy)  # noqa: E731
            for name, prims in overlays.render(self.model, data, enabled).items():
                if isinstance(prims, Exception):
                    self._error(name, prims)
                    continue
                self.errors.pop(name, None)
                for p in prims:
                    self._draw(p, to_view)
        for pool in (self.scatters, self.curves, self.texts, self.marks):
            pool.finish()

    def _error(self, name, e):
        if str(e) != self.errors.get(name):
            self.errors[name] = str(e)
            self.ctx.events.add("warn", "station", f"{self.channel} overlay {name!r} failed: {e}")
            self.checks[name].setToolTip(f"failed: {e}")

    def _draw(self, p, to_view):
        if isinstance(p, overlays.Points):
            uv = to_view(p.uv)
            ok = np.isfinite(uv).all(1)
            colors = np.asarray(p.color)
            if colors.ndim == 1:
                groups = [(colors, ok)]
            else:   # one scatter per distinct colour (per-point brushes are slow)
                colors = colors.reshape(-1, colors.shape[-1])
                uniq, inv = np.unique(colors, axis=0, return_inverse=True)
                groups = [(u, ok & (inv.reshape(-1) == i)) for i, u in enumerate(uniq)]
            for color, m in groups:
                if m.any():
                    self.scatters.take().setData(pos=uv[m], size=p.size, symbol=p.symbol,
                                                 brush=pg.mkBrush(*_rgba(color)), pen=None)
        elif isinstance(p, overlays.Polyline):
            uv = to_view(p.uv)
            if np.isfinite(uv).all(1).sum() >= 2:
                self.curves.take().setData(uv[:, 0], uv[:, 1], pen=pg.mkPen(_rgba(p.color), width=p.width))
        elif isinstance(p, overlays.Marker):
            uv = to_view(p.uv)[0]
            if not np.isfinite(uv).all():
                return
            c = _rgba(p.color)
            self.marks.take().setData(pos=[uv], size=p.size, symbol=p.symbol, pen=pg.mkPen(c, width=2),
                                      brush=pg.mkBrush(*c[:3], 60))
            if p.text:
                t = self.texts.take()
                t.setText(p.text, color=c)
                t.setPos(uv[0] + p.size / 4, uv[1] - p.size / 4)


class CamerasDock(StationCard):
    TITLE = "Cameras"
    MIN_PERIOD_S = 1 / 30

    def __init__(self, ctx):
        super().__init__(ctx)
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)

        # overlay switches, shared by every image
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(14)
        self.checks = {}
        has_model = bool(ctx.cams)
        for name, ov in overlays.OVERLAYS.items():
            cb = QCheckBox(name)
            cb.setStyleSheet(f"QCheckBox {{ color: {theme.INK_2}; font-size: 12px; }}"
                             f"QCheckBox:disabled {{ color: {theme.AXIS}; }}")
            cb.setChecked(ov.default and has_model)
            cb.setEnabled(has_model)
            cb.setToolTip(ov.tooltip)
            cb.toggled.connect(lambda *_: self._force())
            row.addWidget(cb)
            self.checks[name] = cb
        row.addStretch(1)
        lay.addLayout(row)
        uncal = [ctx.labels.get(c, c) for c in ctx.cameras if c not in ctx.cams]
        if not has_model:
            lay.addWidget(theme.hint("No camera calibration loaded: overlays off."))
        elif uncal:
            lay.addWidget(theme.hint(f"No calibration for {', '.join(uncal)}: no overlays there."))

        self.grid = QGridLayout()
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(10)
        self.grid.setVerticalSpacing(10)
        lay.addLayout(self.grid)
        lay.addStretch(1)

        self.views = {}    # cam -> CameraView (colour), one row, side by side
        for i, cam in enumerate(ctx.cameras):
            v = CameraView(ctx, cam, ctx.labels.get(cam, cam), "color", self.checks)
            self.views[cam] = v
            self.grid.addWidget(v, 0, i)
            self.grid.setColumnStretch(i, 1)
        if not self.views:
            lay.insertWidget(0, theme.hint("No cameras in use (cameras.use)."))
        self.setWidget(w)

    def _force(self):
        for v in self.views.values():
            v.force()

    def overlay_data(self, now):
        ctx = self.ctx

        def fresh(key):
            t, v = ctx.store.last(key)
            return v if t is not None and now - t <= STALE_S else None
        objects = ctx.bridge.latest_objects()
        if objects is not None and now - objects[0] > OBJECTS_STALE_S:
            objects = None
        return {"objects": objects, "prompts": ctx.prompts,
                "arm_pos": fresh("arm.pos"), "arm_quat": fresh("arm.quat"), "hand_q": fresh("hand.q"),
                "policy_arm": fresh("policy.arm"), "policy_status": ctx.policy_status(),
                "robot_hand": ctx.robot_hand, "now": now, "policy_debug": self._policy_debug(now)}

    def _policy_debug(self, now):
        d = self.ctx.bridge.latest_policy_debug()
        return None if d is None or now - d[0] > STALE_S else d[1]

    def refresh(self, now):
        if not self.views:
            return
        data = self.overlay_data(now) if self.ctx.cams else {}
        for v in self.views.values():
            v.refresh(now, data)
