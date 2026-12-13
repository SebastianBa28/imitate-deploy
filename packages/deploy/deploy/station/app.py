"""The robot station's native GUI (PySide6 + pyqtgraph): one window, docked panels, ROS on a background thread.

    python -m deploy.station.app          # robot.launch.py starts it (station:=false skips it)
    python -m deploy.station.app --screenshot /tmp/x.png --after 8     # tests: save the window after 8 s, quit

ROS: one StationBridge node ("station": policy_node excludes it from its arm-controller check) on a
SingleThreadedExecutor in a background thread (rclpy's MultiThreadedExecutor dropped camera frames to 1-8 Hz).
It fills thread-safe buffers; a QTimer at station.gui_hz refreshes the visible panels from them on the GUI thread.
Commands go through StationContext.run_command (worker threads). Esc anywhere = E-stop (policy stop + hand estop).
Panels: deploy/station/views/*, each a StationCard (views/base.py) on the page grid, listed in CARDS; look: theme.py.
Closing the window stops only this process, never the robot nodes.
"""
import argparse
import importlib
import signal
import sys
import threading
import traceback

import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.signals import SignalHandlerOptions

import pyqtgraph as pg
from PySide6.QtCore import QEvent, QSettings, Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QGridLayout, QHBoxLayout, QLabel, QMainWindow, QPushButton, QScrollArea,
                               QSizePolicy, QVBoxLayout, QWidget)

from deploy import config as cfg
from deploy.components import camera_names
from deploy.station import derived
from deploy.station.bridge import EventLog, StationBridge
from deploy.station.buffers import SeriesStore
from deploy.station.context import StationContext
from deploy.station.monitor import HealthBoard
from deploy.station import theme
from deploy.station.views.base import StationCard
from kinematics import contract

# panels: "module:Class" -> (row, col, rowspan, colspan) on the page grid, the old web dashboard's areas:
#   "policy camera camera" / "health arm hand" / "health live live" (the Metrics card was removed 2026-12-12). (The Events card was removed 2026-12-12:
#   ctx.events still collects policy/tracker/arm messages and panel failures, it just isn't shown.)
# A module that doesn't exist yet or fails to import shows a placeholder card.
CARDS = {
    "deploy.station.views.controls:ControlDock": (0, 0, 1, 1),
    "deploy.station.views.cameras:CamerasDock": (0, 1, 1, 2),     # both feeds side by side
    "deploy.station.views.controls:HealthDock": (1, 0, 2, 1),     # beside arm | hand and the live values
    "deploy.station.views.robot3d:Robot3DDock": (1, 1, 1, 1),     # arm | hand under the cameras, own height
    "deploy.station.views.hand:HandDock": (1, 2, 1, 1),
    "deploy.station.views.live:LiveValuesDock": (2, 1, 1, 2),     # under arm | hand: takes the health card's extra
    "deploy.station.views.coach:CoachDock": (3, 0, 1, 3),         # VLM coach (config/vlm_coach.yaml), full width
}


def expected_hz(conf):
    """station.expected_hz without the topics of cameras that are not in use."""
    unused = [c for c in contract.CAMERAS if c not in camera_names(conf)]
    return {t: hz for t, hz in conf["station"]["expected_hz"].items() if not any(t.startswith(f"/{c}/") for c in unused)}


class Placeholder(StationCard):
    def __init__(self, ctx, title, why):
        self.TITLE = title
        super().__init__(ctx)
        label = QLabel(why)
        label.setAlignment(Qt.AlignCenter)
        label.setStyleSheet(f"color: {theme.MUTED}")
        self.setWidget(label)


def make_dock(spec, ctx):
    module, cls = spec.split(":")
    title = cls.removesuffix("Dock")
    try:
        return getattr(importlib.import_module(module), cls)(ctx)
    except ModuleNotFoundError as e:
        if e.name != module:
            traceback.print_exc()
        return Placeholder(ctx, title, f"{title}: not built yet ({module})" if e.name == module else f"{title}: {e}")
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        ctx.events.add("error", "station", f"{title} panel failed: {e}")
        return Placeholder(ctx, title, f"{title} failed: {e}")


class MainWindow(QMainWindow):
    def __init__(self, ctx, hidden=False, size=None):
        """hidden: render without showing the window (tests: --screenshot); also ignores the saved layout."""
        super().__init__()
        self.ctx, self.hidden = ctx, hidden
        if hidden:
            self.setAttribute(Qt.WA_DontShowOnScreen, True)
        self.setWindowTitle(f"imitate_aria station · ROS domain {ctx.domain}"
                            + ("  ·  ROBOT LIVE (domain 7)" if ctx.domain == "7" else ""))

        # header (fixed, always visible), like the old page's top bar: brand, pills, E-STOP; banner row below
        top = QWidget()
        tl = QVBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.setSpacing(0)
        head = QWidget()
        head.setObjectName("header")
        head.setAttribute(Qt.WA_StyledBackground, True)
        hl = QHBoxLayout(head)
        hl.setContentsMargins(16, 10, 16, 10)
        hl.setSpacing(16)
        brand = QVBoxLayout()
        brand.setSpacing(0)
        name = QLabel("imitate_aria station")
        name.setObjectName("brand")
        sub = QLabel(f"{ctx.conf['policy']['plugin']} @ {ctx.conf['policy']['hz']} Hz")
        sub.setObjectName("brandSub")
        sub.setFont(theme.mono_font(12))
        brand.addWidget(name)
        brand.addWidget(sub)
        hl.addLayout(brand)
        self.pill_conn, self.pill_policy = theme.pill("Connected"), theme.pill("Policy: –")
        self.pill_arm = theme.pill("Arm: no state")   # the Franka's robot mode (franka_msgs/FrankaState)
        pills = QHBoxLayout()
        pills.setSpacing(8)
        for p in (self.pill_conn, self.pill_policy, self.pill_arm):
            pills.addWidget(p, 0, Qt.AlignVCenter)
        hl.addLayout(pills)
        hl.addStretch(1)
        stop = QPushButton()
        stop.setObjectName("estop")
        stop.setToolTip("Stop the policy and e-stop the hand (Esc, anywhere in the window)")
        sl = QHBoxLayout(stop)
        sl.setContentsMargins(22, 0, 16, 2)
        sl.setSpacing(10)
        for text, obj in (("E-STOP", "estopText"), ("Esc", "kbd")):
            lab = QLabel(text)
            lab.setObjectName(obj)
            lab.setAttribute(Qt.WA_TransparentForMouseEvents, True)
            sl.addWidget(lab, 0, Qt.AlignVCenter)
        stop.setMinimumSize(150, 46)
        stop.setCursor(Qt.PointingHandCursor)
        stop.clicked.connect(self.estop)
        hl.addWidget(stop)
        tl.addWidget(head)
        self.banner = QLabel("")
        self.banner.setObjectName("banner")
        self.banner.setAlignment(Qt.AlignCenter)
        self.banner.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.banner.setMinimumHeight(28)
        self.banner.hide()
        tl.addWidget(self.banner)

        # page: the cards on a grid in a scroll area
        page = QWidget()
        page.setObjectName("page")
        grid = QGridLayout(page)
        grid.setContentsMargins(16, 12, 16, 24)          # style.css .grid: padding 12px 16px 24px, gap 12px
        grid.setSpacing(12)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(2, 1)
        grid.setRowStretch(max(p[0] + p[2] for p in CARDS.values()), 1)   # spare height below the last card
        grid.setRowStretch(2, 1)       # the health card's extra height goes to the live values row, not arm | hand
        self.docks, self._side = [], []
        for spec, pos in CARDS.items():
            d = make_dock(spec, ctx)
            if pos[3] == 1 and pos[1] in self.SIDE_W:
                self._side.append((d, pos[1]))
            if pos[0] == 1 and pos[1] in (1, 2):   # arm | hand: their own height, not the health card's
                d.setSizePolicy(d.sizePolicy().horizontalPolicy(), QSizePolicy.Maximum)
                grid.addWidget(d, *pos, alignment=Qt.AlignTop)
            else:
                grid.addWidget(d, *pos)
            self.docks.append(d)
        page.installEventFilter(self)
        self.page_grid = grid
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setWidget(page)
        tl.addWidget(scroll, 1)
        self.setCentralWidget(top)

        QShortcut(QKeySequence(Qt.Key_Escape), self, self.estop, context=Qt.ApplicationShortcut)
        self.settings = QSettings("imitate_aria", "station")
        if size:
            self.resize(*size)
        elif self.settings.value("geometry") and not hidden:
            self.restoreGeometry(self.settings.value("geometry"))
        else:
            self.resize(1600, 1000)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(int(1000 / float(ctx.conf["station"].get("gui_hz", 30))))

    # the side column (controls, health) takes its maximum while the main columns (cameras over arm | hand) keep
    # >= CAMERA_MIN, then shrinks towards its minimum
    SIDE_W = {0: (260, 320)}
    CAMERA_MIN = 600

    def eventFilter(self, obj, e):  # noqa: N802
        if e.type() == QEvent.Resize and obj is self.page_grid.parentWidget():
            self._layout_columns(e.size().width())
        return False

    def _layout_columns(self, width):
        m = self.page_grid.contentsMargins()
        avail = width - m.left() - m.right() - 2 * self.page_grid.horizontalSpacing() - self.CAMERA_MIN
        lo, hi = sum(v[0] for v in self.SIDE_W.values()), sum(v[1] for v in self.SIDE_W.values())
        f = min(max((avail - lo) / (hi - lo), 0.0), 1.0)
        for col, (a, b) in self.SIDE_W.items():
            w = int(a + f * (b - a))
            self.page_grid.setColumnMinimumWidth(col, w)
            for d, c in self._side:
                if c == col:
                    d.setFixedWidth(w)

    # robot mode light: green = move (the controller is running), red = reflex or an active error, amber = stopped
    # or recovering, blue = hand guiding, grey = idle / unknown / no data
    ARM_MODE_COLOR = {"move": theme.GOOD, "reflex": theme.CRITICAL, "user stopped": theme.WARNING,
                      "error recovery": theme.WARNING, "guiding": theme.S1, "idle": theme.MUTED, "other": theme.MUTED}

    def update_arm_pill(self, now):
        st = self.ctx.bridge.robot_state
        if st is None or now - st["t"] > 2.0:
            self.pill_arm.set("Arm: no state" if st is None else "Arm: state stale", theme.MUTED)
            self.pill_arm.setToolTip(f"No {contract.ARM_ROBOT_STATE} in the last 2 s: is the Franka controller running?")
            return
        color = theme.CRITICAL if st["errors"] else self.ARM_MODE_COLOR.get(st["mode"], theme.MUTED)
        self.pill_arm.set(f"Arm: {st['mode']}" + (f" · {st['errors'][0]}" if st["errors"] else ""), color)
        self.pill_arm.setToolTip(f"Franka robot mode: {st['mode']}\n"
                                 f"current errors: {', '.join(st['errors']) or 'none'}\n"
                                 f"last motion errors: {', '.join(st['last_errors']) or 'none'}")

    def estop(self):
        self.ctx.run_command("all", "estop")

    def tick(self):
        now = self.ctx.now()
        status = self.ctx.policy_status()
        self.pill_policy.set(f"Policy: {status or 'no node'}", theme.STATUS_COLOR.get(status or "", theme.MUTED))
        self.update_arm_pill(now)
        t_last = max((m._times[-1] for m in self.ctx.health.monitors.values() if m._times), default=None)
        live = t_last is not None and now - t_last < 2.0
        self.pill_conn.set("Connected" if live else "No data", theme.GOOD if live else theme.MUTED)
        text, style = {
            "running": ("RUNNING: the policy is moving the robot", f"background: {theme.CRITICAL}; color: white;"),
            "homing": ("HOMING: the robot is moving", f"background: {theme.CRITICAL}; color: white;"),
            "preview": ("PREVIEW: the policy runs, the robot does not move", f"background: {theme.S3}; color: white;"),
            "fault": (f"FAULT: {(self.ctx.bridge.policy_state or {}).get('message', '')}",
                      f"background: {theme.CRITICAL}; color: white;"),
        }.get(status, ("", ""))
        self.banner.setVisible(bool(text))
        if self.banner.text() != text:
            self.banner.setText(text)
            self.banner.setStyleSheet(style)
        try:
            derived.update(self.ctx, now)   # tracking-error series for the Arm/Hand charts, even while they're hidden
        except Exception:  # noqa: BLE001
            traceback.print_exc()
        for d in self.docks:
            try:
                d.maybe_refresh(now)
            except Exception:  # noqa: BLE001  one broken panel must not stop the others (or the E-stop)
                traceback.print_exc()

    def screenshot(self, path):
        """Saves the window. GL panels (QOpenGLWidget) are included by grab() on most drivers; panels with a
        grab_gl(path_stem) method also save their GL view separately (<path>.<dock>.png)."""
        self.grab().save(path)
        stem = path.rsplit(".", 1)[0]
        for d in self.docks:
            if hasattr(d, "grab_gl"):
                d.grab_gl(f"{stem}.{type(d).__name__}.png")

    def closeEvent(self, e):
        if self.hidden:
            return super().closeEvent(e)
        self.settings.setValue("geometry", self.saveGeometry())
        super().closeEvent(e)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--screenshot", help="render hidden, save the window to this PNG after --after seconds, quit (tests)")
    ap.add_argument("--after", type=float, default=8.0)
    ap.add_argument("--size", help="window size WxH, e.g. 1585x1850 (tests: compare with the old dashboard)")
    args, qt_args = ap.parse_known_args()
    conf = cfg.load()
    sc = conf["station"]
    store, health, events = SeriesStore(sc["history_s"]), HealthBoard(expected_hz(conf)), EventLog()

    # Ctrl-C / SIGTERM (the launch file) close the window; ROS is shut down after the event loop ends
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    bridge = StationBridge(store, health, events, camera_names(conf))
    executor = SingleThreadedExecutor()
    executor.add_node(bridge)

    def spin():
        try:
            executor.spin()
        except ExternalShutdownException:
            pass
    threading.Thread(target=spin, daemon=True).start()

    pg.setConfigOptions(antialias=True, imageAxisOrder="row-major")
    app = QApplication(sys.argv[:1] + qt_args)
    app.setApplicationName("imitate_aria station")
    theme.apply(app)
    ctx = StationContext(conf, bridge, store, health, events)
    events.add("info", "station", "station started")
    size = tuple(int(v) for v in args.size.lower().split("x")) if args.size else None
    win = MainWindow(ctx, hidden=bool(args.screenshot), size=size)
    win.show()
    if args.screenshot:
        QTimer.singleShot(int(args.after * 1000), lambda: (win.screenshot(args.screenshot), app.quit()))
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: app.quit())
    try:
        app.exec()
    finally:
        executor.shutdown(timeout_sec=2.0)
        bridge.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
