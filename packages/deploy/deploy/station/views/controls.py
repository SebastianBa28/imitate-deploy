"""Policy, tracker and hand controls (the "Policy" card), topic health and the event log, styled like the old web page."""
import json

from PySide6.QtCore import QPoint, QRect, QSize, Qt
from PySide6.QtGui import QColor, QFontMetrics, QPen
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDoubleSpinBox, QGridLayout, QHeaderView, QLabel, QLayout, QMessageBox,
                               QSizePolicy, QSpinBox, QStyle, QStyledItemDelegate, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from deploy import config as cfg
from deploy.station import theme
from deploy.station.views.base import StationCard

ZW = "​"   # zero-width space: a line-break opportunity for word-wrapped labels/cells

# status -> (marker, colour), like the old page's .status badges (shape + colour, never colour alone)
MARK_DOT, MARK_RING, MARK_DIAMOND = "●", "○", "◆"
HEALTH_MARK = {"ok": (MARK_DOT, theme.GOOD), "slow": (MARK_DOT, theme.WARNING), "stale": (MARK_DOT, theme.SERIOUS),
               "missing": (MARK_DIAMOND, theme.CRITICAL), "quiet": (MARK_RING, theme.MUTED),
               "idle": (MARK_RING, theme.MUTED)}
MARK_ROLE = Qt.UserRole + 1     # item data: (marker, colour) drawn before the item's text


def status_mark(status):
    if status in ("fault", "lost"):
        return MARK_DIAMOND, theme.CRITICAL
    if status in (None, "idle") or status not in theme.STATUS_COLOR:
        return MARK_RING, theme.MUTED
    return MARK_DOT, theme.STATUS_COLOR[status]


def status_text(status, text=None):
    mark, color = status_mark(status)
    return f'<span style="color:{color}">{mark}</span>&nbsp;{text or status or "no node"}'


def breakable(text, after="/"):
    for ch in after:
        text = text.replace(ch, ch + ZW)
    return text


class FlowLayout(QLayout):
    """Left-to-right items that wrap to the next row (the old page's flex-wrap button rows)."""

    def __init__(self, parent=None, spacing=8):
        super().__init__(parent)
        self.items = []
        self.setContentsMargins(0, 0, 0, 0)
        self.setSpacing(spacing)

    def addItem(self, item):  # noqa: N802
        self.items.append(item)

    def count(self):
        return len(self.items)

    def itemAt(self, i):  # noqa: N802
        return self.items[i] if 0 <= i < len(self.items) else None

    def takeAt(self, i):  # noqa: N802
        return self.items.pop(i) if 0 <= i < len(self.items) else None

    def expandingDirections(self):  # noqa: N802
        return Qt.Orientation(0)

    def hasHeightForWidth(self):  # noqa: N802
        return True

    def heightForWidth(self, w):  # noqa: N802
        return self._do(QRect(0, 0, w, 0), True)

    def setGeometry(self, rect):  # noqa: N802
        super().setGeometry(rect)
        self._do(rect, False)

    def sizeHint(self):  # noqa: N802
        return self.minimumSize()

    def minimumSize(self):  # noqa: N802
        s = QSize()
        for it in self.items:
            s = s.expandedTo(it.minimumSize())
        return s

    def _do(self, rect, test):
        x, y, line_h, sp = rect.x(), rect.y(), 0, self.spacing()
        for it in self.items:
            hint = it.sizeHint()
            if x + hint.width() > rect.right() + 1 and line_h > 0:
                x, y, line_h = rect.x(), y + line_h + sp, 0
            if not test:
                it.setGeometry(QRect(QPoint(x, y), hint))
            x += hint.width() + sp
            line_h = max(line_h, hint.height())
        return y + line_h - rect.y()


def flow(buttons):
    w = QWidget()
    lay = FlowLayout(w)
    for b in buttons:
        lay.addWidget(b)
    return w


def muted(text):
    lab = QLabel(text)
    lab.setStyleSheet(f"color: {theme.MUTED};")
    return lab


class ControlDock(StationCard):
    TITLE = "Policy"
    MIN_PERIOD_S = 0.1

    def __init__(self, ctx):
        super().__init__(ctx)
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)

        # facts (old .facts: grey dt left, dd right)
        pc = ctx.conf["policy"]
        facts = QGridLayout()
        facts.setContentsMargins(0, 0, 0, 0)
        facts.setHorizontalSpacing(12)
        facts.setVerticalSpacing(3)
        self.p_status, self.p_steps = QLabel(), QLabel("–")
        plugin = QLabel(pc["plugin"].replace(":", ZW + ":"))   # wraps only before the class, like the old page
        checkpoint = QLabel(breakable(str(pc.get("checkpoint") or "none"), "/"))
        for lab in (plugin, checkpoint):
            lab.setFont(theme.mono_font(11))
            lab.setWordWrap(True)
            lab.setTextInteractionFlags(Qt.TextSelectableByMouse)
        plugin.setToolTip(pc["plugin"])
        rows = [("Status", self.p_status), ("Steps", self.p_steps), ("Plugin", plugin), ("Checkpoint", checkpoint),
                ("Arm home", QLabel("configured" if ctx.conf["arm"].get("home") else "not set (hand only)"))]
        for r, (name, value) in enumerate(rows):
            facts.addWidget(muted(name), r, 0, Qt.AlignTop | Qt.AlignLeft)
            facts.addWidget(value, r, 1, Qt.AlignTop)
            value.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        facts.setColumnStretch(1, 1)
        lay.addLayout(facts)

        # message (old .message: grey box; refused = amber bar + "! ", fault = red wash; hidden when empty)
        self.p_msg = QLabel()
        self.p_msg.setWordWrap(True)
        self.p_msg.hide()
        self._msg_state = None
        lay.addWidget(self.p_msg)

        self.p_buttons = {}
        for cmd, label in [("preview", "Preview"), ("start", "Start"), ("stop", "Stop"), ("home", "Home"),
                           ("reset", "Reset")]:
            b = theme.button(label, kind="danger" if cmd == "start" else "")
            b.clicked.connect(lambda _=False, c=cmd: self.policy(c))
            self.p_buttons[cmd] = b
        lay.addWidget(flow(self.p_buttons.values()))

        # chunk blending, live (policy_node "set {json}"; the values in use come back in /policy/state "params")
        lay.addWidget(theme.card_title("Chunk blending"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(4)
        self.tune = {}
        for r, (key, label, lo, hi, step, dec, tip) in enumerate([
                ("window_s", "Window (s)", 0.1, 10.0, 0.1, 2, "chunks younger than this are blended (plan time: "
                                                              "x time scale in real seconds)"),
                ("k", "k", -5.0, 5.0, 0.1, 2, "weight exp(-k * age in plan steps): > 0 favours newer chunks, 0 = mean"),
                ("lookahead_s", "Lookahead (s)", 0.0, 30.0, 0.05, 2, "target = the blended plan this far ahead of now "
                                                                     "(real seconds): smaller = closer targets"),
                ("replan_every", "Replan every", 1, 30, 1, 0, "a new chunk every N plan steps (N x time scale ticks)"),
                ("time_scale", "Time scale", 0.1, 10.0, 0.5, 2, "plans played this many times slower than the "
                                                                "training data (1 = its speed, 4 = 4x slower)")]):
            sb = QSpinBox() if dec == 0 else QDoubleSpinBox()
            if dec:
                sb.setDecimals(dec)
            sb.setRange(lo, hi)
            sb.setSingleStep(step)
            sb.setToolTip(tip)
            sb.setKeyboardTracking(False)
            sb.valueChanged.connect(lambda *_: self._tune_dirty(True))
            grid.addWidget(muted(label), r, 0)
            grid.addWidget(sb, r, 1)
            self.tune[key] = sb
        grid.setColumnStretch(1, 1)
        lay.addLayout(grid)
        self.tune_apply, self.tune_revert = theme.button("Apply"), theme.button("Revert")
        self.tune_apply.clicked.connect(self._tune_send)
        self.tune_revert.clicked.connect(lambda: self._tune_load(force=True))
        lay.addWidget(flow([self.tune_apply, self.tune_revert]))
        self.tune_hint = theme.hint("Applies at once, also while running; not saved to station.yaml.")
        lay.addWidget(self.tune_hint)
        self._tune_seen, self._tune_is_dirty, self._tune_loading = None, False, False
        self._tune_dirty(False)

        # objects (tracker); station.profiles: which item into which tray (policy + tracker reload that config)
        lay.addWidget(theme.card_title("Objects"))
        row = QGridLayout()
        row.setHorizontalSpacing(12)
        self.profiles = cfg.profiles(ctx.conf)               # label -> config path
        self.prof, self.prof_warn = None, theme.hint("")
        if self.profiles:
            self.prof = QComboBox()
            self.prof.addItems(list(self.profiles))
            self.prof.setToolTip("Which item goes into which tray: the policy and the tracker load that config "
                                 "(idle only), then Track objects")
            self.prof.activated.connect(self._profile_chosen)
            row.addWidget(muted("Task"), 0, 0)
            row.addWidget(self.prof, 0, 1)
        self.t_status, self.t_msg = QLabel(), theme.hint("")
        r0 = 1 if self.prof is not None else 0
        row.addWidget(muted("Tracker"), r0, 0)
        row.addWidget(self.t_status, r0, 1)
        row.setColumnStretch(1, 1)
        lay.addLayout(row)
        lay.addWidget(self.prof_warn)
        self.prof_warn.hide()
        lay.addWidget(self.t_msg)
        self.t_msg.hide()
        tb = []
        for cmd, label in [("init", "Track objects"), ("stop", "Stop tracking")]:
            b = theme.button(label)
            b.clicked.connect(lambda _=False, c=cmd: ctx.run_command("tracker", c))
            tb.append(b)
        lay.addWidget(flow(tb))

        # hand
        lay.addWidget(theme.card_title("Hand"))
        hb = []
        for cmd, label in [("torque_on", "Torque on"), ("torque_off", "Torque off"), ("estop", "Hand E-stop")]:
            b = theme.button(label, kind="danger" if cmd == "estop" else "")
            b.clicked.connect(lambda _=False, c=cmd: ctx.run_command("hand", c))
            hb.append(b)
        lay.addWidget(flow(hb[:2]))
        lay.addWidget(flow(hb[2:]))
        lay.addStretch(1)
        self.setWidget(w)

    def policy(self, cmd):
        if cmd in ("start", "home"):
            text = ("Start the policy?\n\nIts actions are sent to the hand and arm: the robot moves."
                    if cmd == "start" else "Move the robot home?\n\nHand to neutral, arm to arm.home.")
            if QMessageBox.question(self, cmd.capitalize(), text) != QMessageBox.Yes:
                return
        self.ctx.run_command("policy", cmd)

    def _profile_chosen(self, i):
        path = self.profiles[self.prof.itemText(i)]
        if path != (self.ctx.bridge.policy_state or {}).get("config"):
            self.ctx.run_command("profile", path)

    def _profile_refresh(self, idle):
        if self.prof is None:
            return
        p_cfg = (self.ctx.bridge.policy_state or {}).get("config")
        t_cfg = (self.ctx.bridge.tracker_state or {}).get("config")
        label = next((k for k, v in self.profiles.items() if v == p_cfg), None)
        if label is not None and self.prof.currentText() != label and not self.prof.view().isVisible():
            self.prof.blockSignals(True)
            self.prof.setCurrentText(label)
            self.prof.blockSignals(False)
        self.prof.setEnabled(idle)
        warn = ""
        if p_cfg and t_cfg and p_cfg != t_cfg:
            warn = f"The policy uses {p_cfg}, the tracker {t_cfg}: choose the task again."
        elif p_cfg and label is None:
            warn = f"Started with {p_cfg}, which is not in station.profiles."
        self.prof_warn.setText(warn)
        self.prof_warn.setVisible(bool(warn))

    def _tune_dirty(self, dirty):
        if self._tune_loading:
            return
        self._tune_is_dirty = dirty
        self.tune_apply.setEnabled(dirty and bool(self._tune_seen))
        self.tune_revert.setEnabled(dirty and bool(self._tune_seen))

    def _tune_load(self, force=False):
        """Show policy_node's values (on first sight, on a change, or Revert), unless an edit is pending."""
        params = (self.ctx.bridge.policy_state or {}).get("params")
        for sb in self.tune.values():
            sb.setEnabled(bool(params))
        if not params or (self._tune_is_dirty and not force) or (params == self._tune_seen and not force):
            return
        self._tune_seen = params
        self._tune_loading = True
        for key, sb in self.tune.items():
            if key in params:
                sb.setValue(int(params[key]) if isinstance(sb, QSpinBox) else float(params[key]))
        self._tune_loading = False
        self._tune_dirty(False)

    def _tune_send(self):
        d = {k: sb.value() for k, sb in self.tune.items()}
        self.ctx.run_command("policy", "set " + json.dumps(d))
        self._tune_dirty(False)        # the next state shows what policy_node took (or a refusal in the message)
        self._tune_seen = None

    def set_message(self, msg, level):
        if (msg, level) == self._msg_state:
            return
        self._msg_state = (msg, level)
        if not msg:
            self.p_msg.hide()
            return
        base = "border-radius: 6px; padding: 6px 10px; font-size: 13px;"
        if level == "error":
            style = f"background: {theme.CRITICAL_WASH}; color: {theme.CRITICAL_INK}; {base}"
            html = msg
        elif level == "warn":
            style = (f"background: {theme.SURFACE_2}; color: {theme.INK}; border-left: 3px solid {theme.WARNING}; "
                     f"{base}")
            html = f'<b style="color:{theme.WARNING}">!</b> {msg}'
        else:
            style = f"background: {theme.SURFACE_2}; color: {theme.INK}; {base}"
            html = msg
        self.p_msg.setStyleSheet(f"QLabel {{ {style} }}")
        self.p_msg.setText(html)
        self.p_msg.show()

    def refresh(self, now):
        p = self.ctx.bridge.policy_state or {}
        status = p.get("status")
        self.p_status.setText(status_text(status))
        self.p_steps.setText(str(p.get("steps", "–")))
        msg = p.get("message") or ""
        refused = ": " in msg and not msg.endswith(": ok") and not msg.startswith("home:")
        self.set_message(msg, "error" if status == "fault" else "warn" if refused else "")
        idle = status in ("idle", "fault")
        active = status in ("running", "homing", "preview")
        enable = {"preview": idle, "start": idle, "home": idle, "stop": active, "reset": status is not None}
        for cmd, b in self.p_buttons.items():
            b.setEnabled(enable[cmd])
        self._profile_refresh(idle)

        t = self.ctx.bridge.tracker_state or {}
        self.t_status.setText(status_text(t.get("status"), None if t else "no tracker_node"))
        tmsg = t.get("message") or ""
        self.t_msg.setText(tmsg)
        self.t_msg.setVisible(bool(tmsg))
        self._tune_load()


class MarkDelegate(QStyledItemDelegate):
    """Draws an item's MARK_ROLE (marker, colour) in colour, then its text in the item's own colour."""

    def paint(self, painter, option, index):
        mark = index.data(MARK_ROLE)
        if not mark:
            return super().paint(painter, option, index)
        self.initStyleOption(option, index)
        text = option.text
        option.text = ""
        style = option.widget.style() if option.widget else None
        style.drawControl(QStyle.CE_ItemViewItem, option, painter, option.widget)
        painter.save()
        r = option.rect.adjusted(6, 0, -4, 0)
        fm = option.fontMetrics
        painter.setFont(option.font)
        painter.setPen(QPen(QColor(mark[1])))
        painter.drawText(r, Qt.AlignVCenter | Qt.AlignLeft, mark[0])
        fg = index.data(Qt.ForegroundRole)
        painter.setPen(QPen(fg.color() if fg is not None else QColor(theme.INK)))
        painter.drawText(r.adjusted(fm.horizontalAdvance(mark[0] + " ") + 1, 0, 0, 0),
                         Qt.AlignVCenter | Qt.AlignLeft, text)
        painter.restore()

    def sizeHint(self, option, index):
        s = super().sizeHint(option, index)
        mark = index.data(MARK_ROLE)
        if mark:
            s.setWidth(s.width() + option.fontMetrics.horizontalAdvance(mark[0] + " ") + 4)
        return s


def plain_table(cols):
    t = QTableWidget(0, cols)
    t.verticalHeader().setVisible(False)
    t.setEditTriggers(QAbstractItemView.NoEditTriggers)
    t.setSelectionMode(QAbstractItemView.NoSelection)
    t.setFocusPolicy(Qt.NoFocus)
    t.setShowGrid(False)
    t.setWordWrap(True)
    t.setTextElideMode(Qt.ElideNone)
    t.setFrameShape(QTableWidget.NoFrame)
    t.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    t.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
    t.setItemDelegate(MarkDelegate(t))
    t.setStyleSheet(f"QTableWidget {{ background: {theme.SURFACE}; border: none; }}"
                    f"QTableWidget::item {{ border-bottom: 1px solid {theme.GRID}; padding: 0px 4px; color: {theme.INK}; }}"
                    f"QHeaderView::section {{ background: {theme.SURFACE}; color: {theme.MUTED}; border: none; "
                    f"border-bottom: 1px solid {theme.GRID}; padding: 3px 4px; font-size: 12px; font-weight: 400; }}")
    return t


def set_cell(table, r, c, text, align=None, font=None, color=None, mark=None):
    item = table.item(r, c)
    if item is None:
        item = QTableWidgetItem()
        if align is not None:
            item.setTextAlignment(align)
        if font is not None:
            item.setFont(font)
        table.setItem(r, c, item)
    if item.text() != text:
        item.setText(text)
    if color is not None:
        item.setForeground(QColor(color))
    if mark is not None and item.data(MARK_ROLE) != mark:
        item.setData(MARK_ROLE, mark)
    return item


class HealthDock(StationCard):
    TITLE = "Topic health"
    MIN_PERIOD_S = 0.5
    RIGHT = Qt.AlignRight | Qt.AlignVCenter
    LEFT = Qt.AlignLeft | Qt.AlignVCenter

    def __init__(self, ctx):
        super().__init__(ctx)
        self.table = t = plain_table(4)
        t.setStyleSheet(t.styleSheet() + "QTableWidget { font-size: 12px; }")
        t.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        for c, (name, align) in enumerate([("Topic", self.LEFT), ("Status", self.LEFT), ("Rate", self.RIGHT),
                                           ("Age", self.RIGHT)]):
            item = QTableWidgetItem(name)
            item.setTextAlignment(align)
            t.setHorizontalHeaderItem(c, item)
        h = t.horizontalHeader()
        h.setHighlightSections(False)
        h.setSectionResizeMode(0, QHeaderView.Stretch)
        for i in (1, 2, 3):
            h.setSectionResizeMode(i, QHeaderView.ResizeToContents)
        self.mono = theme.mono_font(11)
        self._layout_key = None
        self.setWidget(t)
        self._lay.addStretch(1)     # the table has a fixed height: spare card height goes below it, title stays on top

    def fit(self):
        """Row heights to the wrapped topic text, the table (and the card) to all rows: the page scrolls, not the table."""
        t = self.table
        key = (t.rowCount(), t.columnWidth(0), tuple(t.item(r, 0).text() for r in range(t.rowCount()) if t.item(r, 0)))
        if key == self._layout_key:
            return
        self._layout_key = key
        fm = QFontMetrics(self.mono)
        w = max(20, t.columnWidth(0) - 22)              # minus the item padding and the style's text margins
        for r in range(t.rowCount()):
            item = t.item(r, 0)
            text_h = fm.boundingRect(QRect(0, 0, w, 10000), Qt.TextWordWrap, item.text() if item else "").height()
            t.setRowHeight(r, max(26, text_h + 8))
        h = t.horizontalHeader().height() + sum(t.rowHeight(r) for r in range(t.rowCount())) + 2
        t.setFixedHeight(h)

    def resizeEvent(self, e):  # noqa: N802
        super().resizeEvent(e)
        self._layout_key = None

    def refresh(self, now):
        snap = self.ctx.health.snapshot(now)
        expected = [t for t, h in snap.items() if h.get("expected_hz")]          # station.expected_hz order
        topics = expected + sorted(t for t in snap if t not in expected)
        t = self.table
        if t.rowCount() != len(topics):
            t.setRowCount(len(topics))
        for r, topic in enumerate(topics):
            h = snap[topic]
            status = "quiet" if not h.get("expected_hz") and h["status"] == "missing" else h["status"]
            hz, exp, age = h.get("hz"), h.get("expected_hz"), h.get("age_s")
            set_cell(t, r, 0, breakable(topic).replace("_", ZW + "_"), self.LEFT, self.mono)
            set_cell(t, r, 1, status, self.LEFT, mark=HEALTH_MARK.get(status, (MARK_RING, theme.MUTED)))
            set_cell(t, r, 2, "–" if hz is None else (f"{hz:.1f} / {exp:g} Hz" if exp else f"{hz:.1f} Hz"), self.RIGHT)
            set_cell(t, r, 3, "–" if age is None else f"{max(age, 0.0):.2f} s", self.RIGHT)
        self.fit()
