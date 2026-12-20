"""Look of the station GUI: the old web dashboard's palette (packages/dashboard/web/style.css :root) and small
widget helpers so every card looks the same. Cards use these instead of their own colours.

Helpers (signatures are a contract between the cards; restyle freely, don't change them):
    card_title(text) -> QLabel                section heading inside a card (like the web h3)
    legend([(label, color), ...]) -> QWidget  coloured line swatch + label per item (card headers)
    readout(label) -> Readout                 small grey label over a bold value; .set(text)
    pill(text="", color=MUTED) -> Pill        rounded "● text" pill; .set(text, color)
    segmented([(key, label), ...], current, on_change) -> Segmented   exclusive button group; .key()
    hint(text) -> QLabel                      muted 12 px wrapped text
    ui_font(size=14) -> QFont                 the page font (system UI sans) at a pixel size
    mini_chart(title, unit, color=S2, height=90) -> MiniChart   small time chart; .set(t_rel, y, value_text),
                                              .set_span(seconds)
    button(text, kind="") -> QPushButton      kind: "" | "danger" (red outline) | "primary" (blue)
    apply(app)                                Fusion style + the app-wide QSS
"""
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import (QButtonGroup, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QStyleFactory, QVBoxLayout,
                               QWidget)

# --- palette (style.css :root, light) -------------------------------------------------------------
PAGE = "#f9f9f7"
SURFACE = "#fcfcfb"
SURFACE_2 = "#f0efec"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BORDER = "rgba(11, 11, 11, 0.10)"
BORDER_HEX = "#e7e7e5"         # BORDER over SURFACE, for places that can't take rgba
S1 = "#2a78d6"                 # measured / achieved
S2 = "#eb6834"                 # commanded
S3 = "#1baf7a"                 # policy target
GOOD = "#0ca30c"
WARNING = "#fab219"
SERIOUS = "#ec835a"
CRITICAL = "#d03b3b"
CRITICAL_WASH = "#fbe9e9"
CRITICAL_INK = "#a32020"
FOCUS = "#2a78d6"
MONO = "DejaVu Sans Mono"      # what the old page's ui-monospace resolved to on this laptop
SANS = ["Noto Sans", "Ubuntu", "DejaVu Sans"]   # system-ui on Ubuntu; first installed one wins
CRITICAL_DARK = "#8f1f1f"      # E-STOP border / shadow

STATUS_COLOR = {"idle": MUTED, "preview": GOOD, "running": WARNING, "homing": WARNING, "fault": CRITICAL,
                "tracking": GOOD, "initializing": WARNING, "lost": CRITICAL}

QSS = f"""
* {{ font-size: 14px; }}
QWidget {{ color: {INK}; }}
QMainWindow, QScrollArea, QScrollArea > QWidget > QWidget#page {{ background: {PAGE}; }}
QToolTip {{ background: {SURFACE}; color: {INK}; border: 1px solid {BORDER_HEX}; border-radius: 4px; padding: 4px 6px;
            font-size: 12px; }}

/* --- header (app.py) ------------------------------------------------------------------- */
QWidget#header {{ background: {SURFACE}; border-bottom: 1px solid {BORDER_HEX}; }}
QLabel#brand {{ font-size: 15px; font-weight: 700; }}
QLabel#brandSub {{ color: {MUTED}; font-family: "{MONO}"; font-size: 12px; }}
QPushButton#estop {{ color: white; background: {CRITICAL}; border: 2px solid {CRITICAL_DARK};
                     border-bottom-width: 4px; border-radius: 8px; padding: 0; }}
QPushButton#estop:hover {{ background: #da4848; }}
QPushButton#estop:pressed {{ border-bottom-width: 2px; border-top-width: 4px; }}
QLabel#estopText {{ color: white; background: transparent; font-size: 16px; font-weight: 700; letter-spacing: 1px; }}
QLabel#kbd {{ color: white; background: transparent; border: 1px solid rgba(255, 255, 255, 0.6); border-radius: 4px;
              padding: 0px 5px; font-size: 11px; font-weight: 600; letter-spacing: 0px; }}
QLabel#banner {{ font-size: 13px; font-weight: 700; padding: 4px 16px; }}

/* --- cards ----------------------------------------------------------------------------- */
QFrame#card {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 10px; }}
QFrame#card QLabel, QFrame#card QCheckBox, QFrame#card QRadioButton {{ background: transparent; border: none; }}
QFrame#card QAbstractScrollArea {{ background: {SURFACE}; border: none; }}
QFrame#card QGroupBox {{ background: transparent; border: none; margin-top: 22px; padding: 0; }}
QFrame#card QGroupBox::title {{ subcontrol-origin: margin; subcontrol-position: top left; left: 0; padding: 0;
                                color: {INK_2}; font-size: 13px; font-weight: 600; }}
QLabel#cardTitle {{ font-size: 15px; font-weight: 600; }}
QLabel#sectionTitle {{ font-size: 13px; font-weight: 600; color: {INK_2}; margin-top: 8px; }}
QLabel#hint {{ color: {MUTED}; font-size: 12px; }}
QLabel#readoutLabel {{ color: {MUTED}; font-size: 12px; }}
QLabel#readoutValue {{ font-size: 13px; font-weight: 600; }}
QLabel#pill {{ border: 1px solid {BORDER}; border-radius: 12px; padding: 3px 10px; background: {SURFACE_2};
               font-size: 13px; }}

/* --- buttons (style.css button, .danger-outline, .segmented) -------------------------- */
QPushButton {{ color: {INK}; background: {SURFACE_2}; border: 1px solid {BORDER}; border-radius: 6px;
               padding: 5px 12px; font-size: 13px; font-weight: 500; }}
QPushButton:hover {{ border-color: {AXIS}; background: #e9e8e4; }}
QPushButton:pressed {{ background: #e3e2de; }}
QPushButton:disabled {{ color: #bdbcb7; background: #f6f6f4; border-color: rgba(11, 11, 11, 0.06); }}
QPushButton:focus {{ outline: none; }}
QPushButton[kind="danger"] {{ color: {CRITICAL_INK}; background: {SURFACE_2}; border: 1px solid {CRITICAL}; }}
QPushButton[kind="danger"]:hover {{ background: {CRITICAL_WASH}; }}
QPushButton[kind="danger"]:disabled {{ color: #dca5a5; border-color: #f0c9c9; background: #f6f6f4; }}
QPushButton[kind="primary"] {{ color: white; background: {S1}; border-color: {S1}; }}
QPushButton[kind="primary"]:disabled {{ color: #ffffffb0; background: #9fc2ec; border-color: #9fc2ec; }}
QWidget#segmented {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 6px; }}
QPushButton[seg="true"] {{ background: transparent; border: none; border-left: 1px solid {BORDER}; border-radius: 0;
                           padding: 5px 12px; }}
QPushButton[seg="true"][segPos="first"] {{ border-left: none; border-top-left-radius: 5px;
                                           border-bottom-left-radius: 5px; }}
QPushButton[seg="true"][segPos="last"] {{ border-top-right-radius: 5px; border-bottom-right-radius: 5px; }}
QPushButton[seg="true"][segPos="only"] {{ border-left: none; border-radius: 5px; }}
QPushButton[seg="true"]:hover {{ background: {SURFACE_2}; }}
QPushButton[seg="true"]:checked {{ background: {INK}; color: {SURFACE}; }}
QPushButton[seg="true"]:checked:disabled {{ background: {INK_2}; color: {SURFACE}; }}
QPushButton:checked {{ background: {INK}; color: {SURFACE}; border-color: {INK}; }}

/* --- inputs ---------------------------------------------------------------------------- */
QCheckBox, QRadioButton {{ spacing: 6px; font-size: 13px; }}
QCheckBox::indicator, QRadioButton::indicator {{ width: 13px; height: 13px; }}

/* --- tables / lists (style.css table: row separators, muted 12px header) -------------- */
QTableWidget, QTableView, QListWidget, QListView {{ background: {SURFACE}; border: none; gridline-color: {GRID};
                                                    font-size: 13px; outline: none; }}
QTableView::item, QListView::item {{ border-bottom: 1px solid {GRID}; padding: 2px 4px; }}
QTableView::item:selected, QListView::item:selected {{ background: {SURFACE_2}; color: {INK}; }}
QHeaderView {{ background: {SURFACE}; border: none; }}
QHeaderView::section {{ background: {SURFACE}; color: {MUTED}; border: none; border-bottom: 1px solid {GRID};
                        padding: 4px 6px; font-size: 12px; font-weight: 500; }}
QTableCornerButton::section {{ background: {SURFACE}; border: none; }}

/* --- scrollbars: thin, light ----------------------------------------------------------- */
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; border: none; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; border: none; }}
QScrollBar::handle:vertical {{ background: {AXIS}; border-radius: 3px; min-height: 30px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {AXIS}; border-radius: 3px; min-width: 30px; margin: 2px; }}
QScrollBar::handle:hover {{ background: {MUTED}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; border: none; background: none; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}
"""


def ui_font(size=14):
    """The page font (system UI sans) at a pixel size."""
    f = QFont()
    f.setFamilies(SANS)
    f.setStyleHint(QFont.SansSerif)
    f.setPixelSize(size)
    return f


def apply(app):
    app.setStyle(QStyleFactory.create("Fusion"))
    app.setFont(ui_font(14))
    pal = app.palette()
    pal.setColor(QPalette.Window, QColor(PAGE))
    pal.setColor(QPalette.Base, QColor(SURFACE))
    pal.setColor(QPalette.AlternateBase, QColor(SURFACE_2))
    pal.setColor(QPalette.Button, QColor(SURFACE_2))
    pal.setColor(QPalette.ButtonText, QColor(INK))
    pal.setColor(QPalette.Text, QColor(INK))
    pal.setColor(QPalette.WindowText, QColor(INK))
    pal.setColor(QPalette.ToolTipBase, QColor(SURFACE))
    pal.setColor(QPalette.ToolTipText, QColor(INK))
    pal.setColor(QPalette.Highlight, QColor(FOCUS))
    pal.setColor(QPalette.Mid, QColor(GRID))
    pal.setColor(QPalette.PlaceholderText, QColor(MUTED))
    app.setPalette(pal)
    app.setStyleSheet(QSS)


def mono_font(size=12):
    f = QFont(MONO)
    f.setStyleHint(QFont.Monospace)
    f.setPointSizeF(size * 0.75)
    return f


def card_title(text):
    lab = QLabel(text)
    lab.setObjectName("sectionTitle")
    return lab


def hint(text):
    lab = QLabel(text)
    lab.setObjectName("hint")
    lab.setWordWrap(True)
    return lab


def button(text, kind=""):
    b = QPushButton(text)
    if kind:
        b.setProperty("kind", kind)
    return b


def legend(items):
    """items: [(label, color), ...] -> a row of '▬ label'."""
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(12)
    for label, color in items:
        lab = QLabel(f'<span style="color:{color}; font-weight:900">▬</span> '
                     f'<span style="color:{INK_2}; font-size:12px">{label}</span>')
        lay.addWidget(lab)
    return w


class Readout(QWidget):
    def __init__(self, label):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.label = QLabel(label)
        self.label.setObjectName("readoutLabel")
        self.value = QLabel("–")
        self.value.setObjectName("readoutValue")
        lay.addWidget(self.label)
        lay.addWidget(self.value)

    def set(self, text):
        if self.value.text() != text:
            self.value.setText(text)


def readout(label):
    return Readout(label)


class Pill(QLabel):
    def __init__(self, text="", color=MUTED):
        super().__init__()
        self.setObjectName("pill")
        self.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        self._state = None
        self.set(text, color)

    def set(self, text, color=MUTED):
        if (text, color) != self._state:
            self._state = (text, color)
            self.setText(f'<span style="color:{color}">●</span> {text}')


def pill(text="", color=MUTED):
    return Pill(text, color)


class Segmented(QWidget):
    def __init__(self, items, current, on_change=None):
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(1, 1, 1, 1)                  # inside the joined 1 px border
        lay.setSpacing(0)
        self.setObjectName("segmented")
        self.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        self.setAttribute(Qt.WA_StyledBackground, True)    # paint the joined outer border
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.buttons = {}
        items = list(items)
        for key, label in items:
            b = QPushButton(label)
            b.setCheckable(True)
            b.setProperty("seg", "true")
            n = len(items)
            i = len(self.buttons)
            b.setProperty("segPos", "only" if n == 1 else "first" if i == 0 else "last" if i == n - 1 else "mid")
            b.setChecked(key == current)
            self.group.addButton(b)
            lay.addWidget(b)
            self.buttons[key] = b
            if on_change:
                b.clicked.connect(lambda _=False, k=key: on_change(k))

    def key(self):
        return next((k for k, b in self.buttons.items() if b.isChecked()), None)


def segmented(items, current, on_change=None):
    return Segmented(items, current, on_change)


class MiniChart(QWidget):
    """Small time chart like the old dashboard's: title + value top-left, light grid, x = seconds before now."""

    def __init__(self, title, unit, color=S2, height=90):
        super().__init__()
        self.unit = unit
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.head = QLabel()
        self.head.setStyleSheet(f"color: {INK_2}; font-size: 12px;")
        self.title = title
        lay.addWidget(self.head)
        self.plot = pg.PlotWidget(background=SURFACE)
        self.plot.setFixedHeight(height)
        self.plot.setMenuEnabled(False)
        self.plot.setMouseEnabled(False, False)
        self.plot.hideButtons()
        pi = self.plot.getPlotItem()
        pi.showGrid(x=True, y=True, alpha=0.6)
        for ax in ("left", "bottom"):
            a = pi.getAxis(ax)
            a.setPen(pg.mkPen(AXIS))
            a.setTextPen(pg.mkPen(MUTED))
            a.setStyle(tickFont=QFont("", 8))
        self.curve = self.plot.plot(pen=pg.mkPen(color, width=1.5), connect="finite")
        self.set_span(10)
        lay.addWidget(self.plot)
        self.set(np.empty(0), np.empty(0), "–")

    def set_span(self, span_s):
        """x axis = the last span_s seconds, ticks like the old charts: "-10s ... -2s now"."""
        step = 2 if span_s <= 10 else 5 if span_s <= 30 else 10
        ticks = [(-v, f"-{v}s") for v in range(int(span_s), 0, -step)] + [(0, "now")]
        self.plot.getPlotItem().getAxis("bottom").setTicks([ticks])
        self.plot.setXRange(-span_s - 0.04 * span_s, 0.04 * span_s, padding=0)   # end ticks inside the view

    def set(self, t_rel, y, value_text):
        self.head.setText(f"{self.title}&nbsp;&nbsp;<b style='color:{INK}'>{value_text}</b>")
        self.curve.setData(np.asarray(t_rel, float), np.asarray(y, float), connect="finite")


def mini_chart(title, unit, color=S2, height=90):
    return MiniChart(title, unit, color, height)
