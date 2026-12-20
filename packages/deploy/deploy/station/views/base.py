"""The panel interface: every view is a StationCard (a white rounded card on the page grid, like the old web page).

    class MyCard(StationCard):
        TITLE = "My panel"
        GRID = (row, col, rowspan, colspan)   # where app.py puts it on the page grid
        def __init__(self, ctx):
            super().__init__(ctx)
            self.add_header_widget(theme.legend([...]))   # optional, right-aligned in the card header
            ...build widgets, self.setWidget(content)
        def refresh(self, now):      # GUI thread, ~station.gui_hz, only while the card is on screen
            ...read ctx.store / ctx.bridge, update widgets; keep it cheap (skip when nothing changed)

app.py creates the cards and calls maybe_refresh(now) from one QTimer. Cards never call rclpy.
"""
from PySide6.QtCore import QRect
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget


class StationCard(QFrame):
    TITLE = "Panel"
    GRID = (0, 0, 1, 1)      # row, col, rowspan, colspan on the page grid (app.py)
    MIN_PERIOD_S = 0.0       # refresh at most this often (0 = every timer tick)

    def __init__(self, ctx):
        super().__init__()
        self.ctx = ctx
        self.setObjectName("card")                  # theme QSS: QFrame#card
        self.setProperty("cardName", type(self).__name__)
        self._last_refresh = 0.0
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(6)
        head = QHBoxLayout()
        head.setSpacing(12)
        self.title_label = QLabel(self.TITLE)
        self.title_label.setObjectName("cardTitle")
        head.addWidget(self.title_label, 1)
        self._head = head
        lay.addLayout(head)
        self._content = None
        self._lay = lay

    # --- building ------------------------------------------------------------------------------
    def windowTitle(self):  # noqa: N802  (Qt naming)
        return self.TITLE

    def setTitle(self, text):  # noqa: N802
        self.title_label.setText(text)

    def add_header_widget(self, w):
        """Right-aligned item in the card header (legend, segmented buttons, Clear, ...)."""
        self._head.addWidget(w, 0)
        return w

    def setWidget(self, w):  # noqa: N802  (same name as QDockWidget's, so panels didn't change)
        if self._content is not None:
            self._lay.removeWidget(self._content)
            self._content.setParent(None)
        self._content = w
        self._lay.addWidget(w, 1)

    def widget(self):
        return self._content

    # --- refreshing ----------------------------------------------------------------------------
    def on_screen(self):
        """True when any part of the card is visible (inside the page's scroll viewport)."""
        if not self.isVisible():
            return False
        vr = self.visibleRegion()
        if not vr.isEmpty():
            return True
        # hidden test renders (WA_DontShowOnScreen) report an empty visibleRegion: fall back to geometry
        win = self.window()
        top_left = self.mapTo(win, self.rect().topLeft())
        return QRect(top_left, self.size()).intersects(win.rect())

    def maybe_refresh(self, now):
        if now - self._last_refresh < self.MIN_PERIOD_S or not self.on_screen():
            return
        self._last_refresh = now
        self.refresh(now)

    def refresh(self, now):
        pass


