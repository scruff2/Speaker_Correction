"""The same controls for every graph: two cursors with a table of values, zoom history, limits, smoothing and pictures.

A window has one bar for all its graphs. It acts on the graph last clicked,
which gets a thin frame. With the keyboard on a graph:

    C            cursors on or off
    A, B         choose a cursor
    Left, Right  move it by one pixel; with Shift by ten
    F            fit to the data
    Ctrl+Z       undo the last zoom

The table shows the traces that have a name, read from their data and not from
the screen, so zooming does not change a reading.
"""
from __future__ import annotations

import html
import re
import textwrap
from datetime import datetime
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from .ui_common import BAD, BG, DIM, GRID_FG, fmt_time

A, B = "#ffffff", "#ff8ad8"
SETTLE_MS = 250  # wheel steps closer together than this are one zoom
KEEP = 50
SCALE = 2  # of a picture, against the screen


def fmt_x(v: float, unit: str) -> str:
    if unit == "Hz":
        return f"{v:.3f} Hz" if abs(v) < 10 else f"{v:.1f} Hz" if abs(v) < 1000 else f"{v / 1000:.3f} kHz"
    return fmt_time(v) if unit == "s" else f"{v:.3f} ms" if unit == "ms" else f"{v:.1f} us"


def fmt_dx(a: float, b: float, unit: str) -> str:
    """From a to b: a frequency also in octaves, a time also as the frequency it is one period of."""
    if unit == "Hz":
        return fmt_x(b - a, unit) + (f"  ({np.log2(b / a):+.3f} oct)" if a > 0 and b > 0 else "")
    seconds = abs(b - a) * {"s": 1.0, "ms": 1e-3, "us": 1e-6}[unit]
    return fmt_x(b - a, unit) + (f"  ({fmt_x(1.0 / seconds, 'Hz')})" if seconds > 0 else "")


def value_at(x, y, at: float, log: bool = False) -> float:
    """A trace's value between its two nearest points. NaN beyond its ends and in its gaps."""
    x, y = np.asarray(x), np.asarray(y)
    if len(x) == 0 or not x[0] <= at <= x[-1]:
        return float("nan")
    i = int(np.clip(np.searchsorted(x, at), 1, max(len(x) - 1, 1)))
    if len(x) == 1:
        return float(y[0])
    x0, x1, y0, y1 = float(x[i - 1]), float(x[i]), float(y[i - 1]), float(y[i])
    if at == x1 or at == x0:
        return y1 if at == x1 else y0
    t = np.log(at / x0) / np.log(x1 / x0) if log and x0 > 0 else (at - x0) / (x1 - x0)
    return y0 + t * (y1 - y0)


def colour_of(curve) -> str:
    for key in ("pen", "symbolBrush", "symbolPen"):
        v = curve.opts.get(key)
        if v is not None:
            return (pg.mkBrush(v) if key == "symbolBrush" else pg.mkPen(v)).color().name()
    return GRID_FG


class Graph(QtCore.QObject):
    """One plot as the bar sees it."""

    def __init__(self, bar: "GraphBar", item: pg.PlotItem, view, name: str, x: str, y: str, digits: int, smooth, share: str, cursors, traces: bool):
        super().__init__(bar)
        self.bar, self.item, self.view, self.name, self.x, self.y, self.digits = bar, item, view, name, x, y, digits
        self.smooth, self.share, self.traces = smooth, share, traces
        self.smoothing = smooth[1] if smooth else 0
        self.vb = item.getViewBox()
        self.on, self.chosen = cursors is not None, 0
        self.lines = cursors or tuple(
            pg.InfiniteLine(angle=90, movable=True, pen=pg.mkPen(c, style=QtCore.Qt.DashLine), label=n, labelOpts={"position": 0.95, "color": c})
            for c, n in ((A, "A"), (B, "B")))
        for k, line in enumerate(self.lines):
            line.setHoverPen(pg.mkPen("#ffd400", width=2))
            if cursors is None:
                line.setVisible(False)
                line.setZValue(50)
                item.addItem(line, ignoreBounds=True)
            line.sigPositionChanged.connect(lambda _=None, k=k: self._moved(k))
        self.past: list = []
        self.before = self.home = self.state()
        self.manual = False
        self.timer = QtCore.QTimer(self, singleShot=True, interval=SETTLE_MS)
        self.timer.timeout.connect(self._settled)
        self.vb.sigRangeChangedManually.connect(self._by_hand)
        self.vb.sigRangeChanged.connect(lambda *_: self.timer.start())

    # ---- axes
    @property
    def log(self) -> bool:
        return bool(self.item.getAxis("bottom").logMode)

    def on_screen(self) -> bool:
        return self.item.scene() is not None

    def curves(self) -> list:
        out = []
        for c in self.item.listDataItems():
            x, y = c.getOriginalDataset() if isinstance(c, pg.PlotDataItem) and c.isVisible() else (None, None)
            if x is not None and len(x):
                out.append((c, x, y))
        return out

    # ---- zoom and its history
    def state(self) -> tuple:
        return [list(v) for v in self.vb.viewRange()], list(self.vb.state["autoRange"])

    def _by_hand(self, *_):
        self.manual = True
        self.timer.start()

    def _settled(self):
        self.timer.stop()
        now = self.state()
        if self.manual and now != self.before:
            self.past = [*self.past, self.before][-KEEP:]
        self.before, self.manual = now, False
        self.bar.show_state()

    def fresh(self):
        """New data was drawn: its view is the one Reset goes back to, and there is nothing to undo."""
        self.vb.updateAutoRange()
        self.timer.stop()
        self.before = self.home = self.state()
        self.past, self.manual = [], False

    def _go(self, state: tuple):
        (x, y), auto = state
        self.vb.setRange(xRange=x, yRange=y, padding=0)
        self.vb.enableAutoRange(x=auto[0], y=auto[1])
        self.vb.updateAutoRange()

    def go(self, state: tuple):
        """Change the view so that it can be undone."""
        self._settled()
        self.past = [*self.past, self.before][-KEEP:]
        self._go(state)
        self._settled()

    def undo(self):
        self._settled()
        if self.past:
            self._go(self.past.pop())
            self.manual = False
            self._settled()

    def fit(self):
        """Both axes to everything that is drawn."""
        xs, ys = [], []
        for _, x, y in self.curves():
            ok = np.isfinite(x) & np.isfinite(y) & ((x > 0) | (not self.log))
            if np.any(ok):
                xs += [np.min(x[ok]), np.max(x[ok])]
                ys += [np.min(y[ok]), np.max(y[ok])]
        if not xs:
            self.go(self.home)
            return
        x0, x1 = (np.log10(v) if self.log else v for v in (min(xs), max(xs)))
        y0, y1 = min(ys), max(ys)
        gap = 0.04 * (y1 - y0) or 1.0
        if x1 <= x0:
            x0, x1 = x0 - 0.5, x1 + 0.5
        self.go(([[float(x0), float(x1)], [float(y0 - gap), float(y1 + gap)]], [False, False]))

    def limits(self) -> tuple[float, float, float, float]:
        (x0, x1), (y0, y1) = self.vb.viewRange()
        return (*((10.0**x0, 10.0**x1) if self.log else (x0, x1)), y0, y1)

    def set_limits(self, x0: float, x1: float, y0: float, y1: float):
        if x1 <= x0 or y1 <= y0:
            raise ValueError("each upper limit has to be above its lower one")
        if self.log:
            if x0 <= 0:
                raise ValueError("this axis is logarithmic: its limits have to be above 0")
            x0, x1 = np.log10(x0), np.log10(x1)
        self.go(([[float(x0), float(x1)], [float(y0), float(y1)]], [False, False]))

    # ---- cursors
    def positions(self) -> list[float]:
        return [10.0 ** v.value() if self.log else v.value() for v in self.lines]

    def together(self) -> list["Graph"]:
        return [g for g in self.bar.graphs if g is self or (self.share and g.share == self.share)]

    def set_cursors(self, on: bool):
        (x0, x1), _ = self.vb.viewRange()
        for g in self.together():
            g.on = on
            for line in g.lines:
                line.setVisible(on)
        if on:
            for k, line in enumerate(self.lines):
                if not x0 <= line.value() <= x1:
                    line.setValue(x0 + (x1 - x0) * (1 + k) / 3.0)
        self.bar.show_state()

    def put(self, k: int, at: float):
        """Cursor 0 or 1 to a frequency or a time."""
        self.lines[k].setValue(np.log10(at) if self.log else at)

    def nudge(self, pixels: int):
        self.lines[self.chosen].setValue(self.lines[self.chosen].value() + pixels * self.vb.viewPixelSize()[0])

    def _moved(self, k: int):
        self.chosen = k
        for g in self.together():
            if g is not self:
                g.lines[k].blockSignals(True)
                g.lines[k].setValue(self.lines[k].value())
                g.lines[k].blockSignals(False)
        self.bar.show_values()

    def readings(self) -> list[tuple[str, str, float, float]]:
        """(name, colour, value at A, value at B) of every named trace."""
        a, b = self.positions()
        return [(c.name(), colour_of(c), value_at(x, y, a, self.log), value_at(x, y, b, self.log)) for c, x, y in self.curves() if c.name()]

    def table(self) -> str:
        a, b = self.positions()
        cols = self.readings()

        def cell(v, sign=""):
            v = round(v, self.digits) + 0.0  # without a minus sign on zero
            return f"{v:{sign}.{self.digits}f}{' ' + self.y if self.y else ''}" if np.isfinite(v) else "-"

        def title(name):  # a long name takes several lines, so that more traces fit
            return "<br>".join(html.escape(v) for v in textwrap.wrap(name, 24))

        def row(name, colour, x, cells):
            tds = "".join(f"<td align='right' style='padding-left:16px'>{v}</td>" for v in cells)
            return f"<tr><td style='color:{colour}'>{name}</td><td align='right' style='padding-left:10px'>{x}</td>{tds}</tr>"

        head = "<tr><td></td><td></td>" + "".join(f"<td align='right' style='padding-left:16px; color:{c}'>{title(n)}</td>" for n, c, *_ in cols) + "</tr>"
        return ("<table cellspacing='0' cellpadding='0'>" + head + row("A", A, fmt_x(a, self.x), [cell(va) for _, _, va, _ in cols])
                + row("B", B, fmt_x(b, self.x), [cell(vb) for *_, vb in cols])
                + row("B&nbsp;-&nbsp;A", GRID_FG, fmt_dx(a, b, self.x), [cell(vb - va, "+") for _, _, va, vb in cols]) + "</table>")

    # ---- pictures
    def picture(self) -> QtGui.QImage:
        """The graph as it is on screen, twice as fine, with what it shows and the cursors' values under it."""
        parts = []
        about = self.bar.about()
        if about:
            parts.append(f"<div style='color:{GRID_FG}'>{html.escape(about)}</div>")
        if self.on and self.traces:
            parts.append(self.table())
        else:
            names = [f"<span style='color:{colour_of(c)}'>{html.escape(c.name())}</span>" for c, *_ in self.curves() if c.name()]
            if names:
                parts.append("<div>" + " &nbsp; ".join(names) + "</div>")
        r = self.item.sceneBoundingRect()
        source = QtCore.QRect(self.view.mapFromScene(r.topLeft()), self.view.mapFromScene(r.bottomRight()))
        doc = QtGui.QTextDocument()
        doc.setDefaultFont(QtGui.QFont("Segoe UI", 9))
        doc.setDefaultStyleSheet("* { color: #d6dde4; }")
        doc.setHtml("".join(parts))
        doc.setTextWidth(source.width() - 8)
        foot = int(doc.size().height()) + 4 if parts else 0
        img = QtGui.QImage(source.width() * SCALE, (source.height() + foot) * SCALE, QtGui.QImage.Format_RGB32)
        img.fill(QtGui.QColor(BG))
        p = QtGui.QPainter(img)
        p.setRenderHints(QtGui.QPainter.Antialiasing | QtGui.QPainter.TextAntialiasing)
        self.view.render(p, QtCore.QRectF(0, 0, img.width(), source.height() * SCALE), source)
        p.scale(SCALE, SCALE)
        p.translate(4, source.height())
        ctx = QtGui.QAbstractTextDocumentLayout.PaintContext()
        ctx.palette.setColor(QtGui.QPalette.Text, QtGui.QColor("#d6dde4"))
        doc.documentLayout().draw(p, ctx)
        p.end()
        return img


class LimitsDialog(QtWidgets.QDialog):
    def __init__(self, parent, graph: Graph):
        super().__init__(parent)
        self.graph = graph
        self.setWindowTitle(f"Limits{': ' + graph.name if graph.name else ''}")
        f = QtWidgets.QFormLayout(self)
        self.boxes = []
        unit_y = graph.y or graph.item.getAxis("left").labelText
        for (text, unit), pair in zip((("Horizontal", graph.x), ("Vertical", unit_y)), (graph.limits()[:2], graph.limits()[2:])):
            row = QtWidgets.QHBoxLayout()
            for k, v in enumerate(pair):
                e = QtWidgets.QLineEdit(f"{v:.5g}")
                e.setMinimumWidth(90)
                self.boxes.append(e)
                if k:
                    row.addWidget(QtWidgets.QLabel("to"))
                row.addWidget(e)
            row.addWidget(QtWidgets.QLabel(unit))
            f.addRow(text, row)
        self.lbl = QtWidgets.QLabel("")
        self.lbl.setStyleSheet(f"color: {BAD};")
        f.addRow(self.lbl)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.apply)
        buttons.rejected.connect(self.reject)
        f.addRow(buttons)

    def apply(self):
        try:
            v = [float(e.text().replace(",", ".")) for e in self.boxes]
            if not np.all(np.isfinite(v)):
                raise ValueError
        except ValueError:
            self.lbl.setText("Each limit has to be a number.")
            return
        try:
            self.graph.set_limits(*v)
        except ValueError as err:
            self.lbl.setText(str(err)[0].upper() + str(err)[1:] + ".")
            return
        self.accept()


class GraphBar(QtWidgets.QWidget):
    folder: Path | None = None  # where the last picture went

    def __init__(self, about=lambda: "", parent=None):
        super().__init__(parent)
        self.about = about  # what the graphs show just now, for a picture's caption
        self.graphs: list[Graph] = []
        self.active: Graph | None = None
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(4, 2, 4, 2)
        lay.setSpacing(2)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(6)
        self.cb_graph = QtWidgets.QComboBox()
        self.cb_graph.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToContents)
        self.cb_graph.setToolTip("The graph these controls act on. Clicking a graph chooses it too.")
        self.cb_graph.activated.connect(lambda k: self.choose(self.cb_graph.itemData(k)))
        self.chk = QtWidgets.QCheckBox("Cursors")
        self.chk.setToolTip("Two cursors, A and B, and a table of what the traces read there. Drag them, or click the graph and use\n"
                            "the Left and Right keys: Shift makes ten steps, A and B choose the cursor. Key: C")
        self.chk.clicked.connect(lambda on: self.active and self.active.set_cursors(on))
        self.btn_undo = self._button("Undo zoom", "Back to the view before. Key: Ctrl+Z", lambda: self.active.undo())
        self.btn_fit = self._button("Fit", "Both axes to all of the data. Key: F", lambda: self.active.fit())
        self.btn_reset = self._button("Reset", "The view this graph was drawn with", lambda: self.active.go(self.active.home))
        self.btn_limits = self._button("Limits...", "Type the ends of both axes", self._limits_dialog)
        self.lbl_smooth = QtWidgets.QLabel("Smoothing")
        self.cb_smooth = QtWidgets.QComboBox()
        self.cb_smooth.activated.connect(self._smoothing_chosen)
        self.btn_picture = self._button("Picture", "This graph with the cursors' values, twice as fine as on screen", None)
        menu = QtWidgets.QMenu(self.btn_picture)
        menu.addAction("Save picture...").triggered.connect(self._picture_dialog)
        menu.addAction("Copy picture").triggered.connect(self.copy_picture)
        self.btn_picture.setMenu(menu)
        for w in (self.cb_graph, self.chk, self.btn_undo, self.btn_fit, self.btn_reset, self.btn_limits, self.lbl_smooth, self.cb_smooth, self.btn_picture):
            row.addWidget(w)
        self.lbl_said = QtWidgets.QLabel("")
        self.lbl_said.setStyleSheet(f"color: {DIM};")
        self.lbl_said.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        row.addWidget(self.lbl_said, 1)
        lay.addLayout(row)
        self.values = QtWidgets.QLabel("")
        self.values.setTextFormat(QtCore.Qt.RichText)
        self.values.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.values.setStyleSheet("font-family: Consolas, 'Cascadia Mono', monospace; font-size: 12px;")
        self.values.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        lay.addWidget(self.values)
        self.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)

    def _button(self, text: str, tip: str, job) -> QtWidgets.QPushButton:
        b = QtWidgets.QPushButton(text)
        b.setAutoDefault(False)
        b.setStyleSheet("padding: 2px 8px;")
        b.setToolTip(tip)
        if job:
            b.clicked.connect(lambda: self.active and job())
        return b

    # ---- its graphs
    def add(self, plot, name: str = "", x: str = "Hz", y: str = "dB", digits: int = 1, view=None, smooth=None, share: str = "", cursors=None,
            traces: bool = True) -> Graph:
        """`plot`: a PlotWidget, or a PlotItem with the `view` it is in. `x` is its unit: Hz, s, ms or us.

        `smooth`: (choices as (text, 1/fraction), the one it starts with, what to call with a new one).
        Graphs with the same `share` move their cursors together. `cursors`: two lines the plot already has.
        Without `traces` (a map) there is nothing for cursors to read, and none are offered."""
        item, view = (plot.getPlotItem(), plot) if isinstance(plot, pg.PlotWidget) else (plot, view)
        g = Graph(self, item, view, name, x, y, digits, smooth, share, cursors, traces)
        self.graphs.append(g)
        view.installEventFilter(self)
        view.viewport().installEventFilter(self)
        if self.active is None:
            self.active = g
        self.update_list()
        return g

    def of(self, plot) -> Graph:
        item = plot.getPlotItem() if isinstance(plot, pg.PlotWidget) else plot
        return next(g for g in self.graphs if g.item is item)

    def update_list(self):
        """After a graph was added, or swapped for another."""
        here = [g for g in self.graphs if g.on_screen()]
        if here and self.active not in here:
            self.active = here[0]
        self.cb_graph.clear()
        for g in here:
            self.cb_graph.addItem(g.name, g)
        self.cb_graph.setVisible(len(here) > 1)
        self.choose(self.active)

    def choose(self, g: Graph):
        self.active = g
        many = self.cb_graph.count() > 1
        for o in self.graphs:
            o.vb.setBorder(pg.mkPen("#6b7a88") if many and o is g else None)
        self.cb_graph.setCurrentIndex(next((k for k in range(self.cb_graph.count()) if self.cb_graph.itemData(k) is g), -1))
        for w in (self.lbl_smooth, self.cb_smooth):
            w.setVisible(g.smooth is not None)
        if g.smooth:
            self.cb_smooth.clear()
            self.cb_smooth.addItems([t for t, _ in g.smooth[0]])
            self.cb_smooth.setCurrentIndex([v for _, v in g.smooth[0]].index(g.smoothing))
        self.chk.setVisible(g.traces)
        self.lbl_said.setText("")
        self.show_state()

    def fresh(self):
        """Call this when new data has been drawn."""
        for g in self.graphs:
            g.fresh()
        self.show_state()

    def show_state(self):
        g = self.active
        if g is None:
            return
        self.chk.setChecked(g.on)
        self.btn_undo.setEnabled(bool(g.past))
        self.show_values()

    def show_values(self):
        g = self.active
        show = g is not None and g.on and g.traces
        self.values.setVisible(show)
        if show:
            self.values.setText(g.table())

    # ---- what the controls do
    def _smoothing_chosen(self, k: int):
        g = self.active
        g.smoothing = g.smooth[0][k][1]
        g.smooth[2](g.smoothing)
        self.show_values()

    def _limits_dialog(self):
        LimitsDialog(self.window(), self.active).exec()

    def picture_name(self) -> str:
        name = " ".join(v for v in (self.active.name, self.about()) if v) or "graph"
        return " ".join(re.sub(r"[^\w\-+., ]+", " ", name).split())[:80] + datetime.now().strftime(" %Y%m%d_%H%M%S.png")

    def _picture_dialog(self):
        start = GraphBar.folder or Path(QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.PicturesLocation))
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self.window(), "Save picture", str(start / self.picture_name()), "Pictures (*.png)")
        if path:
            self.save_picture(Path(path))

    def save_picture(self, path: Path) -> bool:
        ok = self.active.picture().save(str(path))
        if ok:
            GraphBar.folder = path.parent
        self.lbl_said.setText(f"Saved {path.name}" if ok else f"{path.name} could not be written")
        return ok

    def copy_picture(self):
        QtWidgets.QApplication.clipboard().setImage(self.active.picture())
        self.lbl_said.setText("Copied")

    # ---- the graphs' mouse and keys
    def eventFilter(self, obj, event):
        kind = event.type()
        if kind in (QtCore.QEvent.MouseButtonPress, QtCore.QEvent.Wheel):
            for g in self.graphs:
                if obj is g.view.viewport() and g.on_screen() and g.item.sceneBoundingRect().contains(g.view.mapToScene(event.position().toPoint())):
                    if g is not self.active:
                        self.choose(g)
                    break
        elif kind == QtCore.QEvent.KeyPress and self.active is not None and obj is self.active.view and self._key(event):
            return True
        return False

    def _key(self, event) -> bool:
        g, key = self.active, event.key()
        many = 10 if event.modifiers() & QtCore.Qt.ShiftModifier else 1
        if key == QtCore.Qt.Key_Z and event.modifiers() & QtCore.Qt.ControlModifier:
            g.undo()
        elif event.modifiers() & (QtCore.Qt.ControlModifier | QtCore.Qt.AltModifier):
            return False
        elif key == QtCore.Qt.Key_F:
            g.fit()
        elif key == QtCore.Qt.Key_C and g.traces:
            g.set_cursors(not g.on)
        elif g.on and key in (QtCore.Qt.Key_A, QtCore.Qt.Key_B):
            g.chosen = int(key == QtCore.Qt.Key_B)
        elif g.on and key in (QtCore.Qt.Key_Left, QtCore.Qt.Key_Right):
            g.nudge(many if key == QtCore.Qt.Key_Right else -many)
        else:
            return False
        return True


def page(view, bar: GraphBar) -> QtWidgets.QWidget:
    """Graphs with their bar under them, as one widget."""
    w = QtWidgets.QWidget()
    lay = QtWidgets.QVBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(0)
    lay.addWidget(view, 1)
    lay.addWidget(bar)
    return w
