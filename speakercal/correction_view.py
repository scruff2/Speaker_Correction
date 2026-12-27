"""Correction viewer: the gain of each correction against frequency.

Shows what a correction does to the original file: how many decibels it adds
or takes away at each frequency. Several corrections can be overlaid, for
example the left and the right speaker's, each in its own colour. The list on
the left is also the key: each entry is written in the colour of its curve.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from .correct import Correction, list_corrections
from .graph_bar import GraphBar
from .ui_common import BG, CH1, CH2, DIM, GOOD, RES, WARN, set_log_freq_ticks

COLOURS = (WARN, CH2, GOOD, RES, CH1, "#ffffff", "#b48cff", "#ff8a5c")
F_LO, F_HI = 20.0, 20000.0


def fmt_freq(hz: float) -> str:
    return f"{hz / 1000.0:.2f} kHz" if hz >= 1000.0 else f"{hz:.0f} Hz"


def same_correction(a: Correction | None, b: Correction | None) -> bool:
    """Whether two corrections hold the same curve (one may be a saved copy of the other)."""
    if a is None or b is None:
        return False
    return len(a.gain_db) == len(b.gain_db) and bool(np.allclose(a.gain_db, b.gain_db, atol=1e-9))


def entries(in_hand: Correction | None, applied: Correction | None, saved: list[Correction]) -> list[dict]:
    """What the viewer lists, in order, without showing one correction twice.

    The correction in hand and the one the run on screen was played through
    come first and are ticked; saved corrections follow, unticked unless they
    are one of those two.
    """
    out: list[dict] = []

    def role_of(c: Correction) -> str:
        roles = []
        if same_correction(c, in_hand):
            roles.append("in hand")
        if same_correction(c, applied):
            roles.append("applied in this run")
        return ", ".join(roles)

    seen: list[Correction] = []
    for c in [x for x in (in_hand, applied) if x is not None] + list(saved):
        if any(same_correction(c, s) for s in seen):
            # Prefer the saved copy's details (it has a file name) over an unsaved duplicate.
            if c.path:
                for e in out:
                    if same_correction(e["correction"], c) and not e["correction"].path:
                        e["correction"] = c
            continue
        seen.append(c)
        role = role_of(c)
        out.append({"correction": c, "role": role, "ticked": bool(role)})
    return out


class CorrectionViewer(QtWidgets.QDialog):
    """A window of its own, so it can be made large and left open beside the front panel."""

    def __init__(self, parent, folder: Path, in_hand: Correction | None = None, applied: Correction | None = None,
                 trim_db: float | None = None):
        super().__init__(parent)
        self.setWindowTitle("Corrections: gain against frequency")
        self.setWindowFlag(QtCore.Qt.WindowMaximizeButtonHint, True)
        self.folder = Path(folder)
        self.items: list[dict] = []
        self.curves: list = []

        lay = QtWidgets.QHBoxLayout(self)
        side = QtWidgets.QVBoxLayout()
        side.addWidget(QtWidgets.QLabel("Tick the corrections to show"))
        self.lst = QtWidgets.QListWidget()
        self.lst.setMinimumWidth(250)
        self.lst.setWordWrap(True)
        side.addWidget(self.lst, 1)
        self.chk_before = QtWidgets.QCheckBox("Measured response (dashed)")
        self.chk_before.setToolTip("The response each correction was designed from, relative to its target level.\n"
                                   "The correction is its mirror image, within the limits.")
        self.chk_limits = QtWidgets.QCheckBox("Band and limits")
        self.chk_limits.setChecked(True)
        self.chk_limits.setToolTip("Shade the band the first ticked correction acts in, and mark its boost and cut limits.")
        side.addWidget(self.chk_before)
        side.addWidget(self.chk_limits)
        self.txt = QtWidgets.QLabel("")
        self.txt.setWordWrap(True)
        self.txt.setStyleSheet(f"color: {DIM};")
        self.txt.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        side.addWidget(self.txt)
        holder = QtWidgets.QWidget()
        holder.setLayout(side)
        holder.setMaximumWidth(330)
        lay.addWidget(holder)

        right = QtWidgets.QVBoxLayout()
        self.plot = pg.PlotWidget(background=BG)
        p = self.plot.getPlotItem()
        p.setLogMode(x=True, y=False)
        set_log_freq_ticks(p)
        p.setLabel("bottom", "frequency (Hz)")
        p.setLabel("left", "correction gain (dB)")
        p.showGrid(x=True, y=True, alpha=0.25)
        for side_name in ("left", "bottom"):
            p.getAxis(side_name).enableAutoSIPrefix(False)
        p.setXRange(np.log10(F_LO), np.log10(F_HI), padding=0)
        self.zero = pg.InfiniteLine(pos=0.0, angle=0, pen=pg.mkPen("#d6dde4", width=1))
        p.addItem(self.zero)
        self.band = pg.LinearRegionItem([np.log10(200.0), np.log10(8000.0)], movable=False,
                                        brush=pg.mkBrush(255, 255, 255, 14), pen=pg.mkPen(None))
        self.band.setZValue(-10)
        p.addItem(self.band)
        self.lim_hi = pg.InfiniteLine(angle=0, pen=pg.mkPen(DIM, style=QtCore.Qt.DotLine))
        self.lim_lo = pg.InfiniteLine(angle=0, pen=pg.mkPen(DIM, style=QtCore.Qt.DotLine))
        p.addItem(self.lim_hi)
        p.addItem(self.lim_lo)
        self.cursor = pg.InfiniteLine(angle=90, pen=pg.mkPen("#ffffff", style=QtCore.Qt.DashLine))
        self.cursor.setVisible(False)
        p.addItem(self.cursor)
        right.addWidget(self.plot, 1)
        self.graphs = GraphBar(lambda: "Corrections")
        self.graphs.add(self.plot)
        right.addWidget(self.graphs)
        self.readout = QtWidgets.QLabel("Move the pointer over the plot to read the gain at a frequency.")
        self.readout.setObjectName("value")
        self.readout.setTextFormat(QtCore.Qt.RichText)
        self.readout.setWordWrap(True)
        right.addWidget(self.readout)
        lay.addLayout(right, 1)

        self.note = ""
        if applied is not None and trim_db is not None:
            self.note = (f"The run on screen was also turned down by {abs(trim_db):.1f} dB overall (its level trim), "
                         "on top of the curve shown.")
        self.lst.itemChanged.connect(lambda _: self.redraw())
        self.lst.currentRowChanged.connect(lambda _: self._describe())
        self.chk_before.toggled.connect(lambda _: self.redraw())
        self.chk_limits.toggled.connect(lambda _: self.redraw())
        self.proxy = pg.SignalProxy(p.scene().sigMouseMoved, rateLimit=30, slot=self._moved)
        self.lst.setMinimumHeight(110)
        self.setMinimumSize(860, 520)  # below this the list and the options would crowd each other
        self.resize(1000, 560)
        self.refresh(in_hand, applied)

    # ----------------------------------------------------------------- data
    def refresh(self, in_hand: Correction | None, applied: Correction | None):
        """Rebuild the list from the corrections folder and the two corrections the front panel holds."""
        self.items = entries(in_hand, applied, list_corrections(self.folder))
        if self.items and not any(e["ticked"] for e in self.items):
            self.items[0]["ticked"] = True  # nothing in hand: show the newest
        self.lst.blockSignals(True)
        self.lst.clear()
        for k, e in enumerate(self.items):
            c = e["correction"]
            e["colour"] = COLOURS[k % len(COLOURS)]
            text = c.title + (f"\n{e['role']}" if e["role"] else "")
            it = QtWidgets.QListWidgetItem(text)
            it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.Checked if e["ticked"] else QtCore.Qt.Unchecked)
            it.setForeground(QtGui.QBrush(QtGui.QColor(e["colour"])))
            it.setToolTip(c.describe())
            self.lst.addItem(it)
        self.lst.blockSignals(False)
        if self.items:
            self.lst.setCurrentRow(next((k for k, e in enumerate(self.items) if e["ticked"]), 0))
        self.redraw()

    def shown(self) -> list[dict]:
        return [e for k, e in enumerate(self.items) if self.lst.item(k).checkState() == QtCore.Qt.Checked]

    # -------------------------------------------------------------- display
    def redraw(self):
        p = self.plot.getPlotItem()
        for c in self.curves:
            p.removeItem(c)
        self.curves = []
        shown = self.shown()
        lo, hi = -3.0, 3.0
        for e in shown:
            c = e["correction"]
            sel = (c.f >= F_LO) & (c.f <= F_HI)
            self.curves.append(p.plot(c.f[sel], c.gain_db[sel], pen=pg.mkPen(e["colour"], width=2), name=c.label or c.name))
            lo, hi = min(lo, float(np.min(c.gain_db[sel]))), max(hi, float(np.max(c.gain_db[sel])))
            if self.chk_before.isChecked():
                # Only where the correction acts (the band and its fade-out), so that the steep
                # fall of the response outside it does not take over the scale.
                inb = sel & (c.f >= c.band[0] / 2**0.5) & (c.f <= c.band[1] * 2**0.5)
                dev = c.before_db[inb] - c.target_db - (0.0 if c.shape_db is None else c.shape_db[inb])
                self.curves.append(p.plot(c.f[inb], dev, pen=pg.mkPen(e["colour"], width=1, style=QtCore.Qt.DashLine),
                                          name=f"{c.label or c.name}, before"))
                lo, hi = min(lo, float(np.min(dev))), max(hi, float(np.max(dev)))
        first = shown[0]["correction"] if shown else None
        limits = self.chk_limits.isChecked() and first is not None
        for item in (self.band, self.lim_hi, self.lim_lo):
            item.setVisible(limits)
        if limits:
            self.band.setRegion([np.log10(first.band[0]), np.log10(first.band[1])])
            self.lim_hi.setValue(first.max_boost_db)
            self.lim_lo.setValue(-first.max_cut_db)
            hi = max(hi, first.max_boost_db)
        margin = max(1.0, 0.08 * (hi - lo))
        p.setYRange(lo - margin, hi + margin, padding=0)
        self.graphs.fresh()
        self._describe()

    def _describe(self):
        k = self.lst.currentRow()
        if not self.items:
            self.txt.setText("No corrections yet. Run a music measurement, then press Design from this run.")
            return
        c = self.items[max(k, 0)]["correction"]
        self.txt.setText(c.describe() + (f"\n\n{self.note}" if self.note else ""))

    def gains_at(self, hz: float) -> list[tuple[dict, float]]:
        return [(e, float(e["correction"].gain_at(np.array([hz]))[0])) for e in self.shown()]

    def _moved(self, event):
        pos = event[0]
        vb = self.plot.getPlotItem().vb
        if not self.plot.sceneBoundingRect().contains(pos):
            return
        x = vb.mapSceneToView(pos).x()
        hz = float(10.0 ** x)
        if not (F_LO <= hz <= F_HI):
            return
        self.cursor.setVisible(True)
        self.cursor.setValue(x)
        parts = [f"<span style='color:{e['colour']}'>{e['correction'].label or e['correction'].name}: {g:+.1f} dB</span>"
                 for e, g in self.gains_at(hz)]
        self.readout.setText(f"{fmt_freq(hz)} &nbsp; " + " &nbsp; ".join(parts))
