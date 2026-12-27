"""Compare measurements: any number of sweeps and text curves (from REW, for example) on one plot."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from .compare import SMOOTHING, Trace, difference, export_for_rew, level_in, load_trace, trace_of
from .correction_view import COLOURS, fmt_freq
from .graph_bar import GraphBar, value_at
from .ui_common import BAD, CAPTURE_DIR, DIM, GOOD, JobRunner, freq_plot



class CompareWindow(QtWidgets.QDialog, JobRunner):
    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.setWindowTitle("Compare measurements")
        self.setWindowFlag(QtCore.Qt.WindowMaximizeButtonHint, True)
        self.traces: list[Trace] = []
        self.export_dir = CAPTURE_DIR.parent / "rew"
        lay = QtWidgets.QHBoxLayout(self)

        side = QtWidgets.QVBoxLayout()
        hint = QtWidgets.QLabel("Tick what to show. The highlighted one is the reference.")
        hint.setWordWrap(True)
        side.addWidget(hint)
        self.lst = QtWidgets.QListWidget()
        self.lst.setWordWrap(True)
        side.addWidget(self.lst, 1)
        self.btn_screen = QtWidgets.QPushButton("Add the sweep on screen")
        self.btn_add = QtWidgets.QPushButton("Add files...")
        self.btn_add.setToolTip("Sweeps of ours (.npz), or text curves from REW or another program: in REW,\n"
                                "File > Export > Export measurement as text.")
        self.btn_remove = QtWidgets.QPushButton("Remove the highlighted one")
        self.btn_export = QtWidgets.QPushButton("Export the highlighted one for REW...")
        self.btn_export.setToolTip("Writes the sweep as an impulse response (.wav) and as a curve (.txt).\n"
                                   "In REW: File > Import, then Import impulse response or Import frequency response.")
        for b in (self.btn_screen, self.btn_add, self.btn_remove, self.btn_export):
            side.addWidget(b)
        f = QtWidgets.QFormLayout()
        self.cb_smooth = QtWidgets.QComboBox()
        self.cb_smooth.addItems([t for t, _ in SMOOTHING])
        self.cb_smooth.setCurrentIndex(1)
        f.addRow("Smoothing", self.cb_smooth)
        self.sp_lo = QtWidgets.QDoubleSpinBox(minimum=20, maximum=5000, value=win.sweep.sp_lo.value(), decimals=0, suffix=" Hz")
        self.sp_hi = QtWidgets.QDoubleSpinBox(minimum=100, maximum=20000, value=win.sweep.sp_hi.value(), decimals=0, suffix=" Hz")
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.sp_lo)
        row.addWidget(QtWidgets.QLabel("to"))
        row.addWidget(self.sp_hi)
        f.addRow("Band", row)
        side.addLayout(f)
        self.chk_align = QtWidgets.QCheckBox("Same level inside the Band")
        self.chk_align.setChecked(True)
        self.chk_align.setToolTip("Moves every curve up or down to the same mean level in the Band.\n"
                                  "Untick it to see differences in loudness. Levels from different programs are not comparable.")
        side.addWidget(self.chk_align)
        self.lbl_status = QtWidgets.QLabel("")
        self.lbl_status.setWordWrap(True)
        side.addWidget(self.lbl_status)
        holder = QtWidgets.QWidget()
        holder.setLayout(side)
        holder.setFixedWidth(310)
        lay.addWidget(holder)

        right = QtWidgets.QVBoxLayout()
        self.plot = freq_plot("level (dB)")
        self.diff = freq_plot("difference (dB)", "Difference from the reference")
        self.diff.setXLink(self.plot)
        self.curves: list = []
        self.regions = []
        for w in (self.plot, self.diff):
            reg = pg.LinearRegionItem([2.3, 3.9], movable=False, brush=pg.mkBrush(255, 255, 255, 14), pen=pg.mkPen(None))
            reg.setZValue(-10)
            w.addItem(reg)
            self.regions.append(reg)
        self.diff.addItem(pg.InfiniteLine(pos=0.0, angle=0, pen=pg.mkPen("#d6dde4", width=1)))
        right.addWidget(self.plot, 3)
        right.addWidget(self.diff, 2)
        self.graphs = GraphBar(lambda: f"{self.cb_smooth.currentText()} smoothing" if self.cb_smooth.currentIndex() < len(SMOOTHING) - 1 else "not smoothed")
        self.graphs.add(self.plot, "Level", share="compare")
        self.graphs.add(self.diff, "Difference", share="compare")
        right.addWidget(self.graphs)
        self.readout = QtWidgets.QLabel("Move the pointer over a plot to read the levels.")
        self.readout.setTextFormat(QtCore.Qt.RichText)
        self.readout.setWordWrap(True)
        right.addWidget(self.readout)
        lay.addLayout(right, 1)

        self.btn_screen.clicked.connect(self.add_from_screen)
        self.btn_add.clicked.connect(self._add_dialog)
        self.btn_remove.clicked.connect(self.remove_current)
        self.btn_export.clicked.connect(self._export_dialog)
        self.lst.itemChanged.connect(lambda _: self.redraw())
        self.lst.currentRowChanged.connect(lambda _: self.redraw())
        self.cb_smooth.currentIndexChanged.connect(lambda _: self.redraw())
        self.sp_lo.valueChanged.connect(lambda _: self.redraw())
        self.sp_hi.valueChanged.connect(lambda _: self.redraw())
        self.chk_align.toggled.connect(lambda _: self.redraw())
        self.proxies = [pg.SignalProxy(w.scene().sigMouseMoved, rateLimit=30, slot=lambda e, w=w: self._moved(w, e[0]))
                        for w in (self.plot, self.diff)]
        self.setMinimumSize(900, 580)
        self.resize(1150, 740)
        self.redraw()

    # ---------------------------------------------------------------- traces
    def add(self, traces: list[Trace]):
        self.lst.blockSignals(True)
        for t in traces:
            self.traces.append(t)
            it = QtWidgets.QListWidgetItem(f"{t.name}\n{t.about}")
            it.setToolTip(t.path)
            it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.Checked)
            self.lst.addItem(it)
        if self.lst.currentRow() < 0 and self.traces:
            self.lst.setCurrentRow(0)
        self.lst.blockSignals(False)
        self.say(f"{len(traces)} added", GOOD)
        self.redraw()

    def add_from_screen(self):
        rep = self.win.sweep.report
        if rep is None:
            self.say("There is no sweep on screen: run or load one in Sweep mode.", BAD)
            return
        self.add([trace_of(rep)])

    def _add_dialog(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Add measurements", str(CAPTURE_DIR),
                                                          "Measurements (sweep_*.npz *.txt *.frd *.csv);;All files (*)")
        if paths:
            self.add_files([Path(p) for p in paths])

    def add_files(self, paths: list[Path]):
        self.start_job(lambda: [load_trace(p) for p in paths], f"Loading {len(paths)} ...", self.add, (self.btn_add, self.btn_screen))

    def remove_current(self):
        k = self.lst.currentRow()
        if k >= 0:
            del self.traces[k]
            self.lst.takeItem(k)
            self.redraw()

    def _export_dialog(self):
        t = self.current()
        if t is None or t.report is None:
            self.say("Highlight one of our own sweeps to export it.", BAD)
            return
        self.export_dir.mkdir(exist_ok=True)
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder for the REW files", str(self.export_dir))
        if folder:
            self.export_dir = Path(folder)
            self.export_current()

    def export_current(self):
        try:
            out = export_for_rew(self.current().report, self.export_dir, self.current().name)
        except OSError as err:
            self.say(f"Not written: {err}", BAD)
            return
        self.say(f"Written to {self.export_dir}: {out['wav'].name} and {out['text'].name}", GOOD)

    def current(self) -> Trace | None:
        k = self.lst.currentRow()
        return self.traces[k] if 0 <= k < len(self.traces) else None

    # --------------------------------------------------------------- display
    def redraw(self):
        for w, c in self.curves:
            w.removeItem(c)
        self.curves, self.shown = [], []
        band = (self.sp_lo.value(), max(self.sp_hi.value(), self.sp_lo.value() * 1.1))
        for reg in self.regions:
            reg.setRegion([np.log10(v) for v in band])
        fraction, align, ref = SMOOTHING[self.cb_smooth.currentIndex()][1], self.chk_align.isChecked(), self.current()
        lo, hi, dhi = 1e9, -1e9, 3.0
        base = None  # not aligned: everything is drawn against the reference's level
        if ref is not None:
            base = level_in(*ref.curve(fraction), band)
        self.lst.blockSignals(True)
        for k, t in enumerate(self.traces):
            it, colour = self.lst.item(k), COLOURS[k % len(COLOURS)]
            it.setForeground(QtGui.QBrush(QtGui.QColor(colour)))
            text = f"{t.name}\n{t.about}"
            if it.checkState() == QtCore.Qt.Checked:
                g, db = t.curve(fraction)
                db = db - (level_in(g, db, band) if align or base is None else base)
                pen = pg.mkPen(colour, width=3 if t is ref else 1.5)
                self.curves.append((self.plot, self.plot.plot(g, db, pen=pen, connect="finite", name=t.name)))
                inb = (g >= band[0]) & (g <= band[1]) & np.isfinite(db)
                if np.any(inb):
                    lo, hi = min(lo, float(np.min(db[inb]))), max(hi, float(np.max(db[inb])))
                d = np.zeros_like(db)
                if t is not ref and ref is not None:
                    g, d, rms = difference(t, ref, band, fraction, align)
                    self.curves.append((self.diff, self.diff.plot(g, d, pen=pg.mkPen(colour, width=1.5), connect="finite", name=t.name)))
                    v = np.abs(d[inb & np.isfinite(d)])
                    dhi = max(dhi, float(np.max(v)) if len(v) else 0.0)
                    text += f"\n{rms:.2f} dB rms from the reference"
                self.shown.append((t, colour, g, db, d))
            it.setText(text)
        self.lst.blockSignals(False)
        if hi > lo:
            self.plot.setYRange(lo - 3, hi + 3, padding=0)
        self.diff.setYRange(-1.1 * dhi, 1.1 * dhi, padding=0)
        self.graphs.fresh()

    def _moved(self, w, pos):
        if not w.sceneBoundingRect().contains(pos):
            return
        hz = float(10.0 ** w.getPlotItem().vb.mapSceneToView(pos).x())
        if 20.0 <= hz <= 20000.0:
            self.read_at(hz)

    def read_at(self, hz: float):
        parts = []
        for t, colour, g, db, d in self.shown:
            level = value_at(g, db, hz, log=True)
            if np.isfinite(level):
                parts.append(f"<span style='color:{colour}'>{t.name}: {level:+.1f} dB"
                             + ("" if t is self.current() else f" ({value_at(g, d, hz, log=True):+.1f})") + "</span>")
        self.readout.setText(f"{fmt_freq(hz)} &nbsp; " + (" &nbsp; ".join(parts) or f"<span style='color:{DIM}'>nothing measured here</span>"))

    def closeEvent(self, event):
        if self.busy():
            self.worker.wait()
        super().closeEvent(event)
