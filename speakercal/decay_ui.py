"""Decay: a map of how each frequency rings, and decay times, for one sweep or for two laid over each other."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from .compare import trace_of
from .correction_view import fmt_freq
from .decay import Decay, of_sweep
from .sweep import load_sweep_capture
from .graph_bar import GraphBar
from .ui_common import BAD, BG, CAPTURE_DIR, CH2, DIM, GOOD, JobRunner, WARN, freq_plot

ONE, TWO = CH2, WARN
RANGE_DB = 40.0


class DecayWindow(QtWidgets.QDialog, JobRunner):
    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.setWindowTitle("Decay")
        self.setWindowFlag(QtCore.Qt.WindowMaximizeButtonHint, True)
        self.traces: list[Decay] = []  # at most two
        lay = QtWidgets.QVBoxLayout(self)
        row = QtWidgets.QHBoxLayout()
        self.btn_screen = QtWidgets.QPushButton("Use the sweep on screen")
        self.btn_load = QtWidgets.QPushButton("Load a sweep...")
        self.btn_second = QtWidgets.QPushButton("Compare with...")
        self.btn_second.setToolTip("A second sweep, for example from before panels were put up. Its decay times are drawn in amber.")
        self.cb_map = QtWidgets.QComboBox()
        self.cb_map.addItems(["Each frequency from its own peak", "All from the loudest"])
        self.cb_map.setToolTip("From its own peak: compares how long frequencies ring.\nFrom the loudest: shows what is left to hear.")
        self.cb_which = QtWidgets.QComboBox()
        self.cb_which.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToContents)
        for w in (self.btn_screen, self.btn_load, self.btn_second, QtWidgets.QLabel("Map"), self.cb_which, self.cb_map):
            row.addWidget(w)
        row.addStretch(1)
        lay.addLayout(row)

        self.map = pg.GraphicsLayoutWidget()
        self.map.setBackground(BG)
        self.p_map = self.map.addPlot(row=0, col=0)
        self.p_map.setLabel("bottom", "frequency (Hz)")
        self.p_map.setLabel("left", "time after the direct sound (ms)")
        self.p_map.invertY(True)
        ticks = [(np.log10(v), f"{v:g}" if v < 1000 else f"{v / 1000:g}k")
                 for v in (31.5, 50, 63, 100, 125, 200, 250, 500, 1000, 2000, 4000, 8000)]
        self.p_map.getAxis("bottom").setTicks([ticks])
        self.img = pg.ImageItem()
        self.p_map.addItem(self.img)
        self.bar = pg.ColorBarItem(values=(-RANGE_DB, 0), colorMap=pg.colormap.get("inferno"), label="level (dB)", interactive=False)
        self.bar.setImageItem(self.img, insert_in=self.p_map)
        lay.addWidget(self.map, 3)

        self.plot = freq_plot("decay time (s)", f"<span style='color:#d6dde4'>Time to fall 60 dB:</span> <span style='color:{ONE}'>this sweep</span>"
                                                f" &nbsp;<span style='color:{TWO}'>compared with</span> &nbsp;<span style='color:{DIM}'>dashed: early decay</span>")
        self.curves: list = []
        lay.addWidget(self.plot, 2)
        self.graphs = GraphBar(lambda: ", ".join(d.name for d in self.traces))
        self.graphs.add(self.plot, "Decay time", y="s", digits=2)
        self.graphs.add(self.p_map, "Map", y="ms", view=self.map, traces=False)
        lay.addWidget(self.graphs)
        self.note = QtWidgets.QLabel("")
        self.note.setWordWrap(True)
        self.note.setTextFormat(QtCore.Qt.RichText)
        lay.addWidget(self.note)
        self.lbl_status = QtWidgets.QLabel("Load a sweep")
        self.lbl_status.setWordWrap(True)
        lay.addWidget(self.lbl_status)

        self.btn_screen.clicked.connect(self.add_from_screen)
        self.btn_load.clicked.connect(lambda: self._load_dialog(False))
        self.btn_second.clicked.connect(lambda: self._load_dialog(True))
        self.cb_map.currentIndexChanged.connect(lambda _: self.draw_map())
        self.cb_which.currentIndexChanged.connect(lambda _: self.draw_map())
        self.proxy = pg.SignalProxy(self.p_map.scene().sigMouseMoved, rateLimit=30, slot=lambda e: self._moved(e[0]))
        self.setMinimumSize(820, 620)
        self.resize(1050, 800)

    # ---------------------------------------------------------------- sweeps
    @staticmethod
    def _decay(rep) -> Decay:
        t = trace_of(rep)
        return of_sweep(rep, t.name, t.about)

    def add_from_screen(self):
        rep = self.win.sweep.report
        if rep is None:
            self.say("There is no sweep on screen: run or load one in Sweep mode.", BAD)
            return
        self.put(self._decay(rep), False)

    def _load_dialog(self, second: bool):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load a sweep", str(CAPTURE_DIR), "Sweeps (sweep_*.npz)")
        if path:
            self.load(Path(path), second)

    def load(self, path: Path, second: bool = False):
        self.start_job(lambda: self._decay(load_sweep_capture(path)), f"Loading {path.name} ...", lambda d: self.put(d, second),
                       (self.btn_screen, self.btn_load, self.btn_second))

    def put(self, d: Decay, second: bool):
        self.traces = [self.traces[0], d] if second and self.traces else [d, *self.traces[1:]]
        self.cb_which.blockSignals(True)
        self.cb_which.clear()
        self.cb_which.addItems([t.name for t in self.traces])
        self.cb_which.setCurrentIndex(len(self.traces) - 1 if second else 0)
        self.cb_which.blockSignals(False)
        self.say(f"{d.name}: {d.about}", GOOD)
        self.draw()

    # --------------------------------------------------------------- display
    def draw(self):
        for c in self.curves:
            self.plot.removeItem(c)
        self.curves, top = [], 0.3
        for d, colour, name in zip(self.traces, (ONE, TWO), ("this sweep", "compared with")):
            self.curves.append(self.plot.plot(d.f, d.t20, pen=pg.mkPen(colour, width=2), symbol="o", symbolSize=6, symbolBrush=colour,
                                              symbolPen=None, connect="finite", name=f"{name}, T20"))
            self.curves.append(self.plot.plot(d.f, d.edt, pen=pg.mkPen(colour, width=1, style=QtCore.Qt.DashLine), connect="finite", name=f"{name}, early decay"))
            v = np.concatenate([d.t20, d.edt])
            v = v[np.isfinite(v)]
            top = max(top, float(np.max(v)) if len(v) else 0.0)
        self.plot.setYRange(0, 1.08 * top, padding=0)
        self.note.setText("<br>".join(f"<span style='color:{c}'>{self.describe(d)}</span>" for d, c in zip(self.traces, (ONE, TWO))))
        self.draw_map()

    @staticmethod
    def describe(d: Decay) -> str:
        hz, secs = d.longest()
        if not np.isfinite(secs):
            return f"{d.name}: no band falls far enough above the noise for a decay time. Raise the level or quieten the room."
        typical = d.typical()
        slow = [f"{fmt_freq(f)} {t:.2f} s" for f, t in zip(d.f, d.t20) if np.isfinite(t) and t > 1.5 * typical]
        return (f"{d.name}: {typical:.2f} s from 200 Hz to 4 kHz; longest {secs:.2f} s at {fmt_freq(hz)}"
                + (f". More than half as long again as that: {', '.join(slow)}" if slow else ""))

    def draw_map(self):
        k = self.cb_which.currentIndex()
        if not 0 <= k < len(self.traces):
            return
        d = self.traces[k]
        db = d.map_db - (np.max(d.map_db, axis=1, keepdims=True) if self.cb_map.currentIndex() == 0 else 0.0)
        show = d.map_t <= 0.5
        self.img.setImage(db[:, show], autoLevels=False, levels=(-RANGE_DB, 0))
        x, t = np.log10(d.map_f), d.map_t[show] * 1000.0
        dx, dt = (x[-1] - x[0]) / (len(x) - 1), t[1] - t[0]
        self.img.setRect(QtCore.QRectF(x[0] - dx / 2, t[0] - dt / 2, dx * len(x), dt * len(t)))
        self.p_map.setXRange(x[0] - dx / 2, x[-1] + dx / 2, padding=0)
        self.p_map.setYRange(t[0], t[-1], padding=0)
        self.shown = (d, db)
        self.graphs.fresh()

    def _moved(self, pos):
        if not self.traces or not self.p_map.sceneBoundingRect().contains(pos):
            return
        p = self.p_map.vb.mapSceneToView(pos)
        self.read_at(10.0 ** p.x(), p.y() / 1000.0)

    def read_at(self, hz: float, t: float):
        d, db = self.shown
        if d.map_f[0] <= hz <= d.map_f[-1] and d.map_t[0] <= t <= 0.5:
            i, j = int(np.argmin(np.abs(np.log(d.map_f / hz)))), int(np.argmin(np.abs(d.map_t - t)))
            self.say(f"{fmt_freq(hz)}, {1000 * t:.0f} ms: {db[i, j]:.1f} dB", DIM)

    def closeEvent(self, event):
        if self.busy():
            self.worker.wait()
        super().closeEvent(event)
