"""The result of averaging sweeps from several microphone positions, shown before it is saved."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from .average import Average
from .correct import smoothed_response_db
from .correction_view import COLOURS, F_HI, F_LO
from .graph_bar import GraphBar
from .ui_common import BG, CH2, DIM, WARN, set_log_freq_ticks

SPOT_COLOURS = [c for c in COLOURS if c not in (WARN, "#ffffff")]
HEAD = ("Sweep", "Level", "As measured", "Corrected", "Fair test")
TIPS = ("The capture, one microphone position each",
        "How far this spot's level was from the first one's. It is taken off before averaging.",
        "Unevenness of the response with the room, inside the Band, dB rms",
        "The same, predicted with the averaged correction",
        "The same, predicted with a correction designed without this spot.\nThis is what to expect at a place you did not measure.")


class AverageDialog(QtWidgets.QDialog):
    """Plot and table of an Average. Accepting it means: save the correction and put it in hand."""

    def __init__(self, parent, avg: Average):
        super().__init__(parent)
        self.avg = avg
        c = avg.correction
        self.setWindowTitle(f"Average of {len(avg.spots)} sweeps")
        self.setWindowFlag(QtCore.Qt.WindowMaximizeButtonHint, True)
        lay = QtWidgets.QVBoxLayout(self)

        self.plot = pg.PlotWidget(background=BG)
        p = self.plot.getPlotItem()
        p.setLogMode(x=True, y=False)
        set_log_freq_ticks(p)
        p.setLabel("bottom", "frequency (Hz)")
        p.setLabel("left", "level (dB)")
        p.showGrid(x=True, y=True, alpha=0.25)
        for side in ("left", "bottom"):
            p.getAxis(side).enableAutoSIPrefix(False)
        p.setTitle(f"<span style='color:{DIM}'>each spot (thin)</span> &nbsp;<span style='color:#ffffff'>average</span> &nbsp;"
                   f"<span style='color:{CH2}'>average, corrected (dashed)</span> &nbsp;<span style='color:{WARN}'>correction gain</span>",
                   size="9pt")
        region = pg.LinearRegionItem([np.log10(v) for v in c.band], movable=False, brush=pg.mkBrush(255, 255, 255, 14), pen=pg.mkPen(None))
        region.setZValue(-10)
        p.addItem(region)
        g = avg.grid
        sel, inb = (g >= F_LO) & (g <= F_HI), (g >= c.band[0]) & (g <= c.band[1])
        mean = avg.db - np.mean(avg.db[inb])
        after = smoothed_response_db(avg.f, avg.h, c.fraction, applied=c)[1]
        after = after - np.mean(after[inb])
        for k, s in enumerate(avg.spots):
            p.plot(g[sel], s.db[sel], pen=pg.mkPen(SPOT_COLOURS[k % len(SPOT_COLOURS)], width=1), name=f"spot {k + 1}")
        p.plot(g[sel], mean[sel], pen=pg.mkPen("#ffffff", width=3), name="average")
        p.plot(g[inb], after[inb], pen=pg.mkPen(CH2, width=2, style=QtCore.Qt.DashLine), name="average, corrected")
        p.plot(g[sel], c.gain_db[sel], pen=pg.mkPen(WARN, width=2), name="correction gain")
        lows = [float(np.min(s.db[inb])) for s in avg.spots] + [float(np.min(c.gain_db))]
        highs = [float(np.max(s.db[inb])) for s in avg.spots] + [float(np.max(c.gain_db))]
        p.setYRange(min(lows) - 2, max(highs) + 2, padding=0)
        p.setXRange(np.log10(F_LO), np.log10(F_HI), padding=0)
        lay.addWidget(self.plot, 1)
        self.graphs = GraphBar(self.windowTitle)
        self.graphs.add(self.plot)
        self.graphs.fresh()
        lay.addWidget(self.graphs)

        rows = [(s.name.removeprefix("sweep_"), f"{s.level_db - avg.spots[0].level_db:+.1f} dB", s.before, s.after, s.fair) for s in avg.spots]
        rows.append(("Mean of the spots", "", avg.before, avg.after, avg.fair))
        self.table = QtWidgets.QTableWidget(len(rows), len(HEAD))
        self.table.setHorizontalHeaderLabels(HEAD)
        for j, tip in enumerate(TIPS):
            self.table.horizontalHeaderItem(j).setToolTip(tip)
        for i, row in enumerate(rows):
            for j, v in enumerate(row):
                it = QtWidgets.QTableWidgetItem(v if isinstance(v, str) else f"{v:.1f} dB")
                if j == 0 and i < len(avg.spots):
                    it.setForeground(pg.mkBrush(SPOT_COLOURS[i % len(SPOT_COLOURS)]))
                self.table.setItem(i, j, it)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.table.setFixedHeight(min(260, 30 * (len(rows) + 1) + 12))
        lay.addWidget(self.table)

        text = (f"Unevenness in dB rms, {c.band[0]:.0f} to {c.band[1]:.0f} Hz. The spots are {avg.spread_db:.1f} dB rms from their average. "
                f"Fair test: each spot corrected by a design that did not use it.")
        self.note = QtWidgets.QLabel(text + "".join(f"<br><span style='color:{WARN}'>Note: {w}</span>" for w in avg.warnings()))
        self.note.setWordWrap(True)
        lay.addWidget(self.note)

        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Label"))
        self.ed_label = QtWidgets.QLineEdit(c.label)
        self.ed_label.setToolTip("How the correction is listed, for example: Left LRS+, five spots")
        row.addWidget(self.ed_label, 1)
        self.btn_save = QtWidgets.QPushButton("Save correction")
        self.btn_save.clicked.connect(self.accept)
        close = QtWidgets.QPushButton("Close without saving")
        close.clicked.connect(self.reject)
        row.addWidget(self.btn_save)
        row.addWidget(close)
        lay.addLayout(row)
        self.setMinimumSize(760, 560)
        self.resize(980, 720)

    def accept(self):
        self.avg.correction.label = self.ed_label.text().strip()
        super().accept()
