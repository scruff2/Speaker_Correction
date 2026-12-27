"""Distortion test: what the speaker adds of its own at several levels, and what is left once it is taken out beforehand."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from .distortion import (BANDS, MAX_SWEEP_DBFS, PAIRS, PROBE_GAP_S, PROBE_S, TAIL_S, LevelRun, TestSpec, hardware_player,
                         run_levels, save_recording, simulated_player)
from .graph_bar import GraphBar
from .sweep_ui import CORRECTION_DIR
from .ui_common import BAD, CAPTURE_DIR, CH2, DIM, GOOD, JobRunner, RES, WARN, freq_plot

FS = 48000
LEVEL_COLOURS = ("#3f7f9f", CH2, "#9adfff", RES, "#ff9ae0")


class DistortionWindow(QtWidgets.QDialog, JobRunner):
    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.setWindowTitle("Distortion test")
        self.setWindowFlag(QtCore.Qt.WindowMaximizeButtonHint, True)
        self.run: LevelRun | None = None
        self.stop = False
        self.simulated = False  # a simulated panel's correction must not end up in real songs
        lay = QtWidgets.QHBoxLayout(self)

        side = QtWidgets.QVBoxLayout()
        intro = QtWidgets.QLabel(
            "Plays a bass sweep and pairs of bass tones on the front panel's Output and Channel, quietest level first. "
            "Put the microphone close to the speaker, pointed at it, and leave the volume control alone until the end: "
            "the correction holds for that volume.")
        intro.setWordWrap(True)
        side.addWidget(intro)
        f = QtWidgets.QFormLayout()
        self.sp_from = QtWidgets.QDoubleSpinBox(minimum=-50, maximum=MAX_SWEEP_DBFS, value=-32, decimals=0, suffix=" dBFS")
        self.sp_to = QtWidgets.QDoubleSpinBox(minimum=-50, maximum=MAX_SWEEP_DBFS, value=-26, decimals=0, suffix=" dBFS")
        self.sp_to.setToolTip(f"The loudest level. It cannot be set above {MAX_SWEEP_DBFS:.0f} dBFS. A louder level is not played\n"
                              "if a harmonic has reached a third of the tone, or the microphone's input would overload.")
        self.sp_n = QtWidgets.QSpinBox(minimum=1, maximum=5, value=3)
        f.addRow("From", self.sp_from)
        f.addRow("To", self.sp_to)
        f.addRow("Levels", self.sp_n)
        side.addLayout(f)
        self.lbl_time = QtWidgets.QLabel("")
        self.lbl_time.setWordWrap(True)
        self.lbl_time.setStyleSheet(f"color: {DIM};")
        side.addWidget(self.lbl_time)
        self.btn_run = QtWidgets.QPushButton("START  (plays sound)")
        self.btn_run.setObjectName("run")
        self.btn_sim = QtWidgets.QPushButton("Simulated panel  (no sound)")
        self.btn_stop = QtWidgets.QPushButton("Stop after this level")
        self.btn_stop.setEnabled(False)
        for b in (self.btn_run, self.btn_sim, self.btn_stop):
            side.addWidget(b)
        self.note = QtWidgets.QLabel("")
        self.note.setWordWrap(True)
        side.addWidget(self.note)
        side.addStretch(1)
        side.addWidget(QtWidgets.QLabel("Label"))
        self.ed_label = QtWidgets.QLineEdit("")
        side.addWidget(self.ed_label)
        self.btn_save = QtWidgets.QPushButton("Save distortion correction")
        self.btn_save.setToolTip("Then choose it in Correct songs, for corrected copies.")
        self.btn_save.setEnabled(False)
        side.addWidget(self.btn_save)
        self.lbl_status = QtWidgets.QLabel("")
        self.lbl_status.setWordWrap(True)
        side.addWidget(self.lbl_status)
        holder = QtWidgets.QWidget()
        holder.setLayout(side)
        holder.setFixedWidth(300)
        lay.addWidget(holder)

        right = QtWidgets.QVBoxLayout()
        plots = QtWidgets.QHBoxLayout()
        self.plots = {n: freq_plot("relative to the tone (dB)", name) for n, name in ((2, "2nd harmonic"), (3, "3rd harmonic"))}
        for w in self.plots.values():
            w.setXRange(np.log10(30.0), np.log10(1500.0), padding=0)
            w.setLabel("bottom", "frequency of the tone (Hz)")
            plots.addWidget(w)
        right.addLayout(plots, 3)
        self.graphs = GraphBar(lambda: ("Simulated panel" if self.simulated else self.run.result.model.label if self.run and self.run.result else "") or "Distortion test")
        for n, w in self.plots.items():
            self.graphs.add(w, "2nd harmonic" if n == 2 else "3rd harmonic", share="tone")
        right.addWidget(self.graphs)
        self.key = QtWidgets.QLabel("")
        self.key.setTextFormat(QtCore.Qt.RichText)
        right.addWidget(self.key)
        self.table = QtWidgets.QTableWidget(0, 0)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().hide()
        right.addWidget(self.table, 3)
        lay.addLayout(right, 1)
        self.curves: list = []

        self.btn_run.clicked.connect(self.run_hardware)
        self.btn_sim.clicked.connect(self.run_sim)
        self.btn_stop.clicked.connect(self._stop)
        self.btn_save.clicked.connect(self.save)
        for w in (self.sp_from, self.sp_to, self.sp_n):
            w.valueChanged.connect(lambda _: self._plan())
        self.setMinimumSize(960, 600)
        self.resize(1180, 760)
        self._plan()

    # ------------------------------------------------------------------- run
    def specs(self) -> list[TestSpec]:
        lo, hi, n = float(self.sp_from.value()), float(self.sp_to.value()), int(self.sp_n.value())
        if n > 1 and hi <= lo:
            raise ValueError("To must be above From")
        return [TestSpec(level_dbfs=float(v), lead_in_s=float(self.win.sweep.sp_lead.value())) for v in (np.linspace(lo, hi, n) if n > 1 else [hi])]

    def _plan(self):
        try:
            specs = self.specs()
        except ValueError as err:
            self.lbl_time.setText(str(err))
            self.btn_run.setEnabled(False)
            return
        self.btn_run.setEnabled(not self.busy())
        one = specs[0].dur + TAIL_S + len(PAIRS) * (PROBE_S + PROBE_GAP_S) + specs[0].lead_in_s + 5
        self.lbl_time.setText("Levels: " + ", ".join(f"{s.level_dbfs:.0f}" for s in specs)
                              + f" dBFS, then the loudest again, corrected. About {(len(specs) + 1) * one:.0f} s of sound.")

    def _start(self, play, keep):
        try:
            specs = self.specs()
        except ValueError as err:
            self.say(str(err), BAD)
            return
        self.stop = False
        self.btn_save.setEnabled(False)
        label = self.win.cb_chan.currentText().split()[0]
        self.start_job(lambda: run_levels(play, FS, specs, label, self.worker.progress.emit, keep, lambda: self.stop),
                       "Starting ...", self.show_run, (self.btn_run, self.btn_sim, self.sp_from, self.sp_to, self.sp_n))
        self.btn_stop.setEnabled(True)
        self.worker.finished.connect(lambda: self.btn_stop.setEnabled(False))

    def run_hardware(self):
        win = self.win
        out_dev, in_dev = win.cb_out.currentData(), win.cb_in.currentData()
        if out_dev is None or in_dev is None:
            self.say("Select an output and an input device on the front panel", BAD)
            return
        if (win.worker is not None and win.worker.isRunning()) or win.study_running():
            self.say("A measurement is running: wait for it to finish", WARN)
            return
        play = hardware_player(out_dev, in_dev, FS, win.cb_chan.currentIndex(), win.chk_excl.isChecked(),
                               win.mic_info())
        by_level = iter(self.specs())
        last = [None]

        def keep(kind, rec, fs_rec, info):
            last[0] = next(by_level, last[0]) if kind == "plain" else last[0]
            save_recording(CAPTURE_DIR, kind, last[0], FS, rec, fs_rec, info)

        self.simulated = False
        self._start(play, keep)

    def run_sim(self):
        self.simulated = True
        self._start(simulated_player(FS), lambda *a: None)

    def _stop(self):
        self.stop = True
        self.btn_stop.setEnabled(False)
        self.say("Stopping after this level ...", WARN)

    # --------------------------------------------------------------- display
    def show_run(self, run: LevelRun):
        self.run = run
        res = run.result
        corrected = res.corrected if res else None
        for w, c in self.curves:
            w.removeItem(c)
        self.curves = []
        key = []
        for k, d in enumerate(run.plain):
            colour = LEVEL_COLOURS[k % len(LEVEL_COLOURS)]
            key.append(f"<span style='color:{colour}'>{d.spec.level_dbfs:.0f} dBFS</span>")
            for n, w in self.plots.items():
                self.curves.append((w, w.plot(d.f, d.hd_db[n], pen=pg.mkPen(colour, width=2), connect="finite", name=f"{d.spec.level_dbfs:.0f} dBFS")))
        if run.plain:
            d = run.plain[-1]
            w = self.plots[2]
            self.curves.append((w, w.plot(d.f, d.noise_db, pen=pg.mkPen(DIM, width=1, style=QtCore.Qt.DashLine), connect="finite", name="noise")))
            key.append(f"<span style='color:{DIM}'>noise at {d.spec.level_dbfs:.0f} dBFS (dashed)</span>")
        if corrected:
            for n, w in self.plots.items():
                self.curves.append((w, w.plot(corrected.f, corrected.hd_db[n], pen=pg.mkPen(GOOD, width=2), connect="finite", name="corrected")))
            key.append(f"<span style='color:{GOOD}'>{corrected.spec.level_dbfs:.0f} dBFS, corrected</span>")
        self.key.setText(" &nbsp; ".join(key))
        for w in self.plots.values():
            w.setXRange(np.log10(30.0), np.log10(1500.0), padding=0)
            w.setYRange(-80, 0, padding=0)
        self.graphs.fresh()
        self._fill_table(run.plain, corrected)

        bits, colour = [], GOOD
        if run.stopped:
            bits.append(run.stopped[0].upper() + run.stopped[1:] + ".")
            colour = WARN
        if self.simulated:
            bits.append("Simulated: there is nothing to save.")
        if res and corrected:
            m = res.model
            bits.append(f"Panel resonance {m.f0:.0f} Hz. The model leaves {100 * m.probe_error:.0f} % of the sum and difference tones unexplained.")
        elif res and not res.model.trusted:
            bits.append("No correction: the model does not explain what was heard. Either there is too little distortion to measure at "
                        "this level, or it does not come from the speaker's movement: the microphone or the receiver may be making it.")
            colour = WARN
        self.note.setText(" ".join(bits))
        self.note.setStyleSheet(f"color: {colour};")
        self.btn_save.setEnabled(bool(corrected) and not self.simulated)
        if res:
            self.ed_label.setText(res.model.label)
        self.say("Done", GOOD)

    def _fill_table(self, plain, corrected):
        head = ["dB relative to the tones", *(f"{d.spec.level_dbfs:.0f} dBFS" for d in plain)] + (["corrected", "lower by"] if corrected else [])
        rows = []
        if plain and plain[-1].scale is not None:
            for lo, hi in BANDS[:2]:
                about = "" if plain[-1].scale.measured else "about "
                rows.append((f"{lo:.0f} to {hi:.0f} Hz, the tone itself, {about}dB SPL", [d.tone_spl(lo, hi) for d in plain],
                             corrected.tone_spl(lo, hi) if corrected else None))
        for lo, hi in BANDS:
            for n, name in ((2, "2nd harmonic"), (3, "3rd harmonic")):
                rows.append((f"{lo:.0f} to {hi:.0f} Hz, {name}", [d.band(lo, hi, n) for d in plain], corrected.band(lo, hi, n) if corrected else None))
        for k, (a, b) in enumerate(PAIRS):
            rows.append((f"{a:.0f} + {b:.0f} Hz, sum and difference", [d.products_db[k][2] for d in plain],
                         corrected.products_db[k][2] if corrected else None))
        self.table.setColumnCount(len(head))
        self.table.setRowCount(len(rows))
        self.table.setHorizontalHeaderLabels(head)
        for i, (name, values, after) in enumerate(rows):
            cells = [name, *(f"{v:.1f}" if np.isfinite(v) else "-" for v in values)]
            if corrected:
                gain = round(values[-1] - after, 1) + 0.0
                cells += [f"{after:.1f}" if np.isfinite(after) else "-", f"{gain:.1f}" if np.isfinite(gain) else "-"]
            for j, text in enumerate(cells):
                it = QtWidgets.QTableWidgetItem(text)
                if j:
                    it.setTextAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
                self.table.setItem(i, j, it)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)

    def save(self):
        m = self.run.result.model
        m.label = self.ed_label.text().strip()
        try:
            path = m.save(CORRECTION_DIR)
        except OSError as err:
            self.say(f"Not saved: {err}", BAD)
            return
        self.btn_save.setEnabled(False)
        self.say(f"Saved {path.name}. Choose it in Correct songs.", GOOD)

    def closeEvent(self, event):
        if self.busy():
            self.stop = True
            self.say("Closing after this level ...", WARN)
            self.worker.finished.connect(self.close)
            event.ignore()
            return
        super().closeEvent(event)
