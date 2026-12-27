"""Sweep mode of the front panel.

Plots
-----
Impulse response envelope   level against time after the direct sound, in dB:
                            each reflection shows as a later peak
Impulse response, start     the first 20 ms on a linear scale, with the gate
Frequency response          with the room (the first 170 ms) and the speaker
                            alone (only what arrives inside the gate)
Harmonic distortion         second and third harmonic and their total,
                            relative to the fundamental, with the level noise
                            alone would read
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from .compare import SMOOTHING, trace_of
from .correct import design_correction, smoothed_response_db
from .dips import of_sweep
from .graph_bar import GraphBar, page
from .mic_cal import mic_title
from .spl import SplScale
from .sweep import (
    DEFAULT_PILOT_DBFS, DEFAULT_PILOT_HZ, DEFAULT_SWEEP_DBFS, MAX_SWEEP_DBFS, SweepReport, SweepSpec, analyze_sweep,
    build_sweep_schedule, load_sweep_capture, regate, save_sweep_capture,
)
from .target import MAX_SLOPE, Target
from .ui_common import BAD, CAPTURE_DIR, CH1, CH2, DIM, GOOD, RES, WARN, mic_readout, set_log_freq_ticks

CORRECTION_DIR = CAPTURE_DIR.parent / "corrections"
DRAWN_FRACTION = 12  # the report's own room curve is smoothed over 1/12 octave


def pct(db: float) -> str:
    """A level relative to the fundamental as a percentage, for distortion readouts."""
    return f"{100.0 * 10.0 ** (db / 20.0):.2f} %" if np.isfinite(db) else "-"


class SweepPanel:
    """Builds the three widgets of the sweep mode and keeps them in step with a report."""

    def __init__(self, win):
        self.win = win
        self.report: SweepReport | None = None
        self.controls = self._build_controls()
        self.plots = self._build_plots()
        self.meas_widget = self._build_measurements()
        win.busy_widgets += [self.btn_run, self.btn_sim, self.btn_load, self.btn_average]

    # ---------------------------------------------------------------- panels
    def _build_controls(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)

        grp = QtWidgets.QGroupBox("Sweep")
        f = QtWidgets.QFormLayout(grp)
        self.sp_dur = QtWidgets.QDoubleSpinBox(minimum=4, maximum=20, value=8, decimals=0, suffix=" s")
        self.sp_dur.setToolTip("Time taken to sweep from 20 Hz to 20 kHz. Longer sweeps separate the harmonics\n"
                               "further and lift the measurement above the noise.")
        self.sp_level = QtWidgets.QDoubleSpinBox(minimum=-60, maximum=MAX_SWEEP_DBFS, value=DEFAULT_SWEEP_DBFS,
                                                 decimals=0, suffix=" dBFS")
        self.sp_level.setToolTip(f"Level of the sweep. It cannot be set above {MAX_SWEEP_DBFS:.0f} dBFS: a sweep puts all\n"
                                 "its power into one frequency at a time. Start low; raise it only if SNR reads low.")
        self.sp_relief = QtWidgets.QDoubleSpinBox(minimum=0, maximum=12, value=6, decimals=0, suffix=" dB")
        self.sp_relief.setToolTip("How much quieter the sweep is above 3 kHz, to go easy on the tweeter.\n"
                                  "The analysis allows for it exactly, so it costs no accuracy.")
        self.sp_gate = QtWidgets.QDoubleSpinBox(minimum=0.5, maximum=50, value=5, decimals=1, singleStep=0.5, suffix=" ms")
        self.sp_gate.setToolTip("How much of the impulse response counts as the speaker alone: set it just short of\n"
                                "the first reflection seen in the envelope plot. Changing it redraws at once.")
        self.sp_lo = QtWidgets.QDoubleSpinBox(minimum=20, maximum=2000, value=200, decimals=0, suffix=" Hz")
        self.sp_hi = QtWidgets.QDoubleSpinBox(minimum=1000, maximum=20000, value=8000, decimals=0, suffix=" Hz")
        f.addRow("Length", self.sp_dur)
        f.addRow("Level", self.sp_level)
        f.addRow("Treble relief", self.sp_relief)
        f.addRow("Gate", self.sp_gate)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.sp_lo)
        row.addWidget(QtWidgets.QLabel("to"))
        row.addWidget(self.sp_hi)
        f.addRow("Band", row)
        self.chk_pilot = QtWidgets.QCheckBox(f"Timing pilot, {DEFAULT_PILOT_HZ / 1000:.0f} kHz at {DEFAULT_PILOT_DBFS:.0f} dBFS")
        self.chk_pilot.setChecked(True)
        self.chk_pilot.setToolTip(
            "Plays a quiet steady tone along with the markers and the sweep. A recording device can lose\n"
            "or repeat single samples; inside a sweep that cannot be seen from the sweep, but it shows as\n"
            "a jump in the tone's phase. Each one found is undone before the sweep is analysed, and the\n"
            "tone is taken out again. Timing steps, under Quality, says what was found.\n"
            "The tone is heard as a faint whistle. Untick it to play the sweep alone.")
        f.addRow("", self.chk_pilot)
        self.sp_lead = QtWidgets.QDoubleSpinBox(minimum=0.5, maximum=30, value=0.5, decimals=1, singleStep=0.5, suffix=" s")
        self.sp_lead.setToolTip(
            "Time before the first marker. Half a second is enough for a wired device.\n"
            "A Bluetooth speaker plays nothing for the first two seconds of a stream, and its clock takes\n"
            "ten or more to settle: set 10 s for one, and leave the Timing pilot ticked, which plays through\n"
            "the lead-in and keeps the link awake.")
        f.addRow("Lead-in", self.sp_lead)
        lay.addWidget(grp)

        acq = QtWidgets.QGroupBox("Acquire")
        v = QtWidgets.QVBoxLayout(acq)
        self.btn_run = QtWidgets.QPushButton("SINGLE  (play and record)")
        self.btn_run.setObjectName("run")
        self.btn_sim = QtWidgets.QPushButton("Simulated chain")
        self.btn_load = QtWidgets.QPushButton("Load capture...")
        v.addWidget(self.btn_run)
        v.addWidget(self.btn_sim)
        v.addWidget(self.btn_load)
        lay.addWidget(acq)

        corr = QtWidgets.QGroupBox("Correction")
        cv = QtWidgets.QVBoxLayout(corr)
        self.btn_design = QtWidgets.QPushButton("Design from this sweep")
        self.btn_design.setToolTip("Design the filter that corrects the response with the room, inside the Band.\n"
                                   "It becomes the correction in hand for Music run mode.")
        self.sp_boost = QtWidgets.QDoubleSpinBox(minimum=0, maximum=24, value=6, decimals=0, prefix="+", suffix=" dB")
        self.sp_boost.setToolTip("Largest boost the correction may apply. Cut is limited to 24 dB.")
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.btn_design, 1)
        row.addWidget(self.sp_boost)
        cv.addLayout(row)
        row = QtWidgets.QHBoxLayout()
        self.sp_slope = QtWidgets.QDoubleSpinBox(minimum=-MAX_SLOPE, maximum=MAX_SLOPE, value=0.0, decimals=1, singleStep=0.1,
                                                 suffix=" dB/oct")
        self.sp_slope.setToolTip("What the correction aims for. 0 is flat. -1 makes each octave 1 dB quieter than the one\n"
                                 "below it: less treble, more bass. Flat at the seat often sounds bright; -0.5 to -1 is usual.")
        self.btn_curve = QtWidgets.QPushButton("Curve...")
        self.btn_curve.setToolTip("Take the target's shape from a text file with a frequency and a level in dB on each line.\n"
                                  "It is added to the slope. Press again to go back to the slope alone.")
        row.addWidget(QtWidgets.QLabel("Target"))
        row.addWidget(self.sp_slope, 1)
        row.addWidget(self.btn_curve)
        cv.addLayout(row)
        self.curve: Target | None = None  # from a file
        self.chk_dips = QtWidgets.QCheckBox("Leave reflection dips alone")
        self.chk_dips.setChecked(True)
        self.chk_dips.setToolTip("Dips that a reflection makes are not boosted: more level does not fill them, and it is\n"
                                 "wrong everywhere else in the room. They are marked on the Response plot.\n"
                                 "Point at a mark to read why.")
        cv.addWidget(self.chk_dips)
        self.btn_average = QtWidgets.QPushButton("Average several sweeps...")
        self.btn_average.setToolTip("Design one correction from sweeps of the same speaker with the microphone at several\n"
                                    "positions, about five around the seat. Uses the Band and the largest boost set here.")
        cv.addWidget(self.btn_average)
        self.btn_view = QtWidgets.QPushButton("View corrections...")
        cv.addWidget(self.btn_view)
        self.btn_batch = QtWidgets.QPushButton("Correct songs...")
        self.btn_batch.setToolTip("Write corrected copies of several songs, the left channel through one saved\n"
                                  "correction and the right channel through another.")
        cv.addWidget(self.btn_batch)
        lay.addWidget(corr)

        study = QtWidgets.QGroupBox("Study")
        sv = QtWidgets.QVBoxLayout(study)
        self.btn_compare = QtWidgets.QPushButton("Compare measurements...")
        self.btn_compare.setToolTip("Lay sweeps, and curves from REW, over each other. Exports sweeps for REW.")
        self.btn_decay = QtWidgets.QPushButton("Decay...")
        self.btn_decay.setToolTip("How long each frequency rings in the room, and its reverberation time.")
        self.btn_distortion = QtWidgets.QPushButton("Distortion test...")
        self.btn_distortion.setToolTip("Measure what the speaker adds of its own at several levels, and test taking it out.")
        for b in (self.btn_compare, self.btn_decay, self.btn_distortion):
            sv.addWidget(b)
        lay.addWidget(study)
        lay.addStretch(1)

        self.btn_run.clicked.connect(self.run_capture)
        self.btn_sim.clicked.connect(self.run_sim)
        self.btn_load.clicked.connect(self._load_dialog)
        self.btn_design.clicked.connect(self.design_from_sweep)
        self.btn_compare.clicked.connect(lambda: self.win.open_study("compare"))
        self.btn_decay.clicked.connect(lambda: self.win.open_study("decay"))
        self.btn_distortion.clicked.connect(lambda: self.win.open_study("distortion"))
        self.btn_curve.clicked.connect(self._curve_dialog)
        self.sp_slope.valueChanged.connect(lambda _: self._draw_response())
        self.chk_dips.toggled.connect(lambda _: self._draw_response())
        self.btn_average.clicked.connect(self._average_dialog)
        self.btn_view.clicked.connect(lambda: self.win.music.open_viewer())
        self.btn_batch.clicked.connect(lambda: self.win.music.open_batch())
        self.sp_gate.valueChanged.connect(self._gate_changed)
        return w

    def _build_plots(self) -> QtWidgets.QWidget:
        glw = pg.GraphicsLayoutWidget()

        def plot(row, col, xl, yl, logx=False):
            p = glw.addPlot(row=row, col=col)
            p.setLabel("bottom", xl)
            p.setLabel("left", yl)
            p.showGrid(x=True, y=True, alpha=0.25)
            for side in ("left", "bottom"):
                p.getAxis(side).enableAutoSIPrefix(False)
            if logx:
                p.setLogMode(x=True, y=False)
                set_log_freq_ticks(p)
            return p

        def gate_region():
            reg = pg.LinearRegionItem([0.0, 5.0], movable=False, brush=pg.mkBrush(255, 212, 0, 28), pen=pg.mkPen(None))
            reg.setZValue(-10)
            return reg

        self.p_etc = plot(0, 0, "time after the direct sound (ms)", "level (dB)")
        self.p_etc.setTitle(f"<span style='color:#d6dde4'>Impulse response envelope</span> &nbsp;"
                            f"<span style='color:{CH1}'>gate</span>", size="9pt")
        self.c_etc = self.p_etc.plot(pen=pg.mkPen(CH2, width=1), name="envelope")
        self.g_etc = gate_region()
        self.p_etc.addItem(self.g_etc)
        self.p_etc.setYRange(-80, 5, padding=0)

        self.p_ir = plot(0, 1, "time after the direct sound (ms)", "amplitude")
        self.p_ir.setTitle("Impulse response, first 20 ms", color="#d6dde4", size="10pt")
        self.c_ir = self.p_ir.plot(pen=pg.mkPen(CH2, width=1), name="impulse response")
        self.g_ir = gate_region()
        self.p_ir.addItem(self.g_ir)

        self.p_h = plot(1, 0, "frequency (Hz)", "level (dB)", logx=True)
        self.c_room = self.p_h.plot(pen=pg.mkPen(CH2, width=1), connect="finite", name="with room")
        self.c_gated = self.p_h.plot(pen=pg.mkPen(CH1, width=2), connect="finite", name="speaker alone")
        self.c_gain = self.p_h.plot(pen=pg.mkPen(WARN, width=2), name="correction gain")
        self.c_target = self.p_h.plot(pen=pg.mkPen("#ffffff", width=1, style=QtCore.Qt.DashLine), name="target")
        self.dip_marks = pg.ScatterPlotItem(symbol="t", size=11, pen=pg.mkPen(None), brush=pg.mkBrush(RES), hoverable=True,
                                            tip=lambda x, y, data: f"{10 ** x:.0f} Hz: {data}")
        self.p_h.addItem(self.dip_marks)
        self.band_region = pg.LinearRegionItem([np.log10(200.0), np.log10(8000.0)], movable=False,
                                               brush=pg.mkBrush(255, 255, 255, 14), pen=pg.mkPen(None))
        self.band_region.setZValue(-10)
        self.p_h.addItem(self.band_region)

        self.p_hd = plot(1, 1, "frequency of the fundamental (Hz)", "relative to the fundamental (dB)", logx=True)
        self.p_hd.setTitle(
            f"<span style='color:#d6dde4'>Distortion:</span> <span style='color:{CH2}'>2nd</span> &nbsp;"
            f"<span style='color:{RES}'>3rd</span> &nbsp;<span style='color:#ffffff'>total</span> &nbsp;"
            f"<span style='color:{DIM}'>noise</span>", size="9pt")
        self.c_noise = self.p_hd.plot(pen=pg.mkPen(DIM, width=1, style=QtCore.Qt.DashLine), connect="finite", name="noise")
        self.c_thd = self.p_hd.plot(pen=pg.mkPen("#ffffff", width=1), connect="finite", name="total")
        self.c_h3 = self.p_hd.plot(pen=pg.mkPen(RES, width=1), connect="finite", name="3rd")
        self.c_h2 = self.p_hd.plot(pen=pg.mkPen(CH2, width=2), connect="finite", name="2nd")
        self._response_title(False)
        self.graphs = GraphBar(self._about)
        self.graphs.add(self.p_h, "Response", view=glw, smooth=(SMOOTHING, DRAWN_FRACTION, lambda _: self._draw_response()))
        self.graphs.add(self.p_hd, "Distortion", view=glw)
        self.graphs.add(self.p_etc, "Envelope", x="ms", view=glw)
        self.graphs.add(self.p_ir, "Impulse response", x="ms", y="", digits=4, view=glw)
        self.page = page(glw, self.graphs)
        return glw

    def _build_measurements(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        self.meas: dict[str, QtWidgets.QLabel] = {}

        def group(title, rows):
            g = QtWidgets.QGroupBox(title)
            f = QtWidgets.QFormLayout(g)
            for key, label in rows:
                v = QtWidgets.QLabel("--")
                v.setObjectName("value")
                v.setAlignment(QtCore.Qt.AlignRight)
                v.setWordWrap(True)
                v.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
                self.meas[key] = v
                f.addRow(label, v)
            lay.addWidget(g)

        group("Sweep", [
            ("range", "Range, length"),
            ("level", "Level / treble relief"),
            ("spl", "At the microphone"),
        ])
        group("Quality", [
            ("markers", "Markers found"),
            ("drift", "Clock drift"),
            ("steps", "Timing steps"),
            ("explained", "Explained"),
            ("snr", "Direct sound over noise"),
            ("peak", "CH2 peak"),
            ("clip", "Clipping"),
        ])
        group("Response", [
            ("band", "Band"),
            ("flat", "Flatness in band"),
            ("gate", "Gate"),
            ("valid", "Speaker alone, valid from"),
        ])
        group("Distortion at 1 kHz", [
            ("h2", "2nd harmonic"),
            ("h3", "3rd harmonic"),
            ("thd", "Total"),
            ("floor", "Noise reads as"),
        ])
        group("Streams", [
            ("mode", "Mode out / in"),
            ("flags", "Over / underruns"),
            ("mic", "Mic calibration"),
            ("src", "Source"),
        ])
        self.meas["spl"].setToolTip("How loud the sweep was at the microphone as it passed 500 Hz to 2 kHz. 'about': worked out from\n"
                                    "the microphone's volume in Windows. Measure the scale in Level check to be sure of it.")
        self.meas["steps"].setToolTip(
            "Single samples the recording lost (-1) or repeated (+1), found from the timing pilot and undone\n"
            "before analysis, each with the frequency the sweep was at. 'about': it fell while the sweep hid\n"
            "the pilot, and its moment is known only roughly. 'not watched': the run had no pilot.")
        self.meas["mic"].setToolTip("The microphone calibration this run was analysed with. Its curve has been taken out of\n"
                                    "every curve and figure shown. It is stored in the capture file.")
        self.meas["explained"].setToolTip("Share of the recording, inside the Band, that the measured linear response\n"
                                          "accounts for. Far below 95 % means lost audio or an overdriven speaker.")
        self.meas["snr"].setToolTip("The direct sound's peak over the noise just ahead of it in the impulse response.\n"
                                    "If it is low, raise the Level a few dB or lengthen the sweep.")
        self.meas["valid"].setToolTip("A gate of T milliseconds cannot resolve frequencies below about 1500 / T hertz,\n"
                                      "so the speaker-alone curve is not drawn below that.")
        self.meas["floor"].setToolTip("What the noise alone would read as second-harmonic distortion.\n"
                                      "A distortion figure close to this is at or below the noise.")
        lay.addStretch(1)
        return w

    # ------------------------------------------------------------------ jobs
    def _spec(self) -> SweepSpec:
        return SweepSpec(dur=float(self.sp_dur.value()), level_dbfs=float(self.sp_level.value()),
                         treble_relief_db=float(self.sp_relief.value()),
                         pilot_hz=DEFAULT_PILOT_HZ if self.chk_pilot.isChecked() else 0.0, pilot_dbfs=DEFAULT_PILOT_DBFS,
                         lead_in_s=float(self.sp_lead.value()))

    def _band(self) -> tuple[float, float]:
        lo, hi = float(self.sp_lo.value()), float(self.sp_hi.value())
        if hi <= lo:
            raise ValueError("the band's high limit must be above its low limit")
        return lo, hi

    def run_capture(self):
        win = self.win
        out_dev, in_dev = win.cb_out.currentData(), win.cb_in.currentData()
        if out_dev is None or in_dev is None:
            win._status("Select an output and an input device", BAD)
            return
        try:
            spec, band = self._spec(), self._band()
        except ValueError as err:
            win._status(f"Sweep: {err}", BAD)
            return
        chan, excl, gate = win.cb_chan.currentIndex(), win.chk_excl.isChecked(), float(self.sp_gate.value())
        about_mic = win.mic_info()  # kept in the capture, so loading it gives the same result

        def job():
            from .audio_io import play_record

            fs = 48000
            sched = build_sweep_schedule(fs, spec)
            fs_rec = int(in_dev.default_fs)
            cap = play_record(out_dev, in_dev, sched.samples, fs, fs_rec, out_channel=chan, prefer_exclusive=excl)
            win.worker.progress.emit("Analysing ...")
            info = {"source": "hardware", "out_device": cap.out_device, "in_device": cap.in_device,
                    "out_mode": cap.out_mode, "in_mode": cap.in_mode, "stream_flags": cap.flags(),
                    "channel": ("Left", "Right")[chan] if chan in (0, 1) else f"Channel {chan}"}
            info.update(about_mic)
            # Saved before it is analysed, so a recording is never lost to a refused analysis.
            saved = save_sweep_capture(CAPTURE_DIR, spec, fs, cap.rec, fs_rec, {}, info)
            try:
                rep = analyze_sweep(sched, spec, cap.rec, fs_rec, info, gate, band)
            except ValueError as err:
                raise ValueError(f"{err}. The recording is kept in {saved.name}") from err
            rep.info["saved_to"] = str(saved)
            return rep

        win._start(job, f"ACQUIRING  about {spec.dur + 7:.0f} s ...", self.on_report)

    def run_sim(self):
        try:
            spec, band = self._spec(), self._band()
        except ValueError as err:
            self.win._status(f"Sweep: {err}", BAD)
            return
        gate = float(self.sp_gate.value())

        def job():
            from .sim import simulate_chain

            fs = 48000
            sched = build_sweep_schedule(fs, spec)
            rec, _ = simulate_chain(sched.samples, fs, fs, ppm=100.0, nonlinearity=0.3, noise_dbfs=-75.0)
            info = {"source": "simulation, +100 ppm, with distortion"}
            return analyze_sweep(sched, spec, rec, fs, info, gate, band)

        self.win._start(job, "Simulating ...", self.on_report)

    def _load_dialog(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self.win, "Load capture", str(CAPTURE_DIR), "Captures (*.npz)")
        if path:
            self.win.load_path(Path(path))

    def load_path(self, path: Path, blocking: bool = False):
        gate, band = float(self.sp_gate.value()), (float(self.sp_lo.value()), float(self.sp_hi.value()))
        if blocking:
            self.on_report(load_sweep_capture(path, gate, band))
        else:
            self.win._start(lambda: load_sweep_capture(path, gate, band), f"Loading {path.name} ...", self.on_report)

    def design_from_sweep(self):
        rep = self.report
        if rep is None:
            self.win._status("Correction: run or load a sweep first", BAD)
            return
        if rep.info.get("played_correction"):
            self.win._status("Correction: this sweep was played through one already. Use a plain sweep", BAD)
            return
        source = Path(rep.info.get("saved_to") or rep.info.get("loaded_from") or "").name
        about = dict(max_boost_db=self.sp_boost.value(), source=source, label=rep.info.get("channel", ""), mic=mic_title(rep.info))
        try:
            band = self._band()
            c = design_correction(rep.f, rep.h_room, band, target=self.target(),
                                  dips=of_sweep(rep, band) if self.chk_dips.isChecked() else None, **about)
        except ValueError as err:
            self.win._status(f"Correction: {err}", BAD)
            return
        self._keep_correction(c)

    def target(self) -> Target:
        """What a correction designed here aims for."""
        return replace(self.curve or Target(), slope=round(float(self.sp_slope.value()), 1))

    def _curve_dialog(self):
        if self.curve is not None:
            self.set_curve(None)
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self.win, "Target curve", str(CAPTURE_DIR.parent), "Text (*.txt *.frd *.csv);;All files (*)")
        if path:
            self.set_curve(Path(path))

    def set_curve(self, path: Path | None):
        try:
            self.curve = None if path is None else Target.from_file(path)
        except ValueError as err:
            self.win._status(f"Target: {err}", BAD)
            return
        self.btn_curve.setText("Curve..." if path is None else "No curve")
        self.win._status(f"Target: {self.target().title}", GOOD)
        self._draw_response()

    def _average_dialog(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self.win, "Choose the sweeps of one speaker (hold Ctrl for several)", str(CAPTURE_DIR), "Sweeps (sweep_*.npz)")
        if paths:
            self.average_sweeps([Path(p) for p in paths])

    def average_sweeps(self, paths: list[Path]):
        from .average import average_captures

        try:
            band, target = self._band(), self.target()
        except ValueError as err:
            self.win._status(f"Average: {err}", BAD)
            return
        boost, leave = float(self.sp_boost.value()), self.chk_dips.isChecked()
        self.win._start(lambda: average_captures(paths, band, self.win.worker.progress.emit, max_boost_db=boost,
                                                 target=target, leave_dips=leave),
                        f"Averaging {len(paths)} sweeps ...", self.on_average)

    def on_average(self, avg):
        from .average_ui import AverageDialog

        self.win._status(f"{len(avg.spots)} sweeps averaged", GOOD)
        self.average_view = AverageDialog(self.win, avg)
        self.average_view.accepted.connect(lambda: self._keep_correction(avg.correction))
        self.average_view.open()

    def _keep_correction(self, c):
        """Save a correction and put it in hand for Music run mode."""
        try:
            path = c.save(CORRECTION_DIR)
        except OSError as err:
            self.win._status(f"Correction: {err}", BAD)
            return
        music = self.win.music
        music.correction = c
        music.chk_apply.setChecked(True)
        music._correction_changed()
        left = f"\n{len(c.dips)} dips left alone" if c.dips else ""
        self.win._status(f"Correction designed\n{path.name}\nTarget: {c.target}{left}\nIt is now in hand in Music run mode", GOOD)

    # --------------------------------------------------------------- display
    def _set(self, key, text, color=None):
        lab = self.meas[key]
        lab.setText(text)
        lab.setStyleSheet(f"color: {color};" if color else "")

    def _response_title(self, with_gain: bool):
        parts = [f"<span style='color:#d6dde4'>Response:</span> <span style='color:{CH2}'>with room</span>",
                 f"<span style='color:{CH1}'>speaker alone</span>"]
        if with_gain:
            parts.append(f"<span style='color:{WARN}'>correction gain</span>")
        if not self.target().flat:
            parts.append("<span style='color:#ffffff'>target</span>")
        if len(self.dip_marks.data):
            parts.append(f"<span style='color:{RES}'>dips left alone</span>")
        self.p_h.setTitle(" &nbsp;".join(parts), size="9pt")

    def _about(self) -> str:
        """What is on screen, for a picture's caption."""
        if self.report is None:
            return ""
        info = self.report.info
        saved = info.get("saved_to") or info.get("loaded_from")
        return ", ".join(v for v in (Path(saved).stem if saved else info.get("source", ""), info.get("channel", "")) if v)

    def _gate_changed(self, value: float):
        rep = self.report
        if rep is None:
            return
        regate(rep, float(value))
        self._draw_gate()
        self._draw_response()
        self._set("gate", f"{rep.gate_ms:.1f} ms")
        self._set("valid", f"{rep.valid_from_hz:.0f} Hz")

    def correction_changed(self):
        """The correction in hand is another one: show its gain."""
        self._draw_response()

    def _draw_gate(self):
        rep = self.report
        for reg in (self.g_etc, self.g_ir):
            reg.setRegion([0.0, rep.gate_ms])

    def _draw_response(self):
        rep = self.report
        if rep is None:
            return
        fraction = self.graphs.of(self.p_h).smoothing
        room_db = rep.room_db if fraction == DRAWN_FRACTION else np.where(np.isfinite(rep.room_db), trace_of(rep).curve(fraction)[1], np.nan)
        show = np.isfinite(room_db)
        # Both curves are drawn relative to the band's mean level, so 0 dB is "average in band".
        inb = show & (rep.grid >= rep.band[0]) & (rep.grid <= rep.band[1])
        ref = float(np.mean(room_db[inb])) if np.any(inb) else 0.0
        self.c_room.setData(rep.grid[show], room_db[show] - ref)
        g_ok = np.isfinite(rep.gated_db)
        g_in = g_ok & (rep.grid >= rep.band[0]) & (rep.grid <= rep.band[1])
        g_ref = float(np.mean(rep.gated_db[g_in])) if np.any(g_in) else ref
        self.c_gated.setData(rep.grid[g_ok], rep.gated_db[g_ok] - g_ref)
        c = self.win.music.correction
        if c is not None:
            sel = (c.f >= 20.0) & (c.f <= 20000.0)
            self.c_gain.setData(c.f[sel], c.gain_db[sel])
        else:
            self.c_gain.setData(np.zeros(0), np.zeros(0))
        target = self.target()
        inb = (rep.grid >= rep.band[0]) & (rep.grid <= rep.band[1])
        shape = target.shape(rep.grid[inb], rep.band)
        self.c_target.setData(*((np.zeros(0), np.zeros(0)) if target.flat else (rep.grid[inb], shape - np.mean(shape))))
        dips = of_sweep(rep, rep.band) if self.chk_dips.isChecked() else []
        g, db = smoothed_response_db(rep.f, rep.h_room)
        self.dip_marks.setData([{"pos": (np.log10(d.hz), float(np.interp(d.hz, g, db)) - ref - 2.0), "data": f"left alone, {d.why}"}
                                for d in dips])
        self._response_title(c is not None)
        self.band_region.setRegion([np.log10(rep.band[0]), np.log10(rep.band[1])])
        self.graphs.show_values()

    def on_report(self, rep: SweepReport):
        self.report = rep
        s = rep.summary()
        info = rep.info
        self._set("range", f"{s['sweep_hz'][0]:.0f} Hz - {s['sweep_hz'][1] / 1000:.0f} kHz, {s['sweep_s']:.0f} s")
        self._set("level", f"{s['level_dbfs']:.0f} dBFS / {s['treble_relief_db']:.0f} dB")
        scale = SplScale.from_info(info)
        self._set("spl", scale.text(rep.tone_dbfs()) if scale else "not known", None if scale and scale.measured else DIM)
        found_all = s["markers_found"] == s["markers_total"]
        self._set("markers", f"{s['markers_found']} / {s['markers_total']}", GOOD if found_all else BAD)
        self._set("drift", f"{s['drift_ppm']:+.2f} ppm")
        text, kind = rep.timing_text()
        self._set("steps", text, {"good": GOOD, "warn": WARN, "bad": BAD, "dim": DIM}[kind])
        ex = s["explained_pct"]
        self._set("explained", f"{ex:.2f} %", GOOD if ex >= 95.0 else (WARN if ex >= 90.0 else BAD))
        self._set("snr", f"{s['snr_db']:.1f} dB", GOOD if s["snr_db"] >= 40.0 else (WARN if s["snr_db"] >= 25.0 else BAD))
        self._set("peak", f"{s['rec_peak_dbfs']:.1f} dBFS")
        self._set("clip", "CLIPPED" if s["clipped"] else "none", BAD if s["clipped"] else GOOD)
        self._set("band", f"{s['band_hz'][0]:.0f} - {s['band_hz'][1]:.0f} Hz")
        self._set("flat", f"{s['flatness_db']:.1f} dB rms")
        self._set("gate", f"{rep.gate_ms:.1f} ms")
        self._set("valid", f"{rep.valid_from_hz:.0f} Hz")
        floor = float(rep.hd_noise_db[int(np.argmin(np.abs(rep.hd_f - 1000.0)))]) if len(rep.hd_f) else float("nan")
        for key, db in (("h2", s["hd2_1k_db"]), ("h3", s["hd3_1k_db"]), ("thd", s["thd_1k_db"])):
            # Within 3 dB of what noise alone would read, the figure is the noise, not the speaker.
            at_floor = np.isfinite(floor) and np.isfinite(db) and db < floor + 3.0
            self._set(key, f"{db:.1f} dB  ({pct(db)})" + ("  at noise" if at_floor else ""), DIM if at_floor else None)
        self._set("floor", f"{floor:.1f} dB  ({pct(floor)})")
        self._set("mode", f"{info.get('out_mode', '-')} / {info.get('in_mode', '-')}",
                  WARN if "shared" in (info.get("out_mode"), info.get("in_mode")) else None)
        fl = info.get("stream_flags")
        if fl:
            n = fl["input_overflow"] + fl["output_underflow"] + fl["other"]
            self._set("flags", f"{fl['input_overflow']} / {fl['output_underflow']}", GOOD if n == 0 else BAD)
        else:
            self._set("flags", "-")
        src = info.get("source", "-")
        self._set("src", f"{src} (file)" if "loaded_from" in info else src)
        self._set("mic", *mic_readout(info))

        self.c_etc.setData(rep.t_ms, rep.etc_db)
        self.p_etc.setXRange(-5, 100, padding=0)
        first = (rep.t_ms >= -2.0) & (rep.t_ms <= 20.0)
        self.c_ir.setData(rep.t_ms[first], rep.ir[first])
        self.p_ir.setXRange(-2, 20, padding=0)
        self.p_ir.enableAutoRange(axis="y")
        self._draw_gate()
        self._draw_response()
        self.p_h.setXRange(np.log10(20.0), np.log10(20000.0), padding=0)
        self.p_h.setYRange(-30, 15, padding=0)

        self.c_h2.setData(rep.hd_f, rep.hd_db.get(2, np.full(len(rep.hd_f), np.nan)))
        self.c_h3.setData(rep.hd_f, rep.hd_db.get(3, np.full(len(rep.hd_f), np.nan)))
        self.c_thd.setData(rep.hd_f, rep.thd_db)
        self.c_noise.setData(rep.hd_f, rep.hd_noise_db)
        self.p_hd.setXRange(np.log10(20.0), np.log10(20000.0), padding=0)
        self.p_hd.setYRange(-90, 0, padding=0)
        self.graphs.fresh()

        saved = info.get("saved_to") or info.get("loaded_from") or ""
        self.win._status("Done" + (f"\n{Path(saved).name}" if saved else ""), GOOD)
        QtCore.QTimer.singleShot(0, self.win._fit_side_panels)
