"""Song match mode of the front panel.

Plots
-----
Overlay           the source and the microphone over the whole passage, laid on
                  one another at equal loudness
Magnified         the stretch under the movable window of the overlay, as the
                  delayed sweep of an oscilloscope shows it
Match over time   half a second at a time, with the pass mark
Match by octave   which part of the band the likeness comes from
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from .match import BAND, CORRECTED, PASS_MARK, PLAIN, MatchReport, MatchSpec, Passage, load_match_capture, run_match
from .mic_cal import INFO_KEY
from .sweep import DEFAULT_PILOT_HZ, DEFAULT_SWEEP_DBFS, MAX_SWEEP_DBFS, SweepSpec
from .ui_common import BAD, CAPTURE_DIR, CH1, CH2, DIM, GOOD, RES, WARN, mic_readout, set_log_freq_ticks
from .waveform import PERIODS, WHOLE_ROOM, window_name

FS = 48000
MAGNIFIED_S = 0.04


class MatchPanel:
    """Builds the three widgets of the song match mode and keeps them in step with a report."""

    def __init__(self, win):
        self.win = win
        self.report: MatchReport | None = None
        self.controls = self._build_controls()
        self.plots = self._build_plots()
        self.meas_widget = self._build_measurements()
        win.busy_widgets += [self.btn_run, self.btn_sim, self.btn_load]

    # ---------------------------------------------------------------- panels
    def _build_controls(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        spin = QtWidgets.QDoubleSpinBox

        src = QtWidgets.QGroupBox("Song")
        f = QtWidgets.QFormLayout(src)
        self.ed_file = QtWidgets.QLineEdit(self.win.music.ed_file.text())
        self.ed_file.setPlaceholderText("WAV file")
        self.btn_browse = QtWidgets.QPushButton("Browse...")
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.ed_file, 1)
        row.addWidget(self.btn_browse)
        f.addRow(row)
        self.sp_start = spin(minimum=0, maximum=7200, value=30, decimals=1, suffix=" s")
        self.sp_dur = spin(minimum=5, maximum=60, value=15, decimals=1, suffix=" s")
        self.sp_peak = spin(minimum=-40, maximum=-1, value=-6, decimals=0, suffix=" dBFS")
        self.sp_peak.setToolTip("Level of the passage's largest peak. It is not exceeded with the correction either:\n"
                                "both passages are turned down alike if the correction would lift it.")
        f.addRow("Start at", self.sp_start)
        f.addRow("Length", self.sp_dur)
        f.addRow("Peak level", self.sp_peak)
        self.sp_lo = spin(minimum=20, maximum=2000, value=BAND[0], decimals=0, suffix=" Hz")
        self.sp_hi = spin(minimum=1000, maximum=10000, value=BAND[1], decimals=0, suffix=" Hz")
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.sp_lo)
        row.addWidget(QtWidgets.QLabel("to"))
        row.addWidget(self.sp_hi)
        f.addRow("Band", row)
        self.sp_lead = spin(minimum=0.5, maximum=30, value=0.5, decimals=1, singleStep=0.5, suffix=" s")
        self.sp_lead.setToolTip("Time before the first marker of each stream. Half a second is enough for a wired device;\n"
                                "a Bluetooth speaker needs about 10 s to wake up and settle.")
        f.addRow("Lead-in", self.sp_lead)
        self.sp_pass = spin(minimum=0.1, maximum=0.999, value=PASS_MARK, decimals=3, singleStep=0.01)
        self.sp_pass.setToolTip("The match the run has to reach. 0.95 leaves 31 % of the amplitude, 0.99 leaves 14 %.")
        self.sp_pass.valueChanged.connect(self._mark_changed)
        f.addRow("Pass mark", self.sp_pass)
        lay.addWidget(src)

        cal = QtWidgets.QGroupBox("Calibrate first")
        cal.setCheckable(True)
        cal.setChecked(True)
        cal.setToolTip("Ticked: a sweep is played, a correction of level and timing is designed from it, and the passage\n"
                       "is played through it straight away. The passage as it is follows, for comparison.\n"
                       "Unticked: the passage is played as it is.")
        self.grp_cal = cal
        f = QtWidgets.QFormLayout(cal)
        self.cb_window = QtWidgets.QComboBox()
        for p in (*PERIODS, WHOLE_ROOM):
            self.cb_window.addItem(window_name(p), p)
        self.cb_window.setCurrentIndex(self.cb_window.count() - 1)
        self.cb_window.setToolTip("How much of what arrives is corrected. The whole room gives the best match, for as long as\n"
                                  "nothing in the room moves, the microphone and people included.")
        self.sp_boost = spin(minimum=0, maximum=24, value=6, decimals=0, prefix="+", suffix=" dB")
        self.sp_boost.setToolTip("Largest boost the correction may apply.")
        self.sp_sweep = spin(minimum=-60, maximum=MAX_SWEEP_DBFS, value=DEFAULT_SWEEP_DBFS, decimals=0, suffix=" dBFS")
        self.sp_sweep.setToolTip(f"Level of the sweep. It cannot be set above {MAX_SWEEP_DBFS:.0f} dBFS.")
        f.addRow("Timing window", self.cb_window)
        f.addRow("Max boost", self.sp_boost)
        f.addRow("Sweep level", self.sp_sweep)
        self.chk_plain = QtWidgets.QCheckBox("Play it uncorrected as well")
        self.chk_plain.setChecked(True)
        f.addRow(self.chk_plain)
        lay.addWidget(cal)

        acq = QtWidgets.QGroupBox("Acquire")
        v = QtWidgets.QVBoxLayout(acq)
        self.btn_run = QtWidgets.QPushButton("SINGLE  (play and record)")
        self.btn_run.setObjectName("run")
        self.btn_sim = QtWidgets.QPushButton("Simulated chain")
        self.btn_load = QtWidgets.QPushButton("Load capture...")
        for b in (self.btn_run, self.btn_sim, self.btn_load):
            v.addWidget(b)
        lay.addWidget(acq)

        view = QtWidgets.QGroupBox("Display")
        f = QtWidgets.QFormLayout(view)
        self.cb_show = QtWidgets.QComboBox()
        self.cb_show.setToolTip("Which playing of the passage is laid over the source.")
        self.cb_show.currentIndexChanged.connect(lambda _: self._draw_overlay())
        f.addRow("CH2", self.cb_show)
        self.chk_diff = QtWidgets.QCheckBox("Difference")
        self.chk_diff.setToolTip("The source less the best copy of it in the recording.")
        self.chk_diff.toggled.connect(lambda _: self._draw_overlay())
        f.addRow(self.chk_diff)
        lay.addWidget(view)
        lay.addStretch(1)

        self.btn_browse.clicked.connect(self._browse)
        self.btn_run.clicked.connect(self.run_capture)
        self.btn_sim.clicked.connect(self.run_sim)
        self.btn_load.clicked.connect(self._load_dialog)
        return w

    def _build_plots(self) -> QtWidgets.QWidget:
        glw = pg.GraphicsLayoutWidget()
        for row, stretch in ((0, 3), (1, 4), (2, 3)):
            glw.ci.layout.setRowStretchFactor(row, stretch)

        def plot(row, col, xl, yl, colspan=1):
            p = glw.addPlot(row=row, col=col, colspan=colspan)
            p.setLabel("bottom", xl)
            p.setLabel("left", yl)
            p.showGrid(x=True, y=True, alpha=0.25)
            for side in ("left", "bottom"):
                p.getAxis(side).enableAutoSIPrefix(False)
            return p

        self.p_all = plot(0, 0, "time in the passage (s)", "amplitude (FS)", 2)
        self.p_zoom = plot(1, 0, "time in the passage (s)", "amplitude (FS)", 2)
        self.curves = {}
        for key, p, width in (("all", self.p_all, 1), ("zoom", self.p_zoom, 2)):
            p.setDownsampling(auto=True, mode="peak")
            p.setClipToView(True)
            self.curves[key] = [p.plot(pen=pg.mkPen(c, width=width)) for c in (CH1, CH2, RES)]
        self.window = pg.LinearRegionItem([0.0, MAGNIFIED_S], brush=pg.mkBrush(255, 255, 255, 60), pen=pg.mkPen("#ffffff"))
        self.window.setZValue(10)
        self.p_all.addItem(self.window)
        self.window.sigRegionChanged.connect(self._magnify)

        self.p_time = plot(2, 0, "time in the passage (s)", "match")
        self.p_oct = plot(2, 1, "frequency (Hz)", "match")
        self.p_oct.setLogMode(x=True, y=False)
        set_log_freq_ticks(self.p_oct)
        self.marks, self.lines = [], {}
        for key, p in (("time", self.p_time), ("oct", self.p_oct)):
            p.setYRange(-0.2, 1.05, padding=0)
            line = pg.InfiniteLine(angle=0, pen=pg.mkPen(GOOD, style=QtCore.Qt.DashLine))
            p.addItem(line)
            self.marks.append(line)
            self.lines[key] = {
                PLAIN: p.plot(pen=pg.mkPen(DIM, width=1), symbol="o", symbolSize=5, symbolBrush=DIM, symbolPen=None),
                CORRECTED: p.plot(pen=pg.mkPen(CH2, width=2), symbol="o", symbolSize=6, symbolBrush=CH2, symbolPen=None)}
        for p, what in ((self.p_time, "Match, half a second at a time"), (self.p_oct, "Match by octave")):
            p.setTitle(f"<span style='color:#d6dde4'>{what}:</span> <span style='color:{CH2}'>corrected</span> &nbsp;"
                       f"<span style='color:{DIM}'>uncorrected</span> &nbsp;<span style='color:{GOOD}'>pass mark</span>", size="9pt")
        self._mark_changed(self.sp_pass.value())
        self._titles(None)
        return glw

    def _build_measurements(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        self.lbl_verdict = QtWidgets.QLabel("--")
        self.lbl_verdict.setAlignment(QtCore.Qt.AlignCenter)
        lay.addWidget(self.lbl_verdict)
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

        rows = [("match", "Match"), ("left", "Left over"), ("pred", "Predicted"), ("worst", "Worst half second")]
        group("With the correction", [(f"{CORRECTED}_{k}", t) for k, t in rows])
        group("Without correction", [(f"{PLAIN}_{k}", t) for k, t in rows])
        group("Run", [("song", "Song"), ("band", "Band"), ("window", "Timing window"), ("age", "Sweep to song")])
        group("Quality", [("markers", "Markers found"), ("timing", "Lost samples"), ("drift", "Clock drift"),
                          ("peak", "CH2 peak"), ("clip", "Clipping")])
        group("Streams", [("mode", "Mode out / in"), ("flags", "Over / underruns"), ("mic", "Mic calibration"), ("src", "Source")])
        for name in (CORRECTED, PLAIN):
            self.meas[f"{name}_match"].setToolTip(
                "The correlation of the source and the microphone inside the Band, after the best single gain and\n"
                "delay. 1 is a perfect copy.")
            self.meas[f"{name}_left"].setToolTip("What remains of the source when the best copy in the recording is taken off it.")
            self.meas[f"{name}_pred"].setToolTip(
                "What the sweep said the match would be. If the match falls well short of it, something changed\n"
                "between the sweep and the song.")
        lay.addStretch(1)
        return w

    # ------------------------------------------------------------------ jobs
    def _browse(self):
        start = str(Path(self.ed_file.text()).parent) if self.ed_file.text() else str(Path.home() / "Music")
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self.win, "Choose a WAV file", start, "WAV audio (*.wav)")
        if path:
            self.ed_file.setText(path)

    def _settings(self):
        """What the run needs, from the controls. Raises ValueError with what is wrong."""
        text = self.ed_file.text().strip()
        if not text or not Path(text).is_file():
            raise ValueError("choose a WAV file first")
        lead = float(self.sp_lead.value())
        spec = MatchSpec(band=(float(self.sp_lo.value()), float(self.sp_hi.value())), lead_in_s=lead,
                         periods=self.cb_window.currentData() if self.grp_cal.isChecked() else None,
                         pass_mark=float(self.sp_pass.value()))
        sweep = SweepSpec(level_dbfs=float(self.sp_sweep.value()), pilot_hz=DEFAULT_PILOT_HZ, lead_in_s=lead)
        excerpt = (Path(text), FS, float(self.sp_start.value()), float(self.sp_dur.value()), float(self.sp_peak.value()))
        options = {"max_boost_db": float(self.sp_boost.value()), "plain": self.chk_plain.isChecked(),
                   "about": {"file": Path(text).name, "file_path": text, "start_s": excerpt[2]}}
        return spec, sweep, excerpt, options

    def _go(self, player, folder, message):
        try:
            spec, sweep, excerpt, options = self._settings()
        except ValueError as err:
            self.win._status(f"Song match: {err}", BAD)
            return

        def job():
            from .music import load_excerpt

            source = load_excerpt(*excerpt)
            return run_match(player, source, FS, spec, sweep, folder=folder, say=self.win.worker.progress.emit, **options)

        self.win._start(job, message, self.on_report)

    def run_capture(self):
        win = self.win
        out_dev, in_dev = win.cb_out.currentData(), win.cb_in.currentData()
        if out_dev is None or in_dev is None:
            win._status("Select an output and an input device", BAD)
            return
        excl, chan, mic = win.chk_excl.isChecked(), win.cb_chan.currentIndex(), win.mic_cal()
        if self.grp_cal.isChecked() and not excl:
            win._status("Song match: tick WASAPI exclusive to calibrate. Through the Windows mixer Equalizer APO would "
                        "correct the sound a second time", BAD)
            return
        fs_rec = int(in_dev.default_fs)

        def player(samples):
            from .audio_io import play_record

            cap = play_record(out_dev, in_dev, samples, FS, fs_rec, out_channel=chan, prefer_exclusive=excl)
            info = {"source": "hardware", "out_device": cap.out_device, "in_device": cap.in_device,
                    "out_mode": cap.out_mode, "in_mode": cap.in_mode, "stream_flags": cap.flags(),
                    "channel": ("Left", "Right")[chan] if chan in (0, 1) else f"Channel {chan}"}
            if mic is not None:
                info[INFO_KEY] = mic.to_info()
            return cap.rec, fs_rec, info

        self._go(player, CAPTURE_DIR, "ACQUIRING ...")

    def run_sim(self):
        seed = [0]

        def player(samples):
            from .sim import simulate_chain

            seed[0] += 1
            rec, _ = simulate_chain(samples, FS, FS, ppm=100.0, noise_dbfs=-75.0, seed=seed[0])
            return rec, FS, {"source": "simulation, +100 ppm"}

        self._go(player, None, "Simulating ...")

    def _load_dialog(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self.win, "Load capture", str(CAPTURE_DIR), "Captures (*.npz)")
        if path:
            self.win.load_path(Path(path))

    def load_path(self, path: Path, blocking: bool = False):
        if blocking:
            self.on_report(load_match_capture(path))
        else:
            self.win._start(lambda: load_match_capture(path), f"Loading {path.name} ...", self.on_report)

    # --------------------------------------------------------------- display
    def _set(self, key, text, color=None):
        lab = self.meas[key]
        lab.setText(text)
        lab.setStyleSheet(f"color: {color};" if color else "")

    def _titles(self, p: Passage | None):
        what = "microphone" if p is None else f"microphone, {p.name}"
        legend = (f"<span style='color:{CH1}'>source</span> &nbsp;<span style='color:{CH2}'>{what}</span>"
                  + (f" &nbsp;<span style='color:{RES}'>difference</span>" if self.chk_diff.isChecked() else ""))
        self.p_all.setTitle(legend + " &nbsp;<span style='color:#d6dde4'>at equal loudness; drag the window to look closer</span>", size="9pt")
        self.p_zoom.setTitle(legend, size="9pt")

    def _mark_changed(self, value: float):
        for line in self.marks if hasattr(self, "marks") else ():
            line.setValue(float(value))
        if self.report is not None:
            self.report.spec = replace(self.report.spec, pass_mark=float(value))
            self._verdict()

    def _verdict(self):
        rep = self.report
        good = rep.passed
        self.lbl_verdict.setText(f"{'PASS' if good else 'FAIL'}   {rep.main.match.correlation:.3f}")
        self.lbl_verdict.setToolTip(f"The {rep.main.name} passage against the pass mark of {rep.spec.pass_mark:g}")
        fill, edge = ("#1d4d2b", "#2f7a45") if good else ("#4a2024", "#8a4a4a")
        self.lbl_verdict.setStyleSheet(f"font-size: 22px; font-weight: 700; padding: 10px; border-radius: 6px; "
                                       f"background: {fill}; border: 2px solid {edge};")

    def _shown(self) -> Passage | None:
        return self.report.passage(self.cb_show.currentText()) if self.report is not None else None

    def _draw_overlay(self):
        p = self._shown()
        self._titles(p)
        if p is None:
            return
        t = np.arange(len(p.x)) / self.report.fs
        for curves in self.curves.values():
            curves[0].setData(t, p.x)
            curves[1].setData(t, p.y)
            curves[2].setData(t, p.difference) if self.chk_diff.isChecked() else curves[2].setData([], [])
        self.p_all.setXRange(0, t[-1], padding=0.01)
        self._magnify()

    def _magnify(self):
        a, b = self.window.getRegion()
        self.p_zoom.setXRange(a, b, padding=0)
        p = self._shown()
        if p is not None and b > a:
            i, j = max(0, int(a * self.report.fs)), max(1, int(b * self.report.fs))
            top = max(float(np.max(np.abs(p.x[i:j]), initial=0.0)), float(np.max(np.abs(p.y[i:j]), initial=0.0)), 1e-4)
            self.p_zoom.setYRange(-1.1 * top, 1.1 * top, padding=0)

    def _place_window(self):
        """Magnify a typical stretch: a loud one whose own match is nearest the middle of them all."""
        p, n = self.report.main, int(MAGNIFIED_S * self.report.fs)
        m = len(p.x) // n
        X, Y = p.x[: m * n].reshape(m, n), p.y[: m * n].reshape(m, n)
        e = np.sum(X**2, 1)
        r = np.sum(X * Y, 1) / np.sqrt(np.maximum(e * np.sum(Y**2, 1), 1e-30))
        loud = np.flatnonzero(e >= np.median(e))
        k = int(loud[np.argmin(np.abs(r[loud] - np.median(r[loud])))])
        self.window.setRegion([k * MAGNIFIED_S, (k + 1) * MAGNIFIED_S])

    def on_report(self, rep: MatchReport):
        self.report = rep
        self.sp_pass.blockSignals(True)
        self.sp_pass.setValue(rep.spec.pass_mark)
        self.sp_pass.blockSignals(False)
        for line in self.marks:
            line.setValue(rep.spec.pass_mark)
        s, info = rep.summary(), rep.info
        self._verdict()
        for name in (CORRECTED, PLAIN):
            p = rep.passage(name)
            for key in ("match", "left", "pred", "worst"):
                self._set(f"{name}_{key}", "not played", DIM)
            if p is not None:
                m = p.match
                self._set(f"{name}_match", f"{m.correlation:.3f}" + ("  inverted" if m.inverted else ""),
                          GOOD if m.correlation >= rep.spec.pass_mark else None)
                self._set(f"{name}_left", f"{m.residual_pct:.0f} %  ({m.residual_db:.1f} dB)")
                short = p.predicted - m.correlation > 0.05
                self._set(f"{name}_pred", f"{p.predicted:.3f}" if np.isfinite(p.predicted) else "no sweep",
                          DIM if not np.isfinite(p.predicted) else WARN if short else None)
                self._set(f"{name}_worst", f"{np.min(p.r):.2f} at {p.t[int(np.argmin(p.r))]:.1f} s" if len(p.r) else "-")
            self.lines["time"][name].setData(*(([], []) if p is None else (p.t, p.r)))
            self.lines["oct"][name].setData(*(([], []) if p is None else (
                [np.sqrt(o[0] * o[1]) for o in p.octaves], [o[2] for o in p.octaves])))
        self.p_time.setXRange(0, s["seconds"], padding=0.01)
        self.p_oct.setXRange(np.log10(rep.spec.band[0]), np.log10(rep.spec.band[1]), padding=0.02)
        start = info.get("start_s")
        self._set("song", str(info.get("file", "-")) + (f", {start:.1f} s to {start + s['seconds']:.1f} s" if start is not None else ""))
        self._set("band", f"{rep.spec.band[0]:.0f} - {rep.spec.band[1]:.0f} Hz")
        self._set("window", s["timing_window"] or "not calibrated", None if s["timing_window"] else DIM)
        age = info.get("sweep_to_song_s")
        self._set("age", f"{age:.0f} s" if age is not None else "-")
        self._set("markers", f"{s['markers_found']} / {s['markers_total']}", GOOD if s["markers_found"] == s["markers_total"] else BAD)
        text, kind = rep.timing_text()
        self._set("timing", text, {"good": GOOD, "warn": WARN, "bad": BAD, "dim": DIM}[kind])
        self._set("drift", f"{s['drift_ppm']:+.2f} ppm")
        self._set("peak", f"{s['rec_peak_dbfs']:.1f} dBFS")
        self._set("clip", "CLIPPED" if s["clipped"] else "none", BAD if s["clipped"] else GOOD)
        self._set("mode", f"{info.get('out_mode', '-')} / {info.get('in_mode', '-')}",
                  WARN if "shared" in (info.get("out_mode"), info.get("in_mode")) else None)
        fl = info.get("stream_flags")
        self._set("flags", f"{fl['input_overflow']} / {fl['output_underflow']}" if fl else "-",
                  None if not fl else GOOD if not sum(fl.values()) else BAD)
        self._set("mic", *mic_readout(info))
        src = info.get("source", "-")
        self._set("src", f"{src} (file)" if "loaded_from" in info else src)

        self.cb_show.blockSignals(True)
        self.cb_show.clear()
        self.cb_show.addItems([p.name for p in rep.passages])
        self.cb_show.blockSignals(False)
        self._place_window()
        self._draw_overlay()
        self.p_all.enableAutoRange(axis="y")
        saved = info.get("saved_to") or info.get("loaded_from") or ""
        self.win._status("Done" + (f"\n{Path(saved).name}" if saved else ""), GOOD)
        QtCore.QTimer.singleShot(0, self.win._fit_side_panels)
