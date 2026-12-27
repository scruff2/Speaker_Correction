"""Music-run mode of the front panel.

Traces
------
CH1 (yellow)   the excerpt that was played
CH2 (cyan)     the recording, re-timed onto the playback timebase
RES (magenta)  CH2 minus the best fixed linear filter applied to CH1:
               distortion, noise and anything time-varying in the chain
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from .graph_bar import GraphBar, page
from .correct import Correction, design_correction, export_corrected_wav
from .music import (
    LAG_Q_MIN, MusicReport, analyze_passes, apply_correction, build_music_schedule, load_excerpt,
    load_music_capture, save_music_capture, steady_lag_points,
)
from .signals import lin_to_db
from .mic_cal import mic_title
from .ui_common import BAD, CAPTURE_DIR, CH1, CH2, DIM, GOOD, RES, WARN, fmt_time, mic_readout, set_log_freq_ticks


def fmt_len(seconds: float, short: bool = False) -> str:
    """A model length: milliseconds below one second, seconds above. `short` gives a bare tick label in seconds."""
    if short:
        return f"{seconds:.2g}"
    return f"{seconds * 1e3:.0f} ms" if seconds < 0.995 else f"{seconds:.2f} s"


CORRECTION_DIR = CAPTURE_DIR.parent / "corrections"
CORRECTED_DIR = CAPTURE_DIR.parent / "corrected"


class MusicPanel:
    """Builds the three widgets of the music mode and keeps them in step with a report."""

    def __init__(self, win):
        self.win = win
        self.report: MusicReport | None = None
        self.correction: Correction | None = None  # the correction in hand: designed here or loaded
        self.controls = self._build_controls()
        self.plots = self._build_plots()
        self.page = page(self.plots, self.graphs)
        self.meas_widget = self._build_measurements()
        win.busy_widgets += [self.btn_run, self.btn_sim, self.btn_load]
        self._correction_changed()

    # ---------------------------------------------------------------- panels
    def _build_controls(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)

        src = QtWidgets.QGroupBox("Music")
        f = QtWidgets.QFormLayout(src)
        self.ed_file = QtWidgets.QLineEdit(self._last_file())
        self.ed_file.setPlaceholderText("WAV file")
        self.btn_browse = QtWidgets.QPushButton("Browse...")
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.ed_file, 1)
        row.addWidget(self.btn_browse)
        f.addRow(row)
        self.sp_start = QtWidgets.QDoubleSpinBox(minimum=0, maximum=7200, value=30, decimals=1, suffix=" s")
        self.sp_dur = QtWidgets.QDoubleSpinBox(minimum=5, maximum=600, value=30, decimals=1, suffix=" s")
        self.sp_peak = QtWidgets.QDoubleSpinBox(minimum=-40, maximum=0, value=-1, decimals=0, suffix=" dBFS")
        self.sp_lo = QtWidgets.QDoubleSpinBox(minimum=20, maximum=2000, value=200, decimals=0, suffix=" Hz")
        self.sp_hi = QtWidgets.QDoubleSpinBox(minimum=1000, maximum=20000, value=8000, decimals=0, suffix=" Hz")
        f.addRow("Start at", self.sp_start)
        f.addRow("Length", self.sp_dur)
        f.addRow("Peak level", self.sp_peak)
        self.sp_passes = QtWidgets.QSpinBox(minimum=1, maximum=4, value=1)
        self.sp_passes.setToolTip("Play the excerpt this many times in a row. With 2 or more, the part of the\n"
                                  "recording that differs between passes is measured: that is the noise.")
        f.addRow("Passes", self.sp_passes)
        band_row = QtWidgets.QHBoxLayout()
        band_row.addWidget(self.sp_lo)
        band_row.addWidget(QtWidgets.QLabel("to"))
        band_row.addWidget(self.sp_hi)
        f.addRow("Band", band_row)
        lay.addWidget(src)

        acq = QtWidgets.QGroupBox("Acquire")
        v = QtWidgets.QVBoxLayout(acq)
        self.btn_run = QtWidgets.QPushButton("SINGLE  (play and record)")
        self.btn_run.setObjectName("run")
        self.btn_sim = QtWidgets.QPushButton("Simulated chain")
        self.sp_ppm = QtWidgets.QDoubleSpinBox(minimum=-500, maximum=500, value=35, decimals=1, suffix=" ppm")
        self.btn_load = QtWidgets.QPushButton("Load capture...")
        v.addWidget(self.btn_run)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.btn_sim)
        row.addWidget(self.sp_ppm)
        v.addLayout(row)
        v.addWidget(self.btn_load)
        lay.addWidget(acq)

        corr = QtWidgets.QGroupBox("Correction")
        cv = QtWidgets.QVBoxLayout(corr)
        self.btn_design = QtWidgets.QPushButton("Design from this run")
        self.btn_design.setToolTip("Design the equaliser that flattens the response measured in the run on\n"
                                   "screen, inside the Band. It is saved in the corrections folder.")
        self.sp_boost = QtWidgets.QDoubleSpinBox(minimum=0, maximum=24, value=12, decimals=0, prefix="+", suffix=" dB")
        self.sp_boost.setToolTip("Largest boost the correction may apply. Cut is limited to 24 dB.")
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.btn_design, 1)
        row.addWidget(self.sp_boost)
        cv.addLayout(row)
        self.chk_apply = QtWidgets.QCheckBox("Apply to playback")
        self.chk_apply.setToolTip("Play the excerpt through the correction, and measure the result.")
        cv.addWidget(self.chk_apply)
        self.lbl_corr = QtWidgets.QLabel("none")
        self.lbl_corr.setStyleSheet(f"color: {DIM};")
        self.lbl_corr.setWordWrap(True)
        cv.addWidget(self.lbl_corr)
        self.btn_wav = QtWidgets.QPushButton("Save corrected WAV...")
        self.btn_wav.setToolTip("Write a corrected copy of the whole song at its own sample rate, with the correction\n"
                                "in hand applied to every channel. For a left and a right correction, use Correct songs.")
        self.btn_corr_load = QtWidgets.QPushButton("Load...")
        self.btn_corr_load.setToolTip("Load a saved correction.")
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.btn_wav, 1)
        row.addWidget(self.btn_corr_load)
        cv.addLayout(row)
        self.btn_view = QtWidgets.QPushButton("View corrections...")
        self.btn_view.setToolTip("Show the gain of each correction against frequency: the one in hand, the one this\n"
                                 "run was played through, and any saved one. Several can be overlaid.")
        cv.addWidget(self.btn_view)
        self.btn_batch = QtWidgets.QPushButton("Correct songs...")
        self.btn_batch.setToolTip("Write corrected copies of several songs, the left channel through one saved\n"
                                  "correction and the right channel through another.")
        cv.addWidget(self.btn_batch)
        lay.addWidget(corr)
        self.viewer = None
        self.batch_window = None
        self.btn_view.clicked.connect(self.open_viewer)
        self.btn_batch.clicked.connect(self.open_batch)
        self.btn_design.clicked.connect(self.design_from_run)
        self.btn_corr_load.clicked.connect(self._load_correction_dialog)
        self.btn_wav.clicked.connect(self._save_wav_dialog)

        view = QtWidgets.QGroupBox("Display")
        g = QtWidgets.QGridLayout(view)
        self.chk_ch1 = QtWidgets.QCheckBox("CH1 played")
        self.chk_ch2 = QtWidgets.QCheckBox("CH2 recorded")
        self.chk_res = QtWidgets.QCheckBox("RES residual")
        self.chk_auto = QtWidgets.QCheckBox("Auto-scale")
        self.chk_auto.setToolTip("Scale CH2 and RES so that CH2's peak matches CH1")
        for i, c in enumerate((self.chk_ch1, self.chk_ch2, self.chk_res, self.chk_auto)):
            c.setChecked(True)
            c.toggled.connect(lambda _: self._draw_traces())
            g.addWidget(c, i // 2, i % 2)
        self.cb_lower = QtWidgets.QComboBox()
        self.cb_lower.addItems(["Lower left: coherence", "Lower left: residual vs model length"])
        self.cb_lower.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cb_lower.setMinimumContentsLength(12)
        self.cb_lower.currentIndexChanged.connect(self._show_lower_plot)
        g.addWidget(self.cb_lower, 2, 0, 1, 2)
        lay.addWidget(view)
        lay.addStretch(1)

        self.btn_browse.clicked.connect(self._browse)
        self.btn_run.clicked.connect(self.run_capture)
        self.btn_sim.clicked.connect(self.run_sim)
        self.btn_load.clicked.connect(self._load_dialog)
        return w

    def _build_plots(self) -> QtWidgets.QWidget:
        glw = pg.GraphicsLayoutWidget()
        glw.ci.layout.setRowStretchFactor(0, 5)
        glw.ci.layout.setRowStretchFactor(1, 4)
        glw.ci.layout.setRowStretchFactor(2, 4)

        def plot(row, col, title, xl, yl, colspan=1, logx=False, place=True):
            p = glw.addPlot(row=row, col=col, colspan=colspan) if place else pg.PlotItem()
            p.setTitle(title, color="#d6dde4", size="10pt")
            p.setLabel("bottom", xl)
            p.setLabel("left", yl)
            p.showGrid(x=True, y=True, alpha=0.25)
            for side in ("left", "bottom"):
                p.getAxis(side).enableAutoSIPrefix(False)
            if logx:
                p.setLogMode(x=True, y=False)
                set_log_freq_ticks(p)
            return p

        self.p_wave = plot(0, 0, "", "time in the excerpt (s)", "amplitude (FS)", colspan=2)
        self.p_wave.setDownsampling(auto=True, mode="peak")
        self.p_wave.setClipToView(True)
        self.c_ch1 = self.p_wave.plot(pen=pg.mkPen(CH1, width=1), name="CH1 played")
        self.c_ch2 = self.p_wave.plot(pen=pg.mkPen(CH2, width=1), name="CH2 recorded")
        self.c_res = self.p_wave.plot(pen=pg.mkPen(RES, width=1), name="RES residual")
        self.cur_a = pg.InfiniteLine(angle=90, movable=True, pen=pg.mkPen("#ffffff", style=QtCore.Qt.DashLine),
                                     label="A", labelOpts={"position": 0.95, "color": "#ffffff"})
        self.cur_b = pg.InfiniteLine(angle=90, movable=True, pen=pg.mkPen("#ff8ad8", style=QtCore.Qt.DashLine),
                                     label="B", labelOpts={"position": 0.95, "color": "#ff8ad8"})
        for c in (self.cur_a, self.cur_b):
            self.p_wave.addItem(c)
            c.sigPositionChanged.connect(self._update_cursors)
        self.zone_items: list = []

        self.p_band = plot(1, 0, "Level per third-octave band", "frequency (Hz)", "level (dBFS)", logx=True)
        # The curves are named in the title, in their colours: a legend inside
        # the plot would sit on the curves when the window is short.
        self.c_band_sig = self.p_band.plot(pen=pg.mkPen(CH2, width=1), symbol="o", symbolSize=5, symbolBrush=CH2,
                                           symbolPen=None, name="recorded")
        self.c_band_res = self.p_band.plot(pen=pg.mkPen(RES, width=1), symbol="t", symbolSize=6, symbolBrush=RES,
                                           symbolPen=None, name="residual")
        self.c_band_long = self.p_band.plot(pen=pg.mkPen(WARN, width=1), symbol="s", symbolSize=5, symbolBrush=WARN,
                                            symbolPen=None, name="long model")
        self.c_band_noise = self.p_band.plot(pen=pg.mkPen(DIM, width=1, style=QtCore.Qt.DashLine), symbol="x",
                                             symbolSize=5, symbolPen=DIM, name="idle noise")
        self.c_band_nonrep = self.p_band.plot(pen=pg.mkPen(GOOD, width=1), symbol="d", symbolSize=6,
                                              symbolBrush=GOOD, symbolPen=None, name="not repeatable")
        self._band_title(False)
        self.band_region = pg.LinearRegionItem([np.log10(200.0), np.log10(8000.0)], movable=False,
                                               brush=pg.mkBrush(255, 255, 255, 14), pen=pg.mkPen(None))
        self.band_region.setZValue(-10)
        self.p_band.addItem(self.band_region)

        self.p_h = plot(1, 1, "Frequency response |H|", "frequency (Hz)", "gain (dB)", logx=True)
        self.c_h = self.p_h.plot(pen=pg.mkPen(CH2, width=1), connect="finite", name="this run")
        # With a correction in hand: the smoothed response before it, and its gain.
        self.c_h_before = self.p_h.plot(pen=pg.mkPen("#ffffff", width=1, style=QtCore.Qt.DashLine), name="before")
        self.c_h_gain = self.p_h.plot(pen=pg.mkPen(WARN, width=2), name="correction gain")

        self.p_coh = plot(2, 0, "Coherence", "frequency (Hz)", "coherence", logx=True)
        self.c_coh = self.p_coh.plot(pen=pg.mkPen(CH2, width=1), name="coherence")
        self.p_coh.setYRange(0, 1.02, padding=0)

        # Shares the lower-left position with the coherence plot (Display selects which).
        self.p_sweep = plot(2, 0, "Residual vs model length", "linear model length (s)", "residual (dB)",
                            logx=False, place=False)
        self.p_sweep.setLogMode(x=True, y=False)
        self.c_sweep = self.p_sweep.plot(pen=pg.mkPen(RES, width=1), symbol="o", symbolSize=6, symbolBrush=RES,
                                         symbolPen=None, name="residual")
        self.c_sweep_std = self.p_sweep.plot(pen=None, symbol="o", symbolSize=11, symbolBrush=None,
                                             symbolPen=pg.mkPen("#ffffff", width=1.5))
        self.sweep_floor = pg.InfiniteLine(angle=0, movable=False, pen=pg.mkPen(GOOD, style=QtCore.Qt.DashLine),
                                           label="not repeatable",
                                           labelOpts={"position": 0.25, "color": GOOD, "anchors": [(0.5, 1), (0.5, 1)]})
        self.sweep_floor.setVisible(False)
        self.p_sweep.addItem(self.sweep_floor)
        self.sweep_note = pg.LabelItem(justify="right", color=DIM, size="8pt")
        self.sweep_note.setParentItem(self.p_sweep.vb)
        self.sweep_note.anchor(itemPos=(1, 0), parentPos=(1, 0), offset=(-6, 2))
        self.glw = glw
        self.lower_plot = self.p_coh

        self.p_lag = plot(2, 1, "", "time in the excerpt (s)", "delay (us)")
        self.p_lag.setTitle(
            f"<span style='color:#d6dde4'>Delay, drift removed:</span> <span style='color:{CH2}'>measured</span> &nbsp;"
            f"<span style='color:{WARN}'>followed</span>", size="9pt")
        # What the analysis followed and removed (steps and wander), under the measured points.
        self.c_lag_model = self.p_lag.plot(pen=pg.mkPen(WARN, width=2), name="followed")
        self.c_lag = self.p_lag.plot(pen=None, symbol="o", symbolSize=4, symbolBrush=CH2, symbolPen=None, name="measured")
        self.lag_zone_items: list = []
        self.lag_note = pg.LabelItem(justify="right", color=DIM, size="8pt")
        self.lag_note.setParentItem(self.p_lag.vb)
        self.lag_note.anchor(itemPos=(1, 0), parentPos=(1, 0), offset=(-6, 2))

        def about():
            info = self.report.info if self.report else {}
            saved = info.get("saved_to") or info.get("loaded_from")
            return Path(saved).stem if saved else info.get("source", "")

        self.graphs = GraphBar(about)
        self.graphs.add(self.p_wave, "Traces", x="s", y="", digits=4, view=glw, cursors=(self.cur_a, self.cur_b))
        self.graphs.add(self.p_band, "Band levels", y="dBFS", view=glw)
        self.graphs.add(self.p_h, "Response", view=glw)
        self.graphs.add(self.p_coh, "Coherence", y="", digits=3, view=glw)
        self.graphs.add(self.p_sweep, "Residual vs model length", x="s", view=glw)
        self.graphs.add(self.p_lag, "Delay", x="s", y="us", digits=2, view=glw)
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

        group("Clock", [
            ("drift", "Drift, from the music"),
            ("breaks", "Breaks"),
            ("sizes", "Break sizes"),
            ("times", "Break times"),
            ("masked", "Excluded"),
            ("wander", "Wander rms / pk"),
            ("track", "Timing after fix rms / pk"),
            ("markers", "Markers found"),
        ])
        group("Linear model", [
            ("band", "Band"),
            ("lin", "Explained"),
            ("resid", "Residual"),
            ("coh", "Coherence, median"),
        ])
        group("Residual breakdown", [
            ("models", "Model, standard / long"),
            ("rlong", "Residual, long model"),
            ("late", "Late reverberation"),
            ("nonrep", "Not repeatable (noise)"),
            ("remain", "Repeatable remainder"),
            ("passes", "Passes, delay between"),
        ])
        self.meas["late"].setToolTip("What the long model explains and the standard model does not:\n"
                                     "sound arriving later than the standard model can reach.")
        self.meas["nonrep"].setToolTip("The part of the recording that differs from pass to pass.\n"
                                       "Needs 2 or more passes.")
        self.meas["remain"].setToolTip("Long-model residual minus the non-repeatable part: repeats exactly and is\n"
                                       "not a fixed linear filter of the music. The upper bound on distortion.")
        group("Correction", [
            ("capplied", "Applied in this run"),
            ("cflat", "Flatness in band"),
            ("cbefore", "Flatness before"),
            ("ctrim", "Level trim"),
        ])
        self.meas["cflat"].setToolTip("RMS deviation of the 1/6-octave smoothed response from its own mean,\n"
                                      "inside the Band, every octave counted equally. From the original music\n"
                                      "to the recording, so in a corrected run it includes the correction.")
        self.meas["ctrim"].setToolTip("How much the corrected excerpt was turned down so that its peaks\n"
                                      "stay at the Peak level.")
        group("Levels", [
            ("play", "CH1 rms"),
            ("rec", "CH2 rms"),
            ("peak", "CH2 peak"),
            ("clip", "Clipping"),
        ])
        group("Streams", [
            ("fs", "fs play / rec"),
            ("mode", "Mode out / in"),
            ("flags", "Over / underruns"),
            ("mic", "Mic calibration"),
            ("src", "Source"),
        ])
        group("Cursors", [
            ("ca", "A"),
            ("cb", "B"),
            ("dt", "dt"),
            ("inv", "1/dt"),
        ])
        lay.addStretch(1)
        return w

    # ------------------------------------------------------------------ jobs
    @staticmethod
    def _last_file() -> str:
        """The file used by the most recent music capture, if it still exists."""
        try:
            files = sorted(CAPTURE_DIR.glob("music_*.npz"), key=lambda p: p.stat().st_mtime, reverse=True)
            for p in files[:10]:
                with np.load(p, allow_pickle=False) as d:
                    path = json.loads(str(d["info"])).get("file_path", "")
                if path and Path(path).exists():
                    return path
        except Exception:
            pass
        return ""

    def _browse(self):
        start = str(Path(self.ed_file.text()).parent) if self.ed_file.text() else str(Path.home() / "Music")
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self.win, "Choose a WAV file", start, "WAV audio (*.wav)")
        if path:
            self.ed_file.setText(path)

    def _band(self) -> tuple[float, float]:
        return float(self.sp_lo.value()), float(self.sp_hi.value())

    def _excerpt(self):
        path = Path(self.ed_file.text().strip())
        if not self.ed_file.text().strip() or not path.exists():
            raise ValueError("choose a WAV file first")
        lo, hi = self._band()
        if hi <= lo:
            raise ValueError("the band's high limit must be above its low limit")
        return path, self.sp_start.value(), self.sp_dur.value(), self.sp_peak.value()

    def run_capture(self):
        win = self.win
        out_dev, in_dev = win.cb_out.currentData(), win.cb_in.currentData()
        if out_dev is None or in_dev is None:
            win._status("Select an output and an input device", BAD)
            return
        try:
            path, start, dur, peak = self._excerpt()
        except ValueError as err:
            win._status(f"Music: {err}", BAD)
            return
        chan, excl, band = win.cb_chan.currentIndex(), win.chk_excl.isChecked(), self._band()
        passes = self.sp_passes.value()
        corr = self._correction_to_apply()
        about_mic = win.mic_info()  # kept in the capture, so loading it gives the same result

        def job():
            from .audio_io import play_record

            fs = 48000
            music = load_excerpt(path, fs, start, dur, peak)
            played, trim_db = apply_correction(music, fs, corr) if corr else (music, 0.0)
            sched = build_music_schedule(played, fs)
            fs_rec = int(in_dev.default_fs)
            caps = []
            for k in range(passes):
                if passes > 1:
                    win.worker.progress.emit(f"ACQUIRING  pass {k + 1} of {passes} ...")
                caps.append(play_record(out_dev, in_dev, sched.samples, fs, fs_rec, out_channel=chan,
                                        prefer_exclusive=excl))
            win.worker.progress.emit("Analysing ...")
            cap = caps[0]
            flags = {key: sum(c.flags()[key] for c in caps) for key in cap.flags()}
            modes_out, modes_in = {c.out_mode for c in caps}, {c.in_mode for c in caps}
            info = {"source": "hardware", "file": path.name, "file_path": str(path),
                    "excerpt": f"{start:.1f} s to {start + len(music) / fs:.1f} s, mono mix, peak {peak:.0f} dBFS",
                    "out_device": cap.out_device, "in_device": cap.in_device,
                    "out_mode": "shared" if "shared" in modes_out else cap.out_mode,
                    "in_mode": "shared" if "shared" in modes_in else cap.in_mode,
                    "stream_flags": flags, "passes": passes, "correction": corr.name if corr else "none",
                    "channel": ("Left", "Right")[chan] if chan in (0, 1) else f"Channel {chan}"}
            info.update(about_mic)
            recs = [c.rec for c in caps]
            original = music if corr else None
            rep = analyze_passes(sched, recs, fs_rec, info, band, corr, trim_db, original)
            rep.info["saved_to"] = str(save_music_capture(CAPTURE_DIR, played, fs, recs, fs_rec, rep.summary(), info,
                                                          corr, trim_db, original))
            return rep

        total = passes * (dur + 5)
        win._start(job, f"ACQUIRING  about {total:.0f} s ...", self.on_report)

    def run_sim(self):
        win = self.win
        try:
            path, start, dur, peak = self._excerpt()
        except ValueError as err:
            win._status(f"Music: {err}", BAD)
            return
        ppm, band = self.sp_ppm.value(), self._band()
        passes = self.sp_passes.value()
        corr = self._correction_to_apply()

        def job():
            from .sim import simulate_chain

            fs = 48000
            music = load_excerpt(path, fs, start, dur, peak)
            played, trim_db = apply_correction(music, fs, corr) if corr else (music, 0.0)
            sched = build_music_schedule(played, fs)
            # Each pass gets its own noise and its own start offset, as on hardware.
            recs = [simulate_chain(sched.samples, fs, fs, ppm=ppm, seed=k, offset_s=0.137 + 0.011 * k)[0]
                    for k in range(passes)]
            info = {"source": f"simulation, {ppm:+.1f} ppm", "file": path.name, "file_path": str(path),
                    "passes": passes, "correction": corr.name if corr else "none"}
            return analyze_passes(sched, recs, fs, info, band, corr, trim_db, music if corr else None)

        win._start(job, "Simulating ...", self.on_report)

    # ------------------------------------------------------------ correction
    def _correction_to_apply(self) -> Correction | None:
        return self.correction if (self.correction is not None and self.chk_apply.isChecked()) else None

    def _correction_changed(self):
        """Keep the Correction group and the response plot in step with the correction in hand."""
        c = self.correction
        self.chk_apply.setEnabled(c is not None)
        self.btn_wav.setEnabled(c is not None)
        if c is None:
            self.chk_apply.setChecked(False)
            self.lbl_corr.setText("none: run, then design")
        else:
            self.lbl_corr.setText(f"{c.label + ': ' if c.label else ''}{c.name}\n{c.band[0]:.0f} - {c.band[1]:.0f} Hz, "
                                  f"+{c.max_boost_db:.0f} / -{c.max_cut_db:.0f} dB")
        self._draw_response()
        sweep = getattr(self.win, "sweep", None)  # not there yet while the window is being built
        if sweep is not None and sweep.report is not None:
            sweep.correction_changed()
        if self.viewer is not None and self.viewer.isVisible():
            rep = self.report
            self.viewer.refresh(c, rep.correction if rep is not None else None)

    def design_from_run(self):
        rep = self.report
        if rep is None:
            self.win._status("Correction: run or load a music capture first", BAD)
            return
        source = Path(rep.info.get("saved_to") or rep.info.get("loaded_from") or "").name
        try:
            c = design_correction(rep.f, rep.h, self._band(), max_boost_db=self.sp_boost.value(), source=source,
                                  label=rep.info.get("channel", ""), mic=mic_title(rep.info))
            path = c.save(CORRECTION_DIR)
        except (ValueError, OSError) as err:
            self.win._status(f"Correction: {err}", BAD)
            return
        self.correction = c
        self.chk_apply.setChecked(True)
        self._correction_changed()
        self.win._status(f"Correction designed\n{path.name}\nSINGLE now plays it", GOOD)

    def open_viewer(self):
        """Open the correction viewer, or bring it up to date if it is already open."""
        from .correction_view import CorrectionViewer

        rep = self.report
        applied = rep.correction if rep is not None else None
        trim = rep.correction_trim_db if applied is not None else None
        if self.viewer is None:
            self.viewer = CorrectionViewer(self.win, CORRECTION_DIR, self.correction, applied, trim)
        else:
            self.viewer.refresh(self.correction, applied)
        self.viewer.show()
        self.viewer.raise_()
        self.viewer.activateWindow()

    def open_batch(self):
        """Open the Correct songs window, or bring its lists of corrections up to date if it is already open."""
        from .batch_ui import CorrectSongsDialog

        if self.batch_window is None:
            song = Path(self.ed_file.text().strip()) if self.ed_file.text().strip() else None
            start = song.parent if song is not None and song.parent.is_dir() else None
            self.batch_window = CorrectSongsDialog(self.win, CORRECTION_DIR, CORRECTED_DIR, start,
                                                   CAPTURE_DIR.parent / "correct_songs_settings.json",
                                                   [self.win.cb_out.itemText(k) for k in range(self.win.cb_out.count())])
        else:
            self.batch_window.reload_corrections()
        self.batch_window.show()
        self.batch_window.raise_()
        self.batch_window.activateWindow()

    def _load_correction_dialog(self):
        CORRECTION_DIR.mkdir(parents=True, exist_ok=True)
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self.win, "Load correction", str(CORRECTION_DIR),
                                                        "Corrections and corrected captures (*.npz)")
        if not path:
            return
        try:
            self.correction = Correction.load(Path(path))
        except Exception as err:
            self.win._status(f"Correction: {err}", BAD)
            return
        self._correction_changed()
        self.win._status(f"Correction loaded\n{Path(path).name}", GOOD)

    def _save_wav_dialog(self):
        if self.correction is None:
            return
        src = Path(self.ed_file.text().strip())
        if not self.ed_file.text().strip() or not src.exists():
            self.win._status("Correction: choose a WAV file first", BAD)
            return
        CORRECTED_DIR.mkdir(parents=True, exist_ok=True)
        dst, _ = QtWidgets.QFileDialog.getSaveFileName(self.win, "Save corrected WAV",
                                                       str(CORRECTED_DIR / f"{src.stem} (corrected).wav"),
                                                       "WAV audio (*.wav)")
        if dst:
            self.save_wav(src, Path(dst))

    def save_wav(self, src: Path, dst: Path):
        c = self.correction
        if dst.resolve() == src.resolve():
            self.win._status("Correction: choose a different name from the original file", BAD)
            return

        def done(info):
            self.win._status(f"Saved {Path(info['path']).name}\n{info['seconds']:.0f} s, {info['channels']} ch, "
                             f"{info['sample_rate']} Hz, trim {info['trim_db']:.1f} dB", GOOD)

        self.win._start(lambda: export_corrected_wav(c, src, dst), "Writing corrected WAV ...", done)

    def _draw_response(self):
        """Response plot: this run, and with a correction in hand its 'before' curve and its gain."""
        rep = self.report
        c = rep.correction if (rep is not None and rep.correction is not None) else self.correction
        empty = np.zeros(0)
        if rep is not None:
            keep = rep.f >= 50.0
            if rep.measured_from_original:
                # What was played had the correction in it: show the response measured from the original music.
                mag = lin_to_db(np.abs(rep.h_original[keep]), 1e-9).astype(float)
            else:
                mag = lin_to_db(np.abs(rep.h[keep]), 1e-9).astype(float)
                if rep.correction is not None:
                    mag = mag + rep.correction.gain_at(rep.f[keep]) + rep.correction_trim_db
            mag[rep.coh[keep] < 0.3] = np.nan  # the response is not meaningful where coherence is low
            self.c_h.setData(rep.f[keep], mag)
        if c is None:
            self.c_h_before.setData(empty, empty)
            self.c_h_gain.setData(empty, empty)
            self.p_h.setTitle("Frequency response |H|", color="#d6dde4", size="10pt")
            return
        show = c.f >= 50.0
        self.c_h_before.setData(c.f[show], c.before_db[show])
        self.c_h_gain.setData(c.f[show], c.gain_db[show])
        this = "corrected" if (rep is not None and rep.correction is not None) else "this run"
        self.c_h.opts["name"] = this
        self.p_h.setTitle(
            f"<span style='color:#d6dde4'>|H|:</span> <span style='color:{CH2}'>{this}</span> &nbsp;"
            f"<span style='color:#ffffff'>before</span> &nbsp;<span style='color:{WARN}'>correction gain</span>",
            size="9pt")

    def _show_correction(self, rep: MusicReport, s: dict):
        cs = s.get("correction")
        flat = s["flatness_db"]
        if cs is None:
            self._set("capplied", "no", DIM)
            self._set("cflat", f"{flat:.1f} dB rms")
            self._set("cbefore", "-")
            self._set("ctrim", "-")
            return
        better = cs["flatness_after_db"] < cs["flatness_before_db"]
        self._set("capplied", "yes", GOOD)
        self._set("cflat", f"{cs['flatness_after_db']:.1f} dB rms", GOOD if better else WARN)
        self._set("cbefore", f"{cs['flatness_before_db']:.1f} dB rms")
        self._set("ctrim", f"{cs['trim_db']:.1f} dB")

    def _load_dialog(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self.win, "Load capture", str(CAPTURE_DIR), "Captures (*.npz)")
        if path:
            self.win.load_path(Path(path))

    def load_path(self, path: Path, blocking: bool = False):
        band = self._band()
        if blocking:
            self.on_report(load_music_capture(path, band))
        else:
            self.win._start(lambda: load_music_capture(path, band), f"Loading {path.name} ...", self.on_report)

    # --------------------------------------------------------------- display
    def _set(self, key, text, color=None):
        lab = self.meas[key]
        lab.setText(text)
        lab.setStyleSheet(f"color: {color};" if color else "")

    def on_report(self, rep: MusicReport):
        self.report = rep
        if rep.correction is not None and self.correction is None:
            # A corrected capture was opened with no correction in hand: take the one it carries.
            self.correction = rep.correction
            self._correction_changed()
        s = rep.summary()
        info = rep.info
        n_breaks = s["discontinuities"]

        self._set("drift", f"{s['drift_ppm']:+.3f} ppm")
        self._set("breaks", str(n_breaks), GOOD if n_breaks == 0 else BAD)
        self._set("sizes", ", ".join(f"{v:+.1f}" for v in s["step_samples"]) + " samples" if n_breaks else "-")
        self._set("times", ", ".join(f"{v:.1f}" for v in s["step_times_s"]) + " s" if n_breaks else "-")
        self._set("masked", f"{s['masked_s']:.1f} s", WARN if s["masked_s"] > 0 else None)
        self._set("track", f"{s['song_track_rms_us']:.2f} / {s['song_track_peak_us']:.2f} us")
        if np.isfinite(s["wander_rms_us"]):
            # Amber when a curve was found but is not being followed (too close to the track's scatter).
            notable = s["wander_peak_us"] > 2.0
            self._set("wander", f"{s['wander_rms_us']:.2f} / {s['wander_peak_us']:.2f} us"
                                + ("" if s["wander_tracked"] else "  not followed"),
                      WARN if (notable and not s["wander_tracked"]) else None)
        else:
            self._set("wander", "-")
        self.meas["wander"].setToolTip(
            "Slow drift of the delay about the constant-rate line, found from the music itself.\n"
            "It is followed and removed when it stands clear of the scatter of the delay track\n"
            f"(scatter here: {s['track_scatter_us']:.2f} us).")
        found_all = s["markers_found"] == s["markers_total"]
        self._set("markers", f"{s['markers_found']} / {s['markers_total']}", GOOD if found_all else BAD)

        self._set("band", f"{s['band_hz'][0]:.0f} - {s['band_hz'][1]:.0f} Hz")
        self._set("lin", f"{s['linear_power_pct']:.2f} %")
        self._set("resid", f"{s['residual_db']:.1f} dB")
        self._set("coh", f"{s['coherence_median_300_6k']:.4f}")

        self._show_breakdown(rep, s)

        self._set("play", f"{s['play_rms_dbfs']:.1f} dBFS")
        self._set("rec", f"{s['rec_rms_dbfs']:.1f} dBFS")
        pk = s["rec_peak_dbfs"]
        self._set("peak", f"{pk:.1f} dBFS", GOOD if -20.0 <= pk <= -6.0 else WARN)
        self._set("clip", "CLIPPED" if s["clipped"] else "none", BAD if s["clipped"] else GOOD)

        self._set("fs", f"{s['fs_play_hz']} / {s['fs_rec_hz']} Hz")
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

        # Per-band levels, and the band used for the headline figures.
        self.c_band_sig.setData(rep.band_f, rep.band_sig_db)
        self.c_band_res.setData(rep.band_f, rep.band_res_db)
        ok = np.isfinite(rep.band_noise_db)
        self.c_band_noise.setData(rep.band_f[ok], rep.band_noise_db[ok])
        self.c_band_long.setData(rep.band_f, rep.band_res_long_db)
        if rep.split is not None:
            self.c_band_nonrep.setData(rep.band_f, rep.split.band_nonrep_db)
        else:
            self.c_band_nonrep.setData(np.zeros(0), np.zeros(0))
        self._band_title(rep.split is not None)
        self.band_region.setRegion([np.log10(s["band_hz"][0]), np.log10(s["band_hz"][1])])

        keep = rep.f >= 50.0
        self._draw_response()
        self._show_correction(rep, s)
        self.c_coh.setData(rep.f[keep], rep.coh[keep])

        # A window with too little music in it (silence, a fade-out) gives a
        # meaningless delay, often at the edge of the search range. The analysis
        # does not use those windows, so they are not drawn either.
        # The drift line is taken out, so what shows is what a single drift rate
        # does not explain: steps (dropped samples) and slow wander.
        shown = rep.fine_q >= LAG_Q_MIN
        hidden = int(np.sum(~shown))
        lag = rep.fine_us[shown]
        self.c_lag.setData(rep.fine_t[shown], lag)
        self.c_lag_model.setData(rep.fine_t, rep.fine_model_us)
        # Scale the delay axis to the steady track. A dropped-sample step lasts
        # for the rest of the run, so it stays on scale; an isolated stray
        # window does not agree with its neighbours and is left off scale.
        steady = steady_lag_points(lag, tol=0.5e6 / rep.fs_rec)
        stray = int(np.sum(~steady))
        if np.any(steady):
            lo = min(float(np.min(lag[steady])), float(np.min(rep.fine_model_us)))
            hi = max(float(np.max(lag[steady])), float(np.max(rep.fine_model_us)))
            margin = max(0.15 * (hi - lo), 1.0)
            self.p_lag.setYRange(lo - margin, hi + margin, padding=0)
        self.p_lag.enableAutoRange(axis="x")
        notes = []
        if hidden:
            notes.append(f"{hidden} low-signal hidden")
        if stray:
            notes.append(f"{stray} stray off scale")
        self.lag_note.setText(", ".join(notes))
        for it in self.lag_zone_items:
            self.p_lag.removeItem(it)
        self.lag_zone_items = []
        for st in rep.steps:
            reg = pg.LinearRegionItem(st["zone_s"], movable=False, brush=pg.mkBrush(255, 90, 90, 60))
            self.p_lag.addItem(reg)
            self.lag_zone_items.append(reg)

        self._draw_traces(reset_view=True)
        self.cur_a.setValue(0.25 * rep.t[-1])
        self.cur_b.setValue(0.75 * rep.t[-1])
        self._update_cursors()
        self.graphs.fresh()
        saved = info.get("saved_to") or info.get("loaded_from") or ""
        self.win._status("Done" + (f"\n{Path(saved).name}" if saved else ""), GOOD)
        # The readouts now hold real values, which can be wider than the placeholders were.
        QtCore.QTimer.singleShot(0, self.win._fit_side_panels)

    def _band_title(self, with_passes: bool):
        """Title of the band plot: the name of each curve in its own colour."""
        def key(colour, text):
            return f"<span style='color:{colour}'>{text}</span>"

        line2 = [key(DIM, "idle noise")]
        if with_passes:
            line2.insert(0, key(GOOD, "not repeatable"))
        self.p_band.setTitle(
            "<span style='color:#d6dde4'>Band levels:</span> "
            + " &nbsp;".join([key(CH2, "recorded"), key(RES, "residual"), key(WARN, "long model")])
            + "<br>" + " &nbsp;".join(line2), size="9pt")

    def _show_lower_plot(self, index: int):
        """Put the coherence plot or the model-length sweep in the lower-left position."""
        want = self.p_sweep if index == 1 else self.p_coh
        if want is self.lower_plot:
            return
        self.glw.ci.removeItem(self.lower_plot)
        self.glw.ci.addItem(want, row=2, col=0)
        self.lower_plot = want
        self.graphs.update_list()

    def _show_breakdown(self, rep: MusicReport, s: dict):
        """Readouts and sweep plot for the split of the residual (see separate.py)."""
        sp = rep.split
        self._set("models", f"{s['model_s'] * 1e3:.0f} ms / {fmt_len(s['long_model_s'])}")
        falling = False
        if len(rep.sweep_len_s) < 2 or rep.long_model_s <= rep.model_s:
            # The excerpt is too short to support a model longer than the standard one.
            self._set("rlong", "excerpt too short", DIM)
            self._set("late", "-")
        else:
            # If the last doubling of the model still lowered the residual by much, the
            # room has not been fully absorbed and the long-model figure is an upper limit.
            last_step = float(rep.sweep_resid_db[-2] - rep.sweep_resid_db[-1])
            falling = last_step > 1.0
            self._set("rlong", f"{s['residual_long_db']:.1f} dB" + ("  still falling" if falling else ""),
                      WARN if falling else None)
            late = s["late_reverberation_db"]
            self._set("late", f"{late:.1f} dB" if np.isfinite(late) else "none found")
        if sp is None:
            self._set("nonrep", "needs 2 passes", DIM)
            self._set("remain", "needs 2 passes", DIM)
            self._set("passes", "1")
        else:
            sh = sp.shares_pct()
            self._set("late", self.meas["late"].text() + f"  ({sh['late']:.0f} %)")
            self._set("nonrep", f"{sp.nonrep_db:.1f} dB  ({sh['nonrep']:.0f} %)")
            if sp.remainder_resolved:
                # While the sweep is still falling, some of this is reverberation not yet absorbed.
                self._set("remain", f"{sp.remainder_db:.1f} dB  ({sh['remainder']:.0f} %)", WARN if falling else None)
            else:
                self._set("remain", f"below {sp.remainder_db:.1f} dB", GOOD)
            worst = max(abs(v) for v in sp.pass_delay_us)
            self._set("passes", f"{sp.passes},  {worst:.2f} us")

        n = len(rep.sweep_len_s)
        self.c_sweep.setData(rep.sweep_len_s, rep.sweep_resid_db)
        std = np.isclose(rep.sweep_len_s, rep.model_s)
        self.c_sweep_std.setData(rep.sweep_len_s[std], rep.sweep_resid_db[std])
        ticks = [(float(np.log10(v)), fmt_len(float(v), short=True)) for v in rep.sweep_len_s]
        self.p_sweep.getAxis("bottom").setTicks([ticks[::2] if n > 6 else ticks, []])
        self.sweep_floor.setVisible(sp is not None)
        note = "ring = standard model"
        if sp is not None:
            self.sweep_floor.setValue(sp.nonrep_db)
            lo = min(float(np.min(rep.sweep_resid_db)), sp.nonrep_db)
            hi = float(np.max(rep.sweep_resid_db))
            self.p_sweep.setYRange(lo - 2.0, hi + 1.0, padding=0)
        else:
            self.p_sweep.enableAutoRange(axis="y")
            note += ", noise floor needs 2 passes"
        self.p_sweep.enableAutoRange(axis="x")
        self.sweep_note.setText(note)

    def _draw_traces(self, reset_view: bool = False):
        rep = self.report
        if rep is None:
            return
        gain = 1.0
        if self.chk_auto.isChecked():
            p2 = float(np.max(np.abs(rep.y))) or 1.0
            gain = float(np.max(np.abs(rep.x))) / p2
        empty = np.zeros(0)
        self.c_ch1.setData(rep.t, rep.x) if self.chk_ch1.isChecked() else self.c_ch1.setData(empty, empty)
        self.c_ch2.setData(rep.t, rep.y * gain) if self.chk_ch2.isChecked() else self.c_ch2.setData(empty, empty)
        self.c_res.setData(rep.t, rep.resid * gain) if self.chk_res.isChecked() else self.c_res.setData(empty, empty)
        self.p_wave.setTitle(
            f"<span style='color:{CH1}'>CH1 played</span> &nbsp; "
            f"<span style='color:{CH2}'>CH2 recorded</span> &nbsp; "
            f"<span style='color:{RES}'>RES residual</span> &nbsp; "
            f"<span style='color:#d6dde4'>CH2, RES x{gain:.2f}, {lin_to_db(gain):+.1f} dB</span>",
            size="10pt")
        for it in self.zone_items:
            self.p_wave.removeItem(it)
        self.zone_items = []
        for st in rep.steps:
            reg = pg.LinearRegionItem(st["zone_s"], movable=False, brush=pg.mkBrush(255, 90, 90, 50))
            reg.setZValue(-10)
            self.p_wave.addItem(reg)
            self.zone_items.append(reg)
        if reset_view:
            self.p_wave.enableAutoRange()

    def _update_cursors(self):
        a, b = self.cur_a.value(), self.cur_b.value()
        dt = b - a
        self._set("ca", fmt_time(a))
        self._set("cb", fmt_time(b))
        self._set("dt", fmt_time(dt))
        self._set("inv", f"{1.0 / abs(dt):.3f} Hz" if dt else "--")
