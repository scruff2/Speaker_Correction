"""Render the screenshots used by the user manual into docs/images.

    python tools/make_manual_images.py [fifine_capture.npz] [builtin_capture.npz]

Run it again whenever the front panel changes, then run build_manual.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6 import QtCore, QtWidgets

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from speakercal import scope_ui  # noqa: E402
from speakercal.session import analyze, load_capture  # noqa: E402
from speakercal.signals import build_sync_schedule  # noqa: E402
from speakercal.sim import simulate_chain  # noqa: E402

OUT = ROOT / "docs" / "images"


def song_match(win) -> None:
    """Show a calibrated song match of an artificial signal in a simulated room that changed a little after the sweep."""
    import numpy as np
    from scipy.signal import fftconvolve

    from speakercal.match import MatchSpec, run_match
    from speakercal.waveform import WHOLE_ROOM

    fs, n = 48000, 15 * 48000
    rng = np.random.default_rng(4)
    f, t = np.fft.rfftfreq(n, 1 / fs), np.arange(n) / fs
    x = np.fft.irfft(np.fft.rfft(rng.normal(size=n)) / np.maximum(f, 60.0), n)
    x *= 0.15 + np.exp(-4.0 * (t % 0.5)) * (0.6 + 0.4 * np.sin(2 * np.pi * t / 7.0))
    x *= 0.5 * np.clip(np.minimum(t, t[-1] - t) / 0.02, 0, 1) / np.max(np.abs(x))
    late = np.arange(int(0.3 * fs)) / fs
    room = rng.normal(size=len(late)) * np.exp(-late / 0.05) * 0.03
    room[:200] = 0.0
    room[0] = 1.0
    moved = rng.normal(size=len(late)) * np.exp(-late / 0.05) * 0.005
    moved[:200] = 0.0
    runs = []

    def play(samples):
        h = room if not runs else room + moved
        runs.append(1)
        rec, _ = simulate_chain(fftconvolve(samples, h)[: len(samples) + fs // 2], fs, fs, ppm=100.0, channel=False,
                                nonlinearity=0.0, noise_dbfs=-75.0, seed=len(runs))
        return rec, fs, {"source": "simulation, +100 ppm"}

    win.set_mode(3)
    win.match.ed_file.setText("C:/Music/song.wav")
    win.match.on_report(run_match(play, x, fs, MatchSpec(periods=WHOLE_ROOM), about={"file": "artificial signal", "start_s": 0.0}))


def main() -> int:
    fifine = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "captures" / "sync_20261219_104024.npz"
    builtin = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "captures" / "sync_20261219_104158.npz"
    OUT.mkdir(parents=True, exist_ok=True)

    app = QtWidgets.QApplication(sys.argv[:1])
    app.setStyleSheet(scope_ui.STYLE)
    win = scope_ui.ScopeWindow()
    win.show()
    split = win.centralWidget()
    glw = win.sync_plots

    def settle():
        for _ in range(6):
            app.processEvents()

    def full(name):
        settle()
        win.grab().save(str(OUT / name))

    def widget(index, name):
        settle()
        split.widget(index).grab().save(str(OUT / name))

    def panel(area, name):
        """A whole side panel, including the part a short window would scroll out of view."""
        settle()
        area.widget().grab().save(str(OUT / name))

    def plot(item, name, glw=glw):
        settle()
        pix = glw.grab()
        r = item.sceneBoundingRect()
        tl = glw.mapFromScene(r.topLeft())
        br = glw.mapFromScene(r.bottomRight())
        dpr = pix.devicePixelRatio()
        rect = QtCore.QRect(int(tl.x() * dpr), int(tl.y() * dpr),
                            int((br.x() - tl.x()) * dpr), int((br.y() - tl.y()) * dpr))
        pix.copy(rect).save(str(OUT / name))

    def show(rep):
        win.cb_map.setCurrentIndex(0)
        win._on_report(rep)
        win.p_wave.enableAutoRange()

    # --- real capture with the temporary USB microphone ---------------------
    if fifine.exists():
        show(load_capture(fifine))
        full("full_fifine.png")
        widget(0, "panel_controls.png")
        widget(2, "panel_measure.png")
        plot(win.p_wave, "wave_fifine.png")
        plot(win.p_res, "res_fifine.png")
        plot(win.p_ph, "ph_fifine.png")
        plot(win.p_eye, "eye_fifine.png")
        plot(win.p_fft, "fft_fifine.png")

        # Zoom on the last marker: drift is largest there.
        win.p_wave.setAutoVisible(y=True)
        t0, t1 = 11.5140, 11.5165
        for idx, name in ((2, "wave_zoom_offset.png"), (0, "wave_zoom_linear.png")):
            win.cb_map.setCurrentIndex(idx)
            win.p_wave.setXRange(t0, t1, padding=0)
            plot(win.p_wave, name)
        win.cb_map.setCurrentIndex(0)
        win.p_wave.setXRange(t0, t1, padding=0)
        win.cur_a.setValue(11.5145)
        win.cur_b.setValue(11.5155)
        full("full_zoom_cursors.png")

    # --- real capture with the laptop's own microphone ----------------------
    if builtin.exists():
        show(load_capture(builtin))
        full("full_builtin.png")
        plot(win.p_res, "res_builtin.png")
        plot(win.p_ph, "ph_builtin.png")
        plot(win.p_eye, "eye_builtin.png")

    # --- real capture through the receiver, with the stream integrity readouts
    receiver = ROOT / "captures" / "sync_20261219_194909.npz"
    if receiver.exists():
        show(load_capture(receiver))
        full("full_integrity.png")

    # --- simulated chain -----------------------------------------------------
    sched = build_sync_schedule()
    rec, _ = simulate_chain(sched.samples, sched.fs, sched.fs, ppm=35.0)
    show(analyze(sched, rec, sched.fs, {"source": "simulation, +35.0 ppm"}))
    full("full_sim.png")
    plot(win.p_ph, "ph_sim.png")

    rec, _ = simulate_chain(sched.samples, sched.fs, sched.fs, ppm=35.0, dropout_at_s=6.37)
    show(analyze(sched, rec, sched.fs, {"source": "simulation, dropout at 6.37 s"}))
    full("full_dropout.png")
    plot(win.p_res, "res_dropout.png")

    # --- music-run mode ------------------------------------------------------
    # A two-pass capture, so the residual breakdown is filled in.
    music_clean = ROOT / "captures" / "music_20261219_171529.npz"
    music_breaks = ROOT / "captures" / "music_20261219_134611.npz"
    mg = win.music.plots
    if music_clean.exists():
        win.load_path(music_clean, blocking=True)
        win.music.sp_passes.setValue(2)
        full("full_music.png")
        panel(win._meas_area, "panel_music_measure.png")
        plot(win.music.p_band, "music_band.png", mg)
        plot(win.music.p_h, "music_response.png", mg)
        plot(win.music.p_coh, "music_coherence.png", mg)
        win.music.cb_lower.setCurrentIndex(1)
        plot(win.music.p_sweep, "music_sweep.png", mg)
        win.music.cb_lower.setCurrentIndex(0)
        win.music.p_wave.setAutoVisible(y=True)
        win.music.p_wave.setXRange(17.30, 17.34, padding=0)
        plot(win.music.p_wave, "music_zoom.png", mg)
        win.music.p_wave.enableAutoRange()
    # A run through the receiver whose first pass had a slow timing wander.
    music_wander = ROOT / "captures" / "music_20261219_193848.npz"
    if music_wander.exists():
        win.load_path(music_wander, blocking=True)
        plot(win.music.p_lag, "music_wander.png", mg)
    if music_breaks.exists():
        win.load_path(music_breaks, blocking=True)
        full("full_music_breaks.png")
        plot(win.music.p_lag, "music_lag_breaks.png", mg)
    # A run played through a correction: the capture carries the correction with it.
    music_corrected = ROOT / "captures" / "music_20261219_175952.npz"
    if music_corrected.exists():
        win.load_path(music_corrected, blocking=True)
        win.music.sp_passes.setValue(1)
        win.music.chk_apply.setChecked(True)
        full("full_music_corrected.png")
        plot(win.music.p_h, "music_correction.png", mg)
        panel(win._left_area, "panel_music_controls.png")
        panel(win._meas_area, "panel_music_corrected.png")

    # --- the correction viewer, with the left and right speaker's corrections ticked
    lr_run = ROOT / "captures" / "music_20261219_213245.npz"
    if lr_run.exists():
        win.load_path(lr_run, blocking=True)
        win.music.open_viewer()
        viewer = win.music.viewer
        for k, entry in enumerate(viewer.items):
            wanted = entry["correction"].label in ("Left", "Right")
            viewer.lst.item(k).setCheckState(QtCore.Qt.Checked if wanted else QtCore.Qt.Unchecked)
        settle()
        viewer.grab().save(str(OUT / "correction_viewer.png"))
        viewer.close()
    # --- sweep mode, on the simulated chain (two reflections and a known distortion)
    from speakercal.sweep import SweepSpec, analyze_sweep, build_sweep_schedule

    spec = SweepSpec()
    sweep_sched = build_sweep_schedule(48000, spec)
    rec, _ = simulate_chain(sweep_sched.samples, 48000, 48000, ppm=100.0, nonlinearity=0.3, noise_dbfs=-75.0)
    win.music.correction = None  # no correction from an earlier picture drawn over the sweep
    win.music._correction_changed()
    win.set_mode(2)
    win.sweep.sp_gate.setValue(1.0)
    win.sweep.on_report(analyze_sweep(sweep_sched, spec, rec, 48000,
                                      {"source": "simulation, +100 ppm, with distortion"}, gate_ms=1.0))
    full("full_sweep.png")
    panel(win._left_area, "panel_sweep_controls.png")
    song_match(win)
    full("full_match.png")
    win.set_mode(0)

    win.close()
    win.deleteLater()
    app.processEvents()
    for p in sorted(OUT.glob("*.png")):
        print(f"{p.name:28} {p.stat().st_size // 1024:>5} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
