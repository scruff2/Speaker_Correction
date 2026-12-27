"""Render the screenshots used by the user manual into docs/images.

    python tools/make_manual_images.py [--front | --sweep | --guided | --pages] [fifine_capture.npz] [builtin_capture.npz]

With --front, only the pictures of the other two modes are drawn; with --sweep, only those of Sweep mode and the windows
opened from it; with --guided, only those of the guided session; with --pages, only Home, Set up, Measure and Listen. The four can run at the same time.

Run it again whenever the front panel changes, then run build_manual.py.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from PySide6 import QtCore, QtWidgets

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from speakercal import scope_ui, ui_common  # noqa: E402
from speakercal.session import analyze, load_capture  # noqa: E402
from speakercal.signals import build_sync_schedule  # noqa: E402
from speakercal.sim import simulate_chain  # noqa: E402

OUT = ROOT / "docs" / "images"


def main() -> int:
    given = [a for a in sys.argv[1:] if not a.startswith("--")]
    fifine = Path(given[0]) if given else ROOT / "captures" / "sync_20261219_104024.npz"
    builtin = Path(given[1]) if len(given) > 1 else ROOT / "captures" / "sync_20261219_104158.npz"
    OUT.mkdir(parents=True, exist_ok=True)

    folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    ui_common.SETTINGS = Path(folder.name) / "settings.json"  # the user's own are neither shown nor changed
    app = QtWidgets.QApplication(sys.argv[:1])
    app.setStyleSheet(scope_ui.STYLE)
    win = scope_ui.ScopeWindow()
    win.show()
    win.show_page("instruments")
    split = win.split
    glw = win.sync_plots

    def settle():
        loop = QtCore.QEventLoop()  # Windows draws a tick mark over some 200 ms
        QtCore.QTimer.singleShot(400, loop.quit)
        loop.exec()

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

    if "--pages" in sys.argv:
        pages(win, settle)
        win.close()
        return 0
    if "--guided" in sys.argv:
        guided_session(win, settle)
        win.close()
        return 0
    if "--sweep" not in sys.argv:
        if "--front" not in sys.argv:
            pages(win, settle)
            guided_session(win, settle)
            win.guided.begin()
            win.show_page("instruments")
        clock_and_music(win, fifine, builtin, settle, show, full, widget, panel, plot)
    if "--front" not in sys.argv:
        sweep_mode(win, settle, full, panel)

    win.close()
    win.deleteLater()
    app.processEvents()
    for p in sorted(OUT.glob("*.png")):
        print(f"{p.name:28} {p.stat().st_size // 1024:>5} KB")
    return 0


def clock_and_music(win, fifine, builtin, settle, show, full, widget, panel, plot):
    # --- real capture with the temporary USB microphone ---------------------
    if fifine.exists():
        show(load_capture(fifine))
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
        win.p_wave.enableAutoRange()

    # --- real capture with the laptop's own microphone ----------------------
    if builtin.exists():
        show(load_capture(builtin))
        full("full_builtin.png")
        plot(win.p_res, "res_builtin.png")
        plot(win.p_eye, "eye_builtin.png")

    # --- real capture through the receiver, with the stream integrity readouts
    receiver = ROOT / "captures" / "sync_20261219_194909.npz"
    if receiver.exists():
        show(load_capture(receiver))
        full("full_integrity.png")
        win.p_wave.setAutoVisible(y=True)
        win.p_wave.setXRange(11.5140, 11.5165, padding=0)
        win.graphs.active.put(0, 11.5145)
        win.graphs.active.put(1, 11.5155)
        full("full_zoom_cursors.png")
        win.p_wave.setAutoVisible(y=False)
        tour(win, load_capture(receiver), show, settle)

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


def tour(win, rep, show, settle):
    """The front panel tall enough to show every control, and where the manual's numbered marks go on it."""
    was = win.size()
    win.resize(1500, 1340)
    show(rep)
    settle()
    win.grab().save(str(OUT / "full_tour.png"))

    def at(w, x, y=0):
        p = w.mapTo(win, QtCore.QPoint(int(x), int(y)))
        return 100.0 * p.x() / win.width(), 100.0 * p.y() / win.height()

    spots = [at(g, g.width() - 12, 8) for g in win._left_area.widget().findChildren(QtWidgets.QGroupBox) if g.isVisible()]
    spots.append(at(win.lbl_status, win.lbl_status.width() - 14, win.lbl_status.height() / 2))
    for g in win.graphs.graphs:
        r = g.item.sceneBoundingRect()
        spots.append(at(g.view, r.right() - 14, r.top() + 14))
    spots.append(at(win.graphs, win.graphs.width() - 14, 18))
    spots += [at(g, g.width() - 12, 8) for g in win._meas_area.widget().findChildren(QtWidgets.QGroupBox) if g.isVisible()]
    for k, (x, y) in enumerate(spots, 1):
        print(f'    <b style="left:{x:.1f}%;top:{y:.1f}%">{k}</b>')
    win.resize(was)


def cursors(bar, a, b):
    """Both cursors on, at these frequencies."""
    bar.active.set_cursors(True)
    bar.active.put(0, a)
    bar.active.put(1, b)


def sweep_mode(win, settle, full, panel):
    # --- on the simulated chain (two reflections and a known distortion)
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
    cursors(win.sweep.graphs, 200.0, 2000.0)
    full("full_sweep.png")
    panel(win._left_area, "panel_sweep_controls.png")
    # --- several sweeps averaged: the left JBL at three positions
    spots = [ROOT / "captures" / f"sweep_{n}.npz" for n in ("20261223_180446", "20261225_145013", "20261225_154745")]
    if all(p.exists() for p in spots):
        from speakercal.average import average_captures
        from speakercal.average_ui import AverageDialog

        view = AverageDialog(win, average_captures(spots, (50.0, 8000.0)))
        view.show()
        settle()
        view.grab().save(str(OUT / "average.png"))
        view.close()
        from speakercal.compare import load_trace

        win.load_path(spots[-1], blocking=True)  # opens with the sweep on screen
        win.sweep.sp_lo.setValue(50)
        compare = win.open_study("compare")
        compare.add([load_trace(p) for p in spots[:2]])
        settle()
        cursors(compare.graphs, 200.0, 2000.0)
        compare.read_at(200.0)
        settle()
        compare.grab().save(str(OUT / "compare.png"))
        compare.close()
    # --- decay: the LRS+ in the audio room, and the JBL in another house
    rooms = [ROOT / "captures" / f"sweep_{n}.npz" for n in ("20261220_200320", "20261225_154745")]
    if all(p.exists() for p in rooms):
        from speakercal.sweep import load_sweep_capture

        decay = win.open_study("decay")
        for k, p in enumerate(rooms):
            decay.put(decay._decay(load_sweep_capture(p)), k == 1)
        decay.cb_which.setCurrentIndex(0)
        settle()
        decay.grab().save(str(OUT / "decay.png"))
        decay.close()
    # --- the distortion test, on the simulated panel
    from speakercal.distortion import run_levels, simulated_player

    test = win.open_study("distortion")
    test.sp_to.setValue(-20)
    test.simulated = True
    test.show_run(run_levels(simulated_player(48000), 48000, test.specs(), "Left"))
    cursors(test.graphs, 63.0, 250.0)
    settle()
    test.grab().save(str(OUT / "distortion.png"))
    test.close()
    lrs_corrections(win, settle)
    live_response(win, settle)
    level_check(win, settle)
    guided_session(win, settle)
    win.set_mode(0)


def lrs_corrections(win, settle):
    """The correction viewer and the Correct songs window with the corrections of the two LRS+."""
    from speakercal.batch_ui import ApoExportDialog, CorrectSongsDialog
    from speakercal.correction_view import CorrectionViewer

    pair, folder, song = ("Left (sweep)", "Right (sweep)"), ROOT / "corrections", Path.home() / "Music" / "Garota de Ipanema - Sergio Mendes.wav"
    viewer = CorrectionViewer(win, folder)
    for k, entry in enumerate(viewer.items):
        ticked = entry["correction"].label in pair
        viewer.lst.item(k).setCheckState(QtCore.Qt.Checked if ticked else QtCore.Qt.Unchecked)
        if ticked:
            viewer.lst.setCurrentRow(k)
    viewer.show()
    settle()
    viewer.lst.scrollToBottom()
    cursors(viewer.graphs, 200.0, 1000.0)
    settle()
    viewer.grab().save(str(OUT / "correction_viewer.png"))
    viewer.close()
    if song.exists():
        songs = CorrectSongsDialog(win, folder, ROOT / "corrected")  # without a settings file: nothing is remembered
        songs.set_pair(*(next(c for c in songs.corrections if c.label == label) for label in pair))
        songs.ed_suffix.setText("corrected, LRS+ listening position")
        songs.add_paths([song])
        shown = r"C:\Users\you\Documents\Speaker_Correction"  # not the name of whoever draws the picture
        songs.ed_dir.setText(shown + r"\corrected")
        songs.show()
        settle()
        songs.grab().save(str(OUT / "correct_songs.png"))
        export = ApoExportDialog(songs, *(next(c for c in songs.corrections if c.label == label) for label in pair), (),
                                 Path(tempfile.mkdtemp()), "LRS+ listening position")
        where = export.ed_dir.text()
        export.export()
        texts = [(w, w.text().replace(where, shown + r"\equalizer_apo")) for w in (export.lbl_plan, export.txt)]
        export.ed_dir.setText(shown + r"\equalizer_apo")
        for w, text in texts:
            w.setText(text)
        export.show()
        settle()
        export.grab().save(str(OUT / "apo_export.png"))
        export.close()
        songs.close()


def live_response(win, settle):
    """The Live response window with three positions kept, in the simulated room."""
    w = win.open_study("response")
    w.start(simulated=True)
    w.timer.stop()  # driven by hand, faster than it would go

    def run(seconds):
        for _ in range(int(10 * seconds)):
            w._tick()

    run(6)
    for cm in (0, 30, 60):
        w.sl_back.setValue(cm)
        run(3)
        w.keep()
        run(5)
    w.sl_back.setValue(20)
    run(9)
    cursors(w.graphs, 60.0, 120.0)
    settle()
    w.grab().save(str(OUT / "live_response.png"))
    w.close()


def level_check(win, settle):
    """The Level check window on a simulated speaker and microphone. The names and the loudness scale are those of real ones."""
    import numpy as np

    from speakercal import audio_io
    from speakercal.level import band_noise
    from speakercal.spl import SplScale

    class Loop:
        def __init__(self, *_a, **_k):
            self.noise, self.at, self.gain, self.rng = 0.03 * band_noise(48000), 0, 0.0, np.random.default_rng(0)

        def start(self):
            pass

        stop = start

        def sound_on(self):
            self.gain = 1.0

        def read(self):
            n = 4800
            x = self.gain * self.noise[(self.at + np.arange(n)) % len(self.noise)] + self.rng.normal(0.0, 6e-5, n)
            self.at += n
            return x

    was, scale, sens, audio_io.LiveLoop = audio_io.LiveLoop, win.spl_scale, win.mic_cal, Loop
    win.spl_scale = lambda mic=None: SplScale(117.1, True, 0.0, "exclusive", "2026-12-26 12:00")
    win.open_level()
    w = win.level_window
    w.lbl_dev.setText("Output: Speakers, Left (0)    Input: Microphone (UMIK-1)    exclusive mode    (simulated)")
    w.start()
    w.timer.stop()
    for _ in range(40):
        w._tick()
    w.btn_scale.setEnabled(True)
    settle()
    w.grab().save(str(OUT / "level_check.png"))
    w.stop()
    w.close()
    audio_io.LiveLoop, win.spl_scale, win.mic_cal = was, scale, sens


def pages(win, settle):
    """Set up with the receiver and the UMIK-1, then Home and Measure part of the way through a simulated session."""
    from datetime import datetime

    from speakercal import guided, guided_ui

    was = win.size()
    win.resize(1474, 752)
    for cb, name in ((win.cb_out, "Speakers (Outlaw RR2160 USB)"), (win.cb_in, "Microphone (UMIK-1)")):
        cb.addItem(name)
        cb.setCurrentText(name)
    win.chosen_by_hand()
    win.remember("volume", {"when": datetime.now().strftime("%Y-%m-%d %H:%M"), "out": win.cb_out.currentText(), "kind": "good", "loud": "74 dB(A)", "text": ""})
    win.show_page("setup")
    settle()
    win.grab().save(str(OUT / "setup.png"))
    real = guided_ui.ROOT
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        guided_ui.ROOT = Path(tmp)
        win.toggle_simulation()
        s = win.guided.session
        win.placed_simulated = {"speakers": {"Left": {"first": 7.4, "best": 5.1}, "Right": {"first": 6.8, "best": 5.6}}}
        s.record("setup", guided.check_setup({"simulated": True}))
        for key in ("clock", "spot_1", "spot_2"):
            s.record(key, guided.run_step(s, win.guided._rig(), key))
        s.skip("close_left")
        s.skip("close_right")
        win.show_page("home")
        settle()
        win.grab().save(str(OUT / "home.png"))
        win.pages["measure"].session = None  # these steps were not done on the page
        win.show_page("measure")
        settle()
        win.grab().save(str(OUT / "measure.png"))
        for key in ("correct", "verify"):
            s.record(key, guided.run_step(s, win.guided._rig(), key))
        listen = win.pages["listen"]
        listen.sure = lambda text: True
        win.show_page("listen")
        listen.install()  # in the pretend Equalizer APO of a simulated session
        settle()
        win.grab().save(str(OUT / "listen.png"))
    guided_ui.ROOT = real
    win.resize(was)


def guided_session(win, settle):
    """The guided session's window, part of the way through a simulated session."""
    from speakercal import guided, guided_ui

    real = guided_ui.ROOT
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        guided_ui.ROOT = Path(tmp)
        w = win.open_study("guided")
        s = guided.Session.new(Path(tmp), w.settings(), simulated=True)
        s.record("setup", guided.check_setup({"simulated": True}))
        for key in ("clock", "spot_1", "spot_2", "spot_3"):
            s.record(key, guided.run_step(s, guided.SimRig(), key))
        s.skip("close_left")
        s.skip("close_right")
        w.open_session(s)
        w.key = "spot_3"
        w.refresh()
        cursors(w.graphs, 63.0, 125.0)
        settle()
        w.grab().save(str(OUT / "guided.png"))
        for key in ("spot_4", "spot_5", "walls"):
            s.record(key, guided.run_step(s, guided.SimRig(), key))
        w.graphs.active.set_cursors(False)
        w.key = "walls"
        w.refresh()
        settle()
        w.grab().save(str(OUT / "guided_reflections.png"))
        w.close()
    guided_ui.ROOT = real


if __name__ == "__main__":
    sys.exit(main())
