"""Every mode of the front panel shows a result, and an old or foreign capture is refused with a message."""
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from speakercal import scope_ui  # noqa: E402
from speakercal.correct import design_correction  # noqa: E402
from speakercal.sim import simulate_chain  # noqa: E402
from speakercal.sweep import SweepSpec, analyze_sweep, build_sweep_schedule, save_sweep_capture  # noqa: E402

FS = 48000


@pytest.fixture(scope="module")
def win():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = scope_ui.ScopeWindow()
    yield w
    w.close()
    w.deleteLater()
    app.processEvents()


def test_the_modes(win):
    assert [win.cb_mode.itemText(i) for i in range(win.cb_mode.count())] == ["Clock synchronization", "Music run", "Sweep"]
    for i in range(3):
        win.set_mode(i)
        assert win.ctrl_stack.currentIndex() == win.plot_stack.currentIndex() == win.meas_stack.currentIndex() == i


def test_sweep_mode_shows_a_sweep_and_designs_from_it(win, tmp_path, monkeypatch):
    from speakercal import sweep_ui

    monkeypatch.setattr(sweep_ui, "CORRECTION_DIR", tmp_path / "corrections")
    spec = SweepSpec(dur=4.0)
    rec, _ = simulate_chain(build_sweep_schedule(FS, spec).samples, FS, FS, ppm=100.0, noise_dbfs=-75.0)
    path = save_sweep_capture(tmp_path, spec, FS, rec, FS, {}, {"source": "simulation"})
    win.load_path(path, blocking=True)
    assert win.cb_mode.currentIndex() == 2 and win.sweep.report is not None
    assert win.sweep.meas["h2"].text() not in ("", "-")
    win.sweep.sp_gate.setValue(3.0)  # a new gate is drawn without the recording being analysed again
    assert win.sweep.meas["gate"].text().startswith("3.0")
    win.sweep.design_from_sweep()
    assert win.music.correction is not None and len(list((tmp_path / "corrections").glob("correction_*.npz"))) == 1
    # Several sweeps, averaged on the worker thread: nothing is saved until the result is accepted.
    second = tmp_path / "sweep_2.npz"
    second.write_bytes(path.read_bytes())
    win.sweep.average_sweeps([path, second])
    win.worker.wait()
    QtWidgets.QApplication.processEvents()
    view = win.sweep.average_view
    assert view.isVisible() and view.table.rowCount() == 3 and "one position" in view.note.text()
    assert len(list((tmp_path / "corrections").glob("correction_*.npz"))) == 1
    view.ed_label.setText("Left seat")
    monkeypatch.setattr(sweep_ui, "CORRECTION_DIR", tmp_path / "averaged")
    view.btn_save.click()
    assert win.music.correction.label == "Left seat" and len(list((tmp_path / "averaged").glob("correction_*.npz"))) == 1
    win.sweep.average_sweeps([path, path])  # refused, with a message
    win.worker.wait()
    QtWidgets.QApplication.processEvents()
    assert "twice" in win.lbl_status.text()
    f = np.linspace(0.0, 24000.0, 4097)
    win.music.correction = design_correction(f, np.ones_like(f))  # another one in hand
    win.music._correction_changed()


@pytest.mark.parametrize("field, says", [("match_spec", "song match"), ("distortion_spec", "distortion test")])
def test_captures_of_other_kinds_are_refused(win, tmp_path, field, says):
    np.savez(tmp_path / "x.npz", **{field: "{}"})
    said = []
    win._status, keep = (lambda text, *a: said.append(text)), win._status
    try:
        win.load_path(tmp_path / "x.npz", blocking=True)
    finally:
        win._status = keep
    assert says in said[0]


def test_the_other_two_modes_show_a_result(win):
    from speakercal.music import analyze_music, build_music_schedule
    from speakercal.session import analyze
    from speakercal.signals import build_sync_schedule

    sched = build_sync_schedule(FS)
    rec, _ = simulate_chain(sched.samples, FS, FS, ppm=35.0)
    win._on_report(analyze(sched, rec, FS, {"source": "simulation"}))
    assert win.report is not None and win.report.clock.drift_ppm == pytest.approx(35.0, abs=0.5)
    x = 0.3 * np.random.default_rng(1).normal(size=5 * FS) / 4.0
    ms = build_music_schedule(x, FS)
    rec, _ = simulate_chain(ms.samples, FS, FS, ppm=35.0)
    win.set_mode(1)
    win.music.on_report(analyze_music(ms, rec, FS, {"source": "simulation"}))
    assert win.music.report is not None
