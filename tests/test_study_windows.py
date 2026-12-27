"""The windows opened from Sweep mode: compare, decay and distortion, worked as a user would. No sound."""
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from speakercal import distortion_ui, scope_ui, sweep_ui  # noqa: E402
from speakercal.correct import Correction  # noqa: E402
from speakercal.distortion import DistortionModel, LevelRun, TestSpec, run_levels, simulated_player  # noqa: E402
from speakercal.sim import simulate_chain  # noqa: E402
from speakercal.sweep import SweepSpec, build_sweep_schedule, save_sweep_capture  # noqa: E402

FS = 48000


@pytest.fixture(scope="module")
def win():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = scope_ui.ScopeWindow()
    yield w
    w.close()
    w.deleteLater()
    app.processEvents()


@pytest.fixture(scope="module")
def sweeps(tmp_path_factory):
    folder, spec, out = tmp_path_factory.mktemp("sweeps"), SweepSpec(dur=4.0), []
    for seed in (1, 2):
        rec, _ = simulate_chain(build_sweep_schedule(FS, spec).samples, FS, FS, ppm=100.0, noise_dbfs=-75.0, seed=seed)
        path = save_sweep_capture(folder, spec, FS, rec, FS, {}, {"source": "simulation", "channel": "Left"})
        out.append(path.rename(folder / f"sweep_{seed}.npz"))
    return out


def finish(window):
    window.worker.wait()
    QtWidgets.QApplication.processEvents()


def test_compare_starts_with_the_sweep_on_screen_and_exports_it(win, sweeps, tmp_path):
    win.load_path(sweeps[0], blocking=True)
    c = win.open_study("compare")
    assert len(c.traces) == 1
    curve = tmp_path / "from_rew.txt"
    curve.write_text("* a comment\n" + "\n".join(f"{f:.1f} {70 + k % 3}" for k, f in enumerate(np.geomspace(20, 20000, 60))))
    c.add_files([sweeps[1], curve])
    finish(c)
    assert len(c.traces) == 3
    c.read_at(1000.0)
    assert win.open_study("compare") is c and len(c.traces) == 3  # opened again, it is as it was left


def test_decay_shows_one_sweep_and_then_two(win, sweeps):
    win.load_path(sweeps[0], blocking=True)
    d = win.open_study("decay")
    assert len(d.traces) == 1 and "sweep_1" in d.note.text()
    d.load(sweeps[1], second=True)
    finish(d)
    assert [t.name for t in d.traces] == ["sweep_1", "sweep_2"] and d.cb_which.currentIndex() == 1
    d.cb_map.setCurrentIndex(1)
    d.read_at(1000.0, 0.05)
    assert "dB" in d.lbl_status.text()


def test_target_and_dips_go_into_the_correction(win, sweeps, tmp_path, monkeypatch):
    monkeypatch.setattr(sweep_ui, "CORRECTION_DIR", tmp_path)
    win.load_path(sweeps[0], blocking=True)
    p = win.sweep
    p.sp_slope.setValue(-1.0)
    p.design_from_sweep()
    c = win.music.correction
    lo, hi = c.band
    mid = (c.f > 2 * lo) & (c.f < hi / 2)
    assert np.polyfit(np.log2(c.f[mid]), c.shape_db[mid], 1)[0] == pytest.approx(-1.0, abs=0.02)
    assert "-1" in Correction.load(c.path).target
    (tmp_path / "bad.txt").write_text("nothing here")
    p.set_curve(tmp_path / "bad.txt")
    assert p.curve is None and "Target" in win.lbl_status.text()
    (tmp_path / "house.txt").write_text("20 6\n200 0\n20000 -4\n")
    p.set_curve(tmp_path / "house.txt")
    assert p.curve is not None and p.btn_curve.text() == "No curve"
    p.set_curve(None)
    p.sp_slope.setValue(0.0)
    p.chk_dips.setChecked(False)
    p.design_from_sweep()
    assert win.music.correction.target.startswith("flat") and not win.music.correction.dips
    p.chk_dips.setChecked(True)


def test_distortion_window(win, tmp_path, monkeypatch):
    monkeypatch.setattr(distortion_ui, "CORRECTION_DIR", tmp_path)
    d = win.open_study("distortion")
    assert d.sp_to.maximum() == -20.0  # the limit that protects the speakers
    d.sp_to.setValue(-40)
    assert not d.btn_run.isEnabled()
    d.sp_to.setValue(-26)
    assert [s.level_dbfs for s in d.specs()] == [-32.0, -29.0, -26.0] and d.btn_run.isEnabled()

    run = run_levels(simulated_player(FS), FS, [TestSpec(level_dbfs=v, dur=6.0) for v in (-26.0, -20.0)], "Left")
    d.simulated = True
    d.show_run(run)
    assert not d.btn_save.isEnabled() and "Simulated" in d.note.text()
    d.simulated = False
    d.show_run(run)
    assert d.table.columnCount() == 5 and d.btn_save.isEnabled()
    assert float(d.table.item(0, 4).text()) > 15.0  # 2nd harmonic, 40 to 60 Hz: lower by this once corrected
    d.ed_label.setText("Left panel")
    d.save()
    (path,) = tmp_path.glob("distortion_*.npz")
    assert DistortionModel.load(path).label == "Left panel"
    d.show_run(LevelRun(run.plain[:1], None, "stopped by hand"))
    assert "Stopped by hand" in d.note.text() and not d.btn_save.isEnabled()

    # Correct songs lists it, and wants one for each speaker or none.
    from speakercal.batch_ui import CorrectSongsDialog

    songs = CorrectSongsDialog(win, tmp_path, tmp_path / "out", settings_path=tmp_path / "settings.json")
    assert "Left panel" in songs.cmb_model["Left"].itemText(1) and songs.distortion() is None
    songs.cmb_model["Left"].setCurrentIndex(1)
    with pytest.raises(ValueError, match="both speakers"):
        songs.distortion()
    songs.cmb_model["Right"].setCurrentIndex(1)
    assert len(songs.distortion()) == 2
    songs.close()
