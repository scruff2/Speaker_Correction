"""The guided session's window, worked as a user would. No sound: simulated, or with the step itself replaced."""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from speakercal import guided, guided_ui, scope_ui  # noqa: E402


@pytest.fixture
def pair(tmp_path, monkeypatch):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    monkeypatch.setattr(guided_ui, "ROOT", tmp_path)
    win = scope_ui.ScopeWindow()
    win.cal_settings = tmp_path / "settings.json"
    yield win, win.open_study("guided")
    win.close()
    win.deleteLater()
    app.processEvents()


def finish(w):
    w.worker.wait()
    for _ in range(5):
        QtWidgets.QApplication.processEvents()


def test_a_simulated_session_goes_step_by_step(pair, tmp_path):
    win, w = pair
    assert w.key == "setup" and not w.session.simulated and w.list.count() == 11
    w.begin(simulated=True)
    assert "no sound" in w.lbl_session.text() and "plays sound" not in w.btn_run.text()
    w.btn_next.click()
    assert w.key == "clock" and not w.btn_run.isEnabled() and "Equipment" in w.lbl_found.text()
    w.list.setCurrentRow(0)
    w.btn_run.click()
    assert w.session.status("setup") == guided.PASS
    w.btn_next.click()
    w.btn_run.click()
    assert w.busy() and not w.btn_run.isEnabled() and w.btn_stop.isEnabled() and win.study_running()
    win.run_sim()  # the front panel does not start on top of it
    assert win.worker is None
    finish(w)
    assert w.session.status("clock") == guided.PASS and "ppm" in w.lbl_found.text() and not w.btn_stop.isEnabled()
    w.btn_next.click()
    w.btn_skip.click()
    assert w.session.status("close_left") == "skipped" and w.key == "close_right"
    assert not (tmp_path / "sessions").exists()  # a simulated session leaves nothing among the real ones


def test_results_are_shown_kept_and_taken_up_again(pair, tmp_path, monkeypatch):
    win, w = pair
    umik = {"out": "Speakers", "in": "Microphone (UMIK-1)", "exclusive": True, "angles": [0, 90], "volume": None, "scale": None, "pilot": True}
    monkeypatch.setattr(w, "equipment", lambda: dict(umik))
    monkeypatch.setattr(w, "_rig", lambda: None)
    curve = [0.0] * len(guided.log_grid())
    side = {"curve": curve, "t_f": [100.0, 1000.0], "t20": [0.5, 0.4]}
    monkeypatch.setattr(guided, "run_step", lambda *a: guided.Outcome([(guided.WARN, "a <remark>")], {"Left": side, "Right": side}))
    w.run_step()
    w.key = "spot_1"
    w.refresh()
    assert "plays sound" in w.btn_run.text() and "ceiling" in w.lbl_do.text() and w.map.now == 0
    w.btn_run.click()
    finish(w)
    assert "a &lt;remark&gt;" in w.lbl_found.text() and w.plot.isVisibleTo(w) and "Do it again" in w.btn_run.text()
    path = w.make_report(show=False)
    assert path.exists() and "The room" in path.read_text(encoding="utf-8")

    umik["out"] = "Headphones"
    w.btn_run.click()
    assert "not what this session began with" in w.lbl_status.text() and not w.busy()

    again = guided_ui.GuidedWindow(win)  # the next time the program is started
    assert again.session.folder == w.session.folder and again.session.usable("spot_1") and again.key == "clock"
    again.close()


def test_a_step_that_cannot_be_done_says_why(pair, monkeypatch):
    _, w = pair

    def refuse(*a):
        raise ValueError("the recording is silent")

    monkeypatch.setattr(guided, "run_step", refuse)
    w.begin(simulated=True)
    w.run_step()
    w.key = "clock"
    w.refresh()
    w.btn_run.click()
    finish(w)
    assert w.lbl_status.text() == "the recording is silent" and w.session.status("clock") == "" and w.btn_run.isEnabled()


def test_each_step_uses_the_calibration_for_its_angle(pair):
    from speakercal.mic_cal import INFO_KEY, find_calibrations

    _, w = pair
    if {c.angle for c in find_calibrations()} != {0, 90}:
        pytest.skip("the UMIK-1's files are not here")
    for angle in (0, 90):
        name = w._mic_info(angle)[INFO_KEY]["path"] if "path" in w._mic_info(angle)[INFO_KEY] else str(w._mic_info(angle)[INFO_KEY])
        assert ("90" in name) == (angle == 90)
