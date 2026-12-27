"""The guided session's window, worked as a user would. No sound: simulated, or with the step itself replaced."""
import os

import numpy as np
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
    assert w.key == "setup" and not w.session.simulated and w.list.count() == 12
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
    w.graphs.active.set_cursors(True)
    w.graphs.active.put(0, 100.0)
    w.refresh()  # drawn again: the cursors stay where they are
    assert w.graphs.active.on and abs(w.graphs.active.positions()[0] - 100.0) < 1e-6
    assert [(n, a) for n, _, a, _ in w.graphs.active.readings()] == [("Left", 0.0), ("Right", 0.0)]
    path = w.make_report(show=False)
    assert path.exists() and "The room" in path.read_text(encoding="utf-8")

    umik["out"] = "Headphones"
    w.btn_run.click()
    assert "not what this session began with" in w.lbl_status.text() and not w.busy()

    again = guided_ui.GuidedWindow(win)  # the next time the program is started
    assert again.session.folder == w.session.folder and again.session.usable("spot_1") and again.key == "clock"
    again.close()


def test_two_simulated_sessions_are_compared(pair, monkeypatch):
    _, w = pair
    rng, n = np.random.default_rng(0), len(guided.log_grid())

    def measured(session, rig, key, *a):
        level = -5.0 if rig.panels == 1.0 else -11.0
        return guided.Outcome([(guided.PASS, "")], {side: {"curve": [0.0] * n, "t_f": [1000.0], "t20": [0.4 + 0.01 * rng.normal()],
                                                           "early_db": level + 0.2 * rng.normal()} for side in guided.SIDES})

    monkeypatch.setattr(guided, "run_step", measured)
    made = []
    for name in ("20270105_100000", "20270106_100000"):
        w.begin(simulated=True)
        w.session.folder = w.session.captures = w.session.corrections = w.session.folder.with_name(name)
        w.run_step()
        assert not w.btn_compare.isEnabled()
        for k in (1, 2, 3):
            w.key = f"spot_{k}"
            w.refresh()
            w.btn_run.click()
            finish(w)
        made.append(w.session)
    assert "panels" in w.lbl_session.text() and w.btn_compare.isEnabled()  # the second one has panels in it
    assert [o.folder for o in w._others(made[1])] == [made[0].folder]
    path = w.compare_with(made[0], show=False)
    assert path.parent == made[1].folder and "weaker" in w.lbl_status.text()
    assert w.compare_with(w.session, show=False) is None and "same one" in w.lbl_status.text()


def test_new_tape_figures_make_the_reflections_out_of_date(pair):
    _, w = pair
    w.begin(simulated=True)
    s = w.session
    s.results["walls"] = {"status": guided.PASS, "lines": [], "data": {"room": guided.asdict(s.room)}}
    w.key = "walls"
    w.refresh()
    assert w.room_box.isVisibleTo(w) and w.sp_room["forward"].value() == s.room.forward
    w.sp_room["forward"].setValue(300.0)
    assert s.room.forward == 300.0 and s.status("walls") == "old"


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
