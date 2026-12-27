"""The pages of the main window, worked as a user would. No sound: simulated, or refused before any."""
import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from speakercal import audio_io, batch, guided, guided_ui, scope_ui, ui_common  # noqa: E402

REALTEK, RR, ARRAY, UMIK = "Speakers (Realtek(R) Audio)", "Speakers (RR2160 USB Audio)", "Microphone Array (Intel Smart Sound)", "Microphone (UMIK-1)"


class Device:
    def __init__(self, name, out):
        self.name, self.label, self.default_fs = name, name, 48000.0
        self.index, self.hostapi, self.max_in, self.max_out = 0, "Windows WASAPI", 0 if out else 1, 2 if out else 0


@pytest.fixture
def bench(tmp_path, monkeypatch):
    """Makes windows on a computer with the devices asked for, and settings of its own."""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    monkeypatch.setattr(guided_ui, "ROOT", tmp_path)
    monkeypatch.setattr(ui_common, "SETTINGS", tmp_path / "settings.json")
    from speakercal import apo_live_ui

    monkeypatch.setattr(apo_live_ui, "default_output_name", lambda: REALTEK)
    there, made = [], []

    def refuse(*_, **__):
        raise AssertionError("this would have made a sound")

    for name in ("play_record", "LiveLoop"):
        monkeypatch.setattr(audio_io, name, refuse)
    monkeypatch.setattr(audio_io, "list_devices", lambda *_: [Device(n, n.startswith("Speakers")) for n in there])

    def make(*names):
        there[:] = names
        win = scope_ui.ScopeWindow()
        made.append(win)
        return win

    make.there = there
    yield make
    for win in made:
        win.close()
        win.deleteLater()
    app.processEvents()


def item(win, key):
    return next(i for i in win.setup_items if i.key == key)


def finish(win):
    win.guided.worker.wait()
    for _ in range(6):
        QtWidgets.QApplication.processEvents()


def test_the_tests_keep_off_the_users_settings():
    assert Path(ui_common.SETTINGS).parent != Path(ui_common.CAPTURE_DIR).parent


def test_the_first_start_and_the_next(bench):
    win = bench(REALTEK, RR, ARRAY)
    assert win.page_name() == "home" and win.cb_out.currentText() == REALTEK
    assert item(win, "out").short == "not confirmed" and item(win, "mic").status == guided.FAIL
    win.pages["home"].btn_go.click()
    assert win.page_name() == "setup"
    page = win.pages["setup"]
    page.boxes["out"].setCurrentIndex(1)
    page.boxes["out"].activated.emit(1)
    assert win.cb_out.currentText() == RR and item(win, "out").status == guided.PASS
    page.btn_use.click()
    assert win.page_name() == "setup" and "in red" in page.lbl_status.text()  # the laptop's microphone will not do
    again = bench(REALTEK, RR, ARRAY, UMIK)
    assert again.cb_out.currentText() == RR and again.cb_in.currentText() == UMIK


def test_a_missing_speaker_is_not_replaced_and_is_found_again(bench, monkeypatch):
    batch.save_settings(ui_common.SETTINGS, {"setup": {"out": RR, "in": UMIK, "exclusive": False}, "apo": {"kept": 1}})
    win = bench(REALTEK, ARRAY, UMIK)
    assert win.cb_out.currentIndex() == -1 and "not connected" in item(win, "out").short and not win.chk_excl.isChecked()
    win.go_on()
    assert win.page_name() == "setup"
    win.pages["setup"].chk_excl.click()  # this must not make it forget the speakers
    assert batch.load_settings(ui_common.SETTINGS)["setup"]["out"] == RR and batch.load_settings(ui_common.SETTINGS)["apo"] == {"kept": 1}
    monkeypatch.setattr(audio_io, "rescan", lambda: None)
    bench.there.append("Speakers (2- RR2160 USB Audio)")
    win.pages["setup"].btn_again.click()
    assert item(win, "out").status == guided.PASS and "RR2160" in win.cb_out.currentText()


def test_nothing_is_played_with_the_wrong_microphone(bench, monkeypatch):
    win = bench(RR, ARRAY)
    monkeypatch.setattr(guided, "run_step", lambda *_: pytest.fail("a step was started"))
    win.show_page("measure")
    page = win.pages["measure"]
    assert "plays sound" in page.btn_go.text() and not page.lbl_volume.isHidden()
    page.btn_go.click()
    assert not win.guided.busy() and "Not started" in page.lbl_status.text() and not page.lbl_status.isHidden()


def test_the_level_check_is_remembered(bench):
    win = bench(RR, UMIK)
    win.volume_set("good", "Good level.", "74 dB(A)")
    assert item(win, "volume").status == guided.PASS and "74 dB(A)" in win.strip.parts["volume"][1].text()


def test_from_measuring_to_corrected_in_simulation(bench, tmp_path, monkeypatch):
    win = bench(REALTEK, ARRAY)
    win.resize(1474, 752)
    win.sweep.sp_dur.setValue(3)
    home, page = win.pages["home"], win.pages["measure"]
    home.btn_sim.click()
    assert "SIMULATED" in win.strip.lbl_session.text() and win.next_job() == "place"
    win.show_page("instruments")
    assert "for real" in win.strip.lbl_session.text()  # the instruments do play
    win.show_page("place")
    live = win.study["response"]
    assert not live.btn_run.isEnabled() and win.open_study("response") is live
    live.start(simulated=True)
    win.pages["place"].btn_on.click()
    live.close()
    assert win.page_name() == "measure" and live.loop is None
    page.btn_go.click()
    assert win.guided.busy() and page.btn_go.text() == "Stop after this sound" and not page.chips["spot_1"].isEnabled()
    finish(win)
    assert "Clocks and audio are fine" in page.lbl_head.text() and page.todo() == "close_left"
    page.btn_skip.click()
    page.btn_skip.click()
    for k in (1, 2):
        assert page.todo() == f"spot_{k}"
        page.btn_go.click()
        finish(win)
    assert "Good measurement" in page.lbl_head.text() and len(page.curves[0]) == 4  # two speakers, over the other place's two
    page.choose("spot_1")
    assert page.shown == "spot_1" and page.todo() == "spot_3"
    for tab in (1, 2, 3):
        page.tabs.button(tab).click()
        if page.loader.isRunning():
            page.loader.wait()
        for _ in range(4):
            QtWidgets.QApplication.processEvents()
        assert len(page.curves[tab]) == (4 if tab == 2 else 2) and page.stack.currentIndex() == tab
    page._open_capture("Right")
    assert win.page_name() == "instruments" and win.cb_mode.currentIndex() == 2
    win.show_page("measure")
    assert not page.btn_other.isHidden()
    if win.worker is not None:
        win.worker.wait()  # the sweep opened above: nothing starts while it is being read
    page.btn_other.click()
    assert win.guided.busy(), win.guided.said
    finish(win)
    done = win.pages["correct"]
    assert win.page_name() == "correct" and "Corrections made" in done.lbl_head.text() and done.todo() == "verify"
    done.btn_go.click()
    finish(win)
    assert "The corrections help" in done.lbl_head.text() and win.next_job() == "listen"
    hear = win.pages["listen"]
    monkeypatch.setattr(hear, "sure", lambda text: seen.append(text) or answer[0])
    done.btn_go.click()
    assert win.page_name() == "listen" and not hear.btn.isEnabled() and "install" in win.next_text()
    seen, answer = [], [False]
    hear.btn_install.click()
    assert "Simulated speakers only" in seen[0] and "quieter" in seen[0] and win.listen_now().live is None  # not without a yes
    answer[0] = True
    hear.btn_install.click()
    now = win.listen_now()
    assert now.on and now.mine and hear.btn.text() == "CORRECTED" and hear.btn_install.isHidden() and hear.btn_back.isHidden()
    hear.btn.click()
    assert "UNCORRECTED" in hear.btn.text() and win.listen_now().mine
    hear.btn.click()
    assert win.listen_now().on
    win.show_page("home")
    assert home.rows["listen"].mark.text() == "✓"
    assert "measured" in home.rows["correct"].text.text() and home.btn_report.isEnabled()
    home.btn_sim.click()
    assert not win.guided.session.simulated and win.guided.session.status("clock") == ""
    assert "placed" not in batch.load_settings(ui_common.SETTINGS) and not (tmp_path / "corrections").exists()


def test_the_correction_goes_to_the_speakers_it_was_measured_on(bench, tmp_path, monkeypatch):
    from speakercal import apo, apo_install, apo_live, mic_volume
    from test_apo_install import pair

    folder = tmp_path / "config"
    folder.mkdir()
    apo.export_apo(*pair(2.0), folder, "Old", "RR2160 USB Audio Speakers", rates=(48000,))
    (folder / "config.txt").write_text("Include: Old\\Old.txt\n")
    monkeypatch.setattr(apo_live, "find_config_dir", lambda: folder)
    monkeypatch.setattr(apo_install, "attached", lambda name: False)
    monkeypatch.setattr(mic_volume, "playing_to", lambda: REALTEK)
    batch.save_settings(ui_common.SETTINGS, {"setup": {"out": REALTEK, "in": UMIK}})
    win = bench(REALTEK, RR, UMIK)
    s, page = win.guided.session, win.pages["listen"]
    s.equipment = {"out": RR}
    monkeypatch.setattr(win, "session_pair", pair)
    monkeypatch.setattr(page, "_show_mine", lambda *_: None)
    monkeypatch.setattr(page, "sure", lambda text: "Old is no longer used" in text)
    win.show_page("listen")
    assert "not attached to RR2160" in page.lbl_warn.text() and "Windows is playing to Realtek" in page.lbl_warn.text()
    page.install()
    now = win.listen_now()
    assert now.mine and now.live.device == "RR2160 USB Audio Speakers" and page.btn_back.text() == "Go back to Old" and not page.btn_back.isHidden()
    page.go_back()
    assert win.listen_now().live.stem == "Old" and "Go back to RR2160" in page.btn_back.text()


def test_closing_waits_for_the_sound_to_end(bench):
    win = bench(REALTEK, ARRAY)
    win.show()
    win.toggle_simulation()
    win.show_page("measure")
    win.pages["measure"].btn_go.click()
    win.close()
    assert win.isVisible() and win.guided.stop
    finish(win)
    assert not win.isVisible()
