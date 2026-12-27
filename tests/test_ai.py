"""The commands for an AI assistant. No sound: real steps are stopped before they play, or play into a simulated room."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from speakercal import ai, apo, apo_install, apo_live, batch, guided, mic_volume, single, ui_common
from speakercal.audio_io import DeviceInfo

RR, UMIK, LAPTOP = "Speakers (RR2160 MkII)", "Microphone (UMIK-1)", "Speakers (Realtek(R) Audio)"
HERE = Path(__file__).resolve().parent.parent


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    """Runs a command as an AI would, on folders of its own. Returns (exit code, answer)."""
    monkeypatch.setattr(ai, "ROOT", tmp_path / "real")
    monkeypatch.setattr(ai, "SIM_ROOT", tmp_path / "sim")
    monkeypatch.setattr(ai, "STOP_FILE", tmp_path / "stop")
    monkeypatch.setattr(ui_common, "SETTINGS", tmp_path / "settings.json")
    monkeypatch.setattr(single, "WINDOW", f"speakercal.test.window.{os.getpid()}")
    monkeypatch.setattr(single, "AI", f"speakercal.test.ai.{os.getpid()}")
    monkeypatch.setattr(ai, "devices", lambda: [])

    def go(*argv):
        code = ai.main([str(a) for a in argv])
        return code, json.loads(capsys.readouterr().out)  # one JSON object and nothing else

    return go


@pytest.fixture
def real(run, tmp_path, monkeypatch):
    """The receiver and the UMIK-1 look connected. Whatever would be played is counted instead."""
    devs = [DeviceInfo(k, name, "Windows WASAPI", i, o, 48000.0) for k, (name, i, o) in enumerate(((LAPTOP, 0, 2), (RR, 0, 2), (UMIK, 1, 0)))]
    monkeypatch.setattr(ai, "devices", lambda: devs)
    monkeypatch.setattr(mic_volume, "read_or_none", lambda name: None)
    monkeypatch.setattr(mic_volume, "playing_to", lambda: RR)
    monkeypatch.setattr(apo_install, "attached", lambda name: True)
    folder = tmp_path / "config"
    folder.mkdir()
    (folder / "config.txt").write_text("# theirs\n")
    monkeypatch.setattr(apo_live, "find_config_dir", lambda: folder)
    played = []

    def player(self, side, angle, place):
        played.append((side, self.out_dev.name))
        return guided.SimRig().player(side, angle, place)

    monkeypatch.setattr(guided.Rig, "player", player)
    run.played, run.config = played, folder
    return run


def test_two_commands_do_a_whole_simulated_session(run):
    """An AI that only does what `next` says gets there, without a question."""
    code, a = run("status", "--sim")
    assert code == 0 and a["result"]["session"] is None and a["next"]["command"].endswith("new --sim")
    code, a = run("new", "--sim", "--dur", "3", "--without", "distortion")
    assert a["next"]["command"].endswith("run --sim") and a["next"]["who"] == "ai" and not a["next"]["needs_user_yes"]
    code, a = run("run", "--sim")
    r = a["result"]
    assert code == 0 and [d["key"] for d in r["done"]] == ["clock", *(f"spot_{k}" for k in range(1, 6)), "correct", "verify"]
    assert "Installed as" in r["correction"] and Path(r["report"]).is_file() and r["summary"][0]["basis"] == "measured"
    assert a["next"]["who"] == "user" and [m["command"].split()[3] for m in a["next"]["also_possible"]] == ["step", "report"]
    code, a = run("status", "--sim")
    assert a["result"]["listening"]["heard"] == "corrected" and a["result"]["listening"]["is_this_sessions_correction"]
    assert run("listen", "off", "--sim")[1]["result"]["heard"] == "uncorrected"
    assert run("listen", "on", "--sim")[1]["result"]["heard"] == "corrected"
    assert run("listen", "back", "--sim")[1]["error"]["code"] == "nothing_before"

    code, a = run("session", "--sim")
    r = a["result"]
    assert r["simulated"] and [v for v in r["summary"] if v["after"] < v["before"]]
    correct = next(s for s in r["steps"] if s["key"] == "correct")
    assert correct["figures"]["Left"]["expected_elsewhere"] > 0 and "gain" not in correct["figures"]["Left"] and len(json.dumps(a)) < 12000
    assert run("session", "--sim", "--step", "correct")[1]["result"]["figures"]["Left"]["gain"]["db_at_hz"]["1000"] is not None
    made = sorted(guided.list_sessions(ai.SIM_ROOT, True)[0].glob("sweep_*.npz"))[0]
    a = run("measurement", made)[1]["result"]
    assert a["status"] == "pass" and "over the noise" in a["findings"][0]["text"]
    full = next(s for s in run("session", "--sim", "--full")[1]["result"]["steps"] if s["key"] == "correct")
    assert len(full["figures"]["Left"]["gain"]) == len(ai.log_grid())
    assert run("step", "walls", "--sim")[1]["ok"]
    assert run("sessions", "--sim")[1]["result"]["sessions"][0]["checked_by_measurement"]
    assert run("sessions")[1]["result"]["sessions"] == []  # not among the real ones


def test_nothing_plays_without_the_users_yes(real):
    code, a = real("new", "--out", "RR2160", "--dur", "3")
    assert code == 0 and a["next"]["needs_user_yes"] and "microphone" in a["next"]["user_does_first"]
    code, a = real("run", "--at", "spot_1")
    assert code == 3 and a["error"]["code"] == "needs_user_yes" and real.played == []
    code, a = real("step", "clock")
    assert code == 3 and a["error"]["code"] == "needs_user_yes" and real.played == []
    assert "13 s of chirps" in a["error"]["ask_the_user"] and a["error"]["then_run"].endswith("step clock --user-agreed")
    assert real("session")[1]["result"]["steps"][1]["status"] == ""
    code, a = real("step", "clock", "--user-agreed")
    assert code == 0 and a["result"]["step"]["status"] in ("pass", "warn") and real.played == [("Left", RR)]
    assert a["next"]["command"].endswith("run --at close_left") and a["next"]["needs_user_yes"]
    ai.STOP_FILE.write_text("stop")  # a stop that comes after the end does nothing: this very process would be gone
    time.sleep(0.3)
    code, a = real("step", "spot_1")
    assert code == 3 and len(real.played) == 1  # one yes is for one step


def quick(monkeypatch, bad=()):
    """Every step gives a result at once; those in `bad` fail the first time, or always if named twice."""
    bad, did = list(bad), []

    def run_step(s, rig, key, say):
        did.append(key)
        if key in bad:
            bad.remove(key)
            return guided.Outcome([(guided.FAIL, "Left: only 12 dB over the noise.")])
        side = {"before": 3.0, "after": 1.5, "fair": 1.7, "file": "none", "distortion": None}
        return guided.Outcome([(guided.PASS, "fine")], {side_: side for side_ in guided.SIDES} if key in ("correct", "verify") else {})

    monkeypatch.setattr(guided, "run_step", run_step)
    monkeypatch.setattr("speakercal.report.build", lambda s: "report")
    return did


def test_one_yes_covers_the_session_and_only_the_microphone_stops_it(real, monkeypatch):
    from test_apo_install import pair

    monkeypatch.setattr(ai, "pair_of", lambda s: pair())
    did = quick(monkeypatch, bad=["spot_2"])
    real("new", "--out", "RR2160")
    code, a = real("run")
    text = a["error"]["ask_the_user"]
    assert "pointing at the ceiling" in text and "back down" not in text  # what the first place needs, not only the clock check before it
    assert code == 3 and "RR2160" in text and "9 times" in text and "minutes of sound" in text and "Equalizer APO" in text and "200 to 8000 Hz" in text
    code, a = real("run", "--without", "distortion")
    assert "6 times" in a["error"]["ask_the_user"] and a["error"]["then_run"].endswith("run --at spot_1 --user-agreed --without distortion")
    a, asked = real(*a["error"]["then_run"].removeprefix(ai.RUN).split())[1], []
    assert did == ["clock", "spot_1"]  # both at the seat, so in one go
    while a["next"]["who"] != "user":
        assert not a["next"]["needs_user_yes"]
        code, no = real("run")  # not told where the microphone is
        assert code == 3 and no["error"]["code"] == "needs_microphone" and no["error"]["then_run"] == a["next"]["command"]
        asked.append(a["next"]["user_does_first"])
        code, a = real(*a["next"]["command"].removeprefix(ai.RUN).split())
        assert code == 0
    assert len(asked) == 5 and did == ["clock", "spot_1", "spot_2", "spot_2", "spot_3", "spot_4", "spot_5", "correct", "verify"]  # the failed one twice
    assert "Installed as RR2160" in a["result"]["correction"] and apo_live.read_all(real.config)[0].state == apo_live.ON
    assert real("listen", "off")[0] == 0  # the yes holds for this too


def test_the_volume_is_only_turned_back_when_it_was_turned_up(real, monkeypatch):
    s = guided.Session.new(ai.ROOT, ai.defaults())
    for key in ("setup", "clock"):
        s.record(key, guided.Outcome([]))
    s.skip("close_left")
    s.skip("close_right")
    assert ai.hands(s, "spot_1").startswith("Put the microphone at the seat")
    s.record("close_left", guided.Outcome([]))
    assert ai.hands(s, "spot_1").startswith("Turn the volume back down")


def test_the_yes_ends(real, monkeypatch):
    did = quick(monkeypatch, bad=["clock", "clock"])
    real("new", "--out", "RR2160")
    code, a = real("run", "--at", "spot_1", "--user-agreed")
    assert did == ["clock", "clock"] and a["result"]["done"][-1]["status"] == "fail"  # once more by itself, then the user has to know
    s = guided.Session.load(guided.list_sessions(ai.ROOT)[0])
    assert ai.agreed(s)
    for when in ("2026-01-01T10:00:00", "2199-01-01T10:00:00", "nonsense"):
        s.equipment["agreed"] = when
        s.save()
        assert real("run", "--at", "spot_1")[1]["error"]["code"] == "needs_user_yes"


def test_a_correction_that_does_not_help_is_not_installed(real, monkeypatch):
    from test_apo_install import pair

    monkeypatch.setattr(ai, "pair_of", lambda s: pair())
    quick(monkeypatch)
    before = (real.config / "config.txt").read_bytes()
    for helps, words, says in ((False, (), "does not show"), (True, ("--without", "install"), "as was asked")):
        monkeypatch.setattr(ai.journey, "helps", lambda side, helps=helps: helps)
        real("new", "--out", "RR2160", *words)
        s = guided.Session.load(guided.list_sessions(ai.ROOT)[0])
        for k in ai.journey.MEASURE:
            s.record(k, guided.Outcome([(guided.PASS, "")]))
        code, a = real("run", "--at", "verify", "--user-agreed")
        if code == 3:  # the correction is made before the microphone is needed again
            code, a = real(*a["error"]["then_run"].removeprefix(ai.RUN).split())
        if a["next"]["command" if "command" in a["next"] else "what"].endswith("--at verify"):
            code, a = real("run", "--at", "verify")
        assert says in a["result"]["correction"] and (real.config / "config.txt").read_bytes() == before


def test_it_does_not_measure_with_the_wrong_things(real, monkeypatch):
    code, a = real("new")
    assert code == 2 and a["error"]["code"] == "no_speakers" and RR in a["error"]["playback"]
    code, a = real("new", "--out", "JBL")
    assert a["error"]["code"] == "speakers_missing"
    assert real("new", "--out", "RR2160", "--level", "-10")[0] == 2
    with monkeypatch.context() as m:
        m.setattr(ai, "devices", lambda: [DeviceInfo(0, RR, "Windows WASAPI", 0, 2, 48000.0)])
        assert real("new", "--out", "RR2160")[1]["error"]["code"] == "microphone_missing"
    assert real("new", "--out", "RR2160")[0] == 0
    monkeypatch.setattr(ai, "devices", lambda: [DeviceInfo(0, LAPTOP, "Windows WASAPI", 0, 2, 48000.0)])
    code, a = real("step", "clock", "--user-agreed")
    assert a["error"]["code"] == "equipment_changed" and real.played == []
    code, a = real("status")
    assert a["next"]["who"] == "user" and "Level check" in a["next"]["what"] and "Look again" not in a["next"]["what"]


def test_the_window_and_the_commands_do_not_write_one_session(real):
    real("new", "--out", "RR2160")
    h = single.hold(single.WINDOW)
    try:
        assert single.held(single.WINDOW) and single.hold(single.WINDOW) is None
        for words in (("new", "--out", "RR2160"), ("step", "clock", "--user-agreed"), ("step", "clock", "--skip")):
            assert real(*words)[1]["error"]["code"] == "window_open"
        assert real("status")[1]["result"]["window_open"] and real.played == []
    finally:
        single.let_go(h)
    assert not single.held(single.WINDOW)


def test_installing_for_real_asks_first(real, monkeypatch):
    from test_apo_install import pair

    apo.export_apo(*pair(2.0), real.config, "Old", "RR2160 MkII Speakers", rates=(48000,))
    (real.config / "config.txt").write_text("Include: Old\\Old.txt\n")
    real("new", "--out", "RR2160")
    monkeypatch.setattr(ai, "pair_of", lambda s: pair())
    before = (real.config / "config.txt").read_bytes()
    for do in ("install", "on", "off"):
        code, a = real("listen", do)
        assert code == 3 and (real.config / "config.txt").read_bytes() == before
    assert "Old is no longer used" in real("listen", "install")[1]["error"]["ask_the_user"]
    code, a = real("listen", "install", "--user-agreed")
    assert code == 0 and a["result"]["is_this_sessions_correction"]
    assert batch.load_settings(ui_common.SETTINGS)["previous"] == {"speakers (rr2160 mkii)": "Old"}  # where the window looks for it
    code, a = real("listen", "back", "--user-agreed")
    assert a["result"]["installed"] == "Old"


PLAYING = """
import sys, time
from pathlib import Path
from speakercal import ai, guided, single
single.WINDOW, single.AI, ai.STOP_FILE, ai.ROOT = sys.argv[1] + ".window", sys.argv[1] + ".ai", Path(sys.argv[2]) / "stop", Path(sys.argv[2])
s = guided.Session.new(ai.ROOT, ai.defaults())
s.equipment["agreed"] = ai.datetime.now().isoformat()
s.record("setup", guided.Outcome([], {}))
ai.real_rig = lambda s: None
def long(*_):
    print("sounding", file=sys.stderr, flush=True)
    time.sleep(60)
guided.run_step = long
sys.exit(ai.main(["run", "--at", "spot_1"]))
"""


def test_stop_silences_at_once_and_uses_up_the_yes(run, tmp_path, monkeypatch):
    monkeypatch.setattr(ai, "ROOT", tmp_path)
    names = f"speakercal.test.{os.getpid()}"
    single.AI, single.WINDOW = names + ".ai", names + ".window"  # put back by the fixture
    assert not run("stop")[1]["result"]["stopped"]
    p = subprocess.Popen([sys.executable, "-c", PLAYING, names, str(tmp_path)], cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        while "sounding" not in p.stderr.readline():
            assert p.poll() is None
        t0 = time.monotonic()
        assert run("stop")[1]["result"]["stopped"] and time.monotonic() - t0 < 3
        out, _ = p.communicate(timeout=5)
        assert json.loads(out)["error"]["code"] == "stopped" and p.returncode == 2
    finally:
        p.kill()
    s = guided.Session.load(guided.list_sessions(tmp_path)[0])
    assert "clock" not in s.results and s.usable("setup") and "agreed" not in s.equipment


def test_mistakes_are_answered_in_json(run, tmp_path, monkeypatch):
    for words, code in ((("nonsense",), "bad_command"), (("step", "spot_9"), "bad_command"), (("step", "clock"), "no_session"), (("session", "--session", "x"), "no_such_session"),
                        (("measurement", "none.npz"), "no_such_file"), (("measurement", str(HERE / "AGENTS.md")), "not_a_measurement"), (("listen", "install", "--sim"), "no_session")):
        n, a = run(*words)
        assert n == 2 and not a["ok"] and a["error"]["code"] == code and a["error"]["fix"], a
    monkeypatch.setitem(ai.COMMANDS, "sessions", (lambda args: 1 / 0, ""))
    assert run("sessions")[1]["error"]["code"] == "unexpected"


def test_the_guide_and_the_introduction_name_every_command():
    text = (HERE / "AGENTS.md").read_text(encoding="utf-8")
    assert all(f"`{name}" in text for name in ai.COMMANDS) and (HERE / "CLAUDE.md").read_text().strip() == "@AGENTS.md"
    assert all(key in text for key in ("clock", "close_left", "verify", "walls"))


def test_a_curve_is_told_in_thirds():
    grid = ai.log_grid()
    assert ai.short({"a": [1, 2], "c": list(np.zeros(len(grid)))})["c"]["db_at_hz"]["1000"] == 0.0 and "values" in ai.short([0.0] * 100)


def test_the_defaults_are_the_windows(monkeypatch):
    from PySide6 import QtWidgets

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from speakercal import names
    from speakercal.scope_ui import ScopeWindow

    win = ScopeWindow()
    assert win.guided.settings().to_dict() == ai.defaults().to_dict()
    fields = [w for w in win.findChildren(QtWidgets.QWidget) if isinstance(w, names.FIELDS) and w.objectName() != "qt_spinbox_lineedit" and not isinstance(w.parentWidget(), QtWidgets.QComboBox)]
    assert len(fields) > 40 and all(w.accessibleName() for w in fields)
    assert win.cb_out.accessibleName() == "Output" and app is not None
