"""The guided session: its checks, what it keeps, and a whole session in the simulated room. No sound."""
import json

import numpy as np
import pytest

from speakercal import guided as g
from speakercal import report
from speakercal.average import average_captures
from speakercal.correct import Correction, log_grid
from speakercal.distortion import DistortionModel
from speakercal.signals import db_to_lin
from speakercal.sweep import MAX_SWEEP_DBFS, SweepSpec, build_sweep_schedule
from speakercal.target import Target

SWEEP = SweepSpec(dur=4.0, pilot_hz=12000.0)
UMIK = {"out": "Speakers", "in": "Microphone (UMIK-1)", "exclusive": True, "angles": [0, 90], "pilot": True, "scale": None,
        "volume": {"level_db": 0.0, "min_db": -96.0, "max_db": 24.0, "percent": 80.0, "hardware": True, "muted": False}}


def kinds(lines):
    return [k for k, _ in lines]


def test_the_equipment_check():
    assert g.check_setup(UMIK).status == g.PASS
    for change, status, says in (({"out": ""}, g.FAIL, "No output"), ({"in": "Microphone (fifine)"}, g.FAIL, "needs the UMIK-1"),
                                 ({"angles": [0]}, g.FAIL, "90 degrees"), ({"exclusive": False}, g.WARN, "Equalizer APO"),
                                 ({"volume": None}, g.WARN, "could not be read"), ({"volume": {**UMIK["volume"], "muted": True}}, g.FAIL, "muted"),
                                 ({"pilot": False}, g.WARN, "pilot is off")):
        out = g.check_setup({**UMIK, **change})
        assert out.status == status and any(says in text for _, text in out.lines), change


def test_the_clock_check():
    good = {"clipped": False, "markers_found": 12, "markers_total": 12, "integrity_ok": True, "discontinuities": 0,
            "discontinuity_samples": [], "drift_ppm": 40.0, "resid_rms_us": 0.4}

    def status(pilot=True, **change):
        return g.Outcome(g.judge_clock({**good, **change}, pilot)).status

    assert status() == g.PASS
    assert status(clipped=True) == status(markers_found=5) == status(integrity_ok=False) == g.FAIL
    assert status(markers_found=11) == status(resid_rms_us=60.0) == g.WARN
    # The UMIK-1 loses single samples: the sweeps repair them, if they have the pilot.
    slips = {"discontinuities": 2, "discontinuity_samples": [-1.0, -1.02]}
    assert status(**slips) == g.PASS and status(pilot=False, **slips) == g.FAIL
    assert status(discontinuities=1, discontinuity_samples=[-480.0]) == g.FAIL


def test_settings_and_results_come_back_as_they_were(tmp_path):
    s = g.Settings(SWEEP, (150.0, 6000.0), 4.0, Target(-0.5, (20.0, 20000.0), (1.0, -1.0), "mine"), True, -29.0, 6.0)
    assert g.Settings.from_dict(json.loads(json.dumps(s.to_dict()))) == s
    assert [t.level_dbfs for t in s.levels()] == [-35.0, -32.0, -29.0]
    with pytest.raises(ValueError, match="cannot go above"):
        g.Settings(loudest_dbfs=-19.0)

    # The volume goes up for the distortion test only, and the steps say so.
    said = {step.key: step.do for step in g.steps(s)}
    assert "up by 6 dB" in said["close_left"] and "up by 6 dB" in said["close_right"]
    assert "back down" in said["spot_1"] and not any("volume" in said[k] for k in ("spot_2", "verify"))
    assert not any("back down" in step.do or "Turn the volume" in step.do for step in g.steps(g.Settings(raise_db=0.0)))

    one = g.Session.new(tmp_path, s)
    one.record("setup", g.Outcome([(g.FAIL, "no")]))
    assert not one.file.exists() and "Equipment" in one.why_not("clock")  # nothing worth keeping yet
    one.equipment = UMIK
    one.record("setup", g.check_setup(UMIK))
    one.record("clock", g.Outcome([(g.WARN, "x")], {"a": np.array([1.23456789, np.nan]), "b": np.float32(2.0), "c": np.True_}))
    two = g.Session.load(one.folder)
    assert two.results == one.results and two.settings == s and two.status("clock") == g.WARN
    assert two.data("clock") == {"a": [1.2346, None], "b": 2.0, "c": True}
    assert g.list_sessions(tmp_path) == [one.folder]
    # Real sessions put their files where the rest of the program looks for them.
    assert two.captures == tmp_path / "captures" and two.corrections == tmp_path / "corrections"


def test_doing_a_step_again_makes_what_rests_on_it_out_of_date(tmp_path):
    s = g.Session.new(tmp_path, g.Settings(SWEEP), simulated=True)
    ok = g.Outcome([(g.PASS, "")])
    s.record("setup", ok)
    assert s.why_not("correct") and s.why_not("verify") and not s.why_not("spot_3")
    for key in ("spot_1", "spot_2", "correct", "verify"):
        s.record(key, ok)
    s.record("clock", ok)
    assert s.status("verify") == g.PASS
    s.record("correct", ok)
    assert s.status("correct") == g.PASS and s.status("verify") == "old"
    s.record("spot_2", g.Outcome([(g.FAIL, "")]))
    assert s.status("correct") == "old" and s.spots() == ["spot_1"] and "Two" in s.why_not("correct").title()
    s.skip("close_left")
    s.skip("spot_1")  # already done: stays
    assert s.status("close_left") == "skipped" and s.usable("spot_1")
    assert g.list_sessions(tmp_path) == []  # simulated ones are not offered


def test_other_equipment_is_refused(tmp_path):
    s = g.Session.new(tmp_path, g.Settings(SWEEP))
    s.equipment = UMIK
    assert not g.equipment_changed(s, {**UMIK, "volume": None})
    assert "output device" in g.equipment_changed(s, {**UMIK, "out": "Headphones"})
    assert "(on)" in g.equipment_changed(s, {**UMIK, "exclusive": False})


def correction(gain):
    grid = log_grid()
    return Correction(grid, gain, np.zeros_like(grid), (200.0, 8000.0), 12.0, 24.0, 6, 0.0, created="2026-12-26 12:00:00")


def test_a_corrected_sweep_stays_under_the_limit_and_changes_only_the_sweep():
    grid = log_grid()
    c = correction(6.0 * np.exp(-0.5 * (np.log2(grid / 1000.0) / 0.5) ** 2))
    for level in (-30.0, MAX_SWEEP_DBFS):
        spec = SweepSpec(dur=4.0, level_dbfs=level, pilot_hz=12000.0)
        plain = build_sweep_schedule(g.FS, spec)
        sched, trim = g.corrected_schedule(spec, c)
        assert np.max(np.abs(sched.samples)) <= db_to_lin(MAX_SWEEP_DBFS) * 1.0001
        assert (trim == 0.0) == (level == -30.0) and trim > -7.0
        seg = next(v for v in sched.segments if v.kind == "music")
        assert np.array_equal(sched.samples[: seg.start], plain.samples[: seg.start])
        assert np.array_equal(sched.samples[seg.start + seg.length :], plain.samples[seg.start + seg.length :])


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """A whole simulated session but for the right speaker's distortion test, which takes as long as the rest."""
    s = g.Session.new(tmp_path_factory.mktemp("guided"), g.Settings(SWEEP), simulated=True)
    s.record("setup", g.check_setup({"simulated": True}))
    rig = g.SimRig()
    for key in ("clock", "close_left", "spot_1", "spot_2", "spot_4", "correct", "verify"):
        s.record(key, g.run_step(s, rig, key))
    return s


def test_a_whole_session(session):
    s = session
    assert all(s.status(k) == g.PASS for k in ("clock", "close_left", "spot_1", "spot_2", "spot_4", "correct")), s.results
    assert abs(s.data("clock")["drift_ppm"] - 60.0) < 0.1
    d = s.data("close_left")
    assert d["total_after"] < d["total_before"] - 10.0 and (s.folder / d["model"]).exists()
    for side in g.SIDES:
        made, seen = s.data("correct")[side], s.data("verify")[side]
        # What was measured with the correction playing is what was expected of a place not measured.
        assert seen["after"] < 0.65 * seen["before"] and abs(seen["after"] - made["fair"]) < 0.6
        c = Correction.load(s.corrections / made["file"])
        assert c.label.startswith(side) and "3 places" in c.label
    m = DistortionModel.load(s.corrections / s.data("correct")["Left"]["distortion"])
    assert m.trusted and m.label.startswith("Left") and s.data("correct")["Right"]["distortion"] is None
    f, t = report.decay_at_seat(s)
    assert 0.25 < np.nanmedian(t[(f > 300) & (f < 4000)]) < 0.45  # the simulated room's is 0.35 s


def test_a_corrected_sweep_is_not_averaged_with_plain_ones(session):
    paths = [next(session.captures.glob(f"sweep_*_left_{k}.npz")) for k in ("plain", "corrected")]
    with pytest.raises(ValueError, match="played through a correction"):
        average_captures(paths)


def test_a_microphone_that_was_not_moved_is_noticed(session):
    class Same(g.SimRig):
        def player(self, side, angle, place):
            return super().player(side, angle, g.SPOTS[1][0])

    out = g.run_spot(session, Same(), 3)
    assert out.status == g.WARN and sum("same response as at place 2" in text for _, text in out.lines) == 2

    class Mono(g.SimRig):
        def player(self, side, angle, place):
            return super().player("Left", angle, place)

    assert any("both channels" in text for _, text in g.run_spot(session, Mono(), 5).lines)


def test_stopping_by_hand(session):
    with pytest.raises(ValueError, match="stopped"):
        g.run_spot(session, g.SimRig(), 3, should_stop=lambda: True)


def test_the_report(session):
    text = report.write(session).read_text(encoding="utf-8")
    v = session.data("verify")["Left"]
    assert "<b>Simulated.</b>" in text and f"<td class=n>{v['before']:.1f}</td><td class=n>{v['after']:.1f}</td>" in text
    assert "distortion at -26 dBFS" in text and "Every step" in text and "3 of 5 places" in text
    assert text.count("<svg") == 2 * 2 + 2 + 1 and "nan" not in text.lower().replace("nance", "")
    assert "http" not in text  # nothing is fetched from anywhere
    # With nothing measured it still reads.
    empty = g.Session.new(session.folder.parent.parent, g.Settings(SWEEP), simulated=True)
    assert "has not been done" in report.build(empty)


@pytest.mark.parametrize("explained, status", [(98.0, g.PASS), (85.0, g.WARN)])
def test_a_sweep_that_something_disturbed_is_pointed_out(monkeypatch, explained, status):
    from types import SimpleNamespace

    monkeypatch.setattr(g, "_judge_level", lambda *_: [(g.PASS, "Left: 50 dB over the noise")])
    lines = g.judge_sweep("Left", SimpleNamespace(explained_pct=explained))
    assert max(lines, key=lambda v: g.RANK[v[0]])[0] == status
