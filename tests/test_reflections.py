"""Finding where the reflections come from, in the simulated room, whose walls are known. No sound."""
from types import SimpleNamespace

import numpy as np
import pytest

from speakercal import guided as g
from speakercal import reflections as r
from speakercal import report, room_map

PLACES = np.array([p for p, _ in g.SPOTS]) / 100.0
LEAD = 4800
# Half way between the speaker and its mirror images in guided.simulated_room.
WALLS = {"left wall": 2.8, "right wall": 2.8, "wall behind the speakers": 3.5, "wall behind the seat": 1.2, "floor": 1.05, "ceiling": 1.4}


def heard(side, panels=1.0):
    out = []
    for place, _ in g.SPOTS:
        h = np.concatenate([np.zeros(LEAD), g.simulated_room(side, place, panels)])
        out.append((h, LEAD + int(np.argmax(np.abs(h[LEAD : LEAD + 20]))), g.FS))
    return out


@pytest.fixture(scope="module")
def found():
    return {side: r.find(heard(side), PLACES, g.SIM_ROOM.speaker(side)) for side in g.SIDES}


def test_walls_that_both_speakers_agree_on_are_where_they_should_be(found):
    agreed = [v for v in r.merge(found) if v.agreed]
    assert len(agreed) >= 2
    for v in agreed:
        assert abs(v.distance - WALLS[v.name]) < 0.25, v.name
    v = agreed[0]
    assert -20.0 < max(x.level_db for x in v.sides.values()) < -5.0


def test_the_sound_bounces_half_way_along_its_path(found):
    v = next(v for v in r.merge(found) if v.name == "wall behind the speakers")
    for side, x in v.sides.items():
        speaker = g.SIM_ROOM.speaker(side).point()
        path = np.linalg.norm(np.array(x.bounce) - speaker) + np.linalg.norm(x.bounce)
        assert abs(path - np.linalg.norm(speaker) - x.delay_ms * 1e-3 * r.C) < 0.02
        assert np.sign(x.bounce[0]) == (-1 if side == "Left" else 1)


def test_nothing_is_confirmed_in_a_room_without_reflections():
    none = {side: r.find(heard(side, 0.0), PLACES, g.SIM_ROOM.speaker(side)) for side in g.SIDES}
    assert not [v for v in r.merge(none) if v.agreed]


def test_floor_and_ceiling_are_not_judged_with_a_tall_speaker():
    tall, small = g.Room().speaker("Left"), g.SIM_ROOM.speaker("Left")
    assert tall.tall and not small.tall
    below = small.point() * [1, 1, 1] + np.array([0.0, 0.0, -2.1])
    assert r.surface_of(below, small)[0] == "floor" and r.surface_of(tall.point() - [0, 0, 2.1], tall)[0] == ""
    slanted = small.point() + np.array([-2.0, 2.0, 0.0])  # by way of two walls
    assert r.surface_of(slanted, small)[0] == ""


def test_what_cannot_be_worked_out_is_refused():
    irs = heard("Left")
    with pytest.raises(ValueError, match="4 places"):
        r.find(irs[:3], PLACES[:3], g.SIM_ROOM.speaker("Left"))
    with pytest.raises(ValueError, match="too close"):
        r.find(irs, PLACES, r.Speaker(0.1, 0.1))


def test_the_level_of_everything_early():
    loud, soft = (r.early_level(*heard("Left", p)[0]) for p in (1.0, 0.4))
    assert 3.0 < loud - soft < 9.0  # 8 dB for the reflections, less for what the tail adds
    h, i0, fs = heard("Left")[0]
    assert abs(r.early_level(0.1 * h, i0, fs) - loud) < 0.01  # the volume does not matter


def test_the_step_its_map_and_its_report(tmp_path, monkeypatch):
    s = g.Session.new(tmp_path, g.Settings(), simulated=True)
    s.record("setup", g.check_setup({"simulated": True}))
    curve = [0.0] * len(g.log_grid())
    for k in range(1, 6):
        s.record(f"spot_{k}", g.Outcome([(g.PASS, "")], {side: {"capture": f"{side}{k}", "curve": curve, "t_f": [1000.0], "t20": [0.4]} for side in g.SIDES}))
        if k == 3:
            assert "At least 4 places" in s.why_not("walls")
    assert not s.why_not("walls")
    all_ = {side: heard(side) for side in g.SIDES}

    def load(path, band):
        h, i0, fs = all_[path.name[:-1]][int(path.name[-1]) - 1]
        return SimpleNamespace(ir_full=h, i0=i0, fs=fs)

    monkeypatch.setattr(g, "load_sweep_capture", load)
    s.record("walls", g.run_step(s, None, "walls"))
    s = g.Session.load(s.folder)
    d = s.data("walls")
    assert s.status("walls") == g.PASS and d["surfaces"] and s.room == g.SIM_ROOM
    drawing = room_map.draw(d, room_map.SCREEN)
    assert drawing.count("<rect") == 2 + sum(len(v["sides"]) for v in d["surfaces"] if v["name"] in room_map.WALLS)
    assert "Where the reflections come from" in report.build(s)
    s.record("spot_2", g.Outcome([(g.PASS, "")], s.data("spot_2")))
    assert s.status("walls") == "old"
