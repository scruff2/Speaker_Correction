"""Averaging sweeps made at several microphone positions into one correction."""
from types import SimpleNamespace

import numpy as np
import pytest

from speakercal.average import average_captures, average_reports
from speakercal.correct import Correction, design_correction, flatness_db, predict_response_db, smoothed_response_db
from speakercal.sim import simulate_chain
from speakercal.sweep import SweepSpec, build_sweep_schedule, save_sweep_capture

FS = 48000
F = np.arange(0, 24001, 4.0)
BAND = (100.0, 8000.0)


def speaker(f):
    """What every spot shares: a broad hump and a broad dip."""
    x = np.log2(np.maximum(f, 1.0))
    return 10 ** ((6 * np.exp(-((x - np.log2(300)) / 0.7) ** 2) - 5 * np.exp(-((x - np.log2(2500)) / 0.6) ** 2)) / 20)


def spot(delay_ms, gain_db=0.0, strength=0.6, **info):
    """The speaker with one reflection, whose dips fall at frequencies of its own."""
    h = speaker(F) * (1 + strength * np.exp(-2j * np.pi * F * delay_ms / 1000)) * 10 ** (gain_db / 20)
    return SimpleNamespace(f=F, h_room=h, info={"channel": "Left", "out_device": "A", "in_device": "M", "out_mode": "exclusive", **info})


DELAYS = (0.7, 1.1, 1.6, 2.3, 3.1)


def names(n):
    return [f"sweep_{k}" for k in range(n)]


def test_the_level_of_a_spot_does_not_matter():
    a = average_reports([spot(d) for d in DELAYS], names(5), BAND)
    b = average_reports([spot(d, g) for d, g in zip(DELAYS, (0, 14, -9, 3, -20))], names(5), BAND)
    assert np.max(np.abs(a.correction.gain_db - b.correction.gain_db)) < 1e-6
    assert b.spots[1].level_db - a.spots[1].level_db == pytest.approx(14)


def test_it_finds_what_the_spots_share_and_does_better_at_a_new_spot():
    a = average_reports([spot(d) for d in DELAYS], names(5), BAND, max_boost_db=12)
    c, inb = a.correction, (a.grid >= 150) & (a.grid <= 6000)
    truth = -20 * np.log10(speaker(a.grid))
    err = (c.gain_db - truth)[inb]
    one = design_correction(F, spot(DELAYS[0]).h_room, BAND, max_boost_db=12)
    err_one = (one.gain_db - truth)[inb]
    assert np.std(err) < 0.6 * np.std(err_one)
    ideal = design_correction(F, speaker(F), BAND, max_boost_db=12)  # the speaker known exactly
    new = [spot(d) for d in (0.9, 1.35, 2.0, 2.7)]
    after = [np.mean([flatness_db(a.grid, predict_response_db(x, F, s.h_room), BAND) for s in new]) for x in (c, one, ideal)]
    before = np.mean([flatness_db(a.grid, smoothed_response_db(F, s.h_room)[1], BAND) for s in new])
    # One spot's correction makes other spots worse; the average does as well as knowing the speaker exactly.
    assert after[1] > before > after[0] + 0.3 and after[0] == pytest.approx(after[2], abs=0.15)
    # The leave-one-out figure is an honest forecast of that, and no better than the fit to the spots used.
    assert a.fair == pytest.approx(after[0], abs=0.6) and a.after <= a.fair < a.before and not a.warnings()


def test_identical_spots_give_the_single_correction_and_a_warning():
    a = average_reports([spot(1.1), spot(1.1, 5.0)], names(2), BAND)
    one = design_correction(F, spot(1.1).h_room, BAND, max_boost_db=6)
    assert np.max(np.abs(a.correction.gain_db - one.gain_db)) < 1e-6
    assert a.spread_db < 0.01 and "one position" in a.warnings()[0]


@pytest.mark.parametrize("info, says", [({"channel": "Right"}, "channel"), ({"out_device": "B"}, "output device"),
                                        ({"in_device": "N"}, "the microphone differs"), ({"out_mode": "shared"}, "Equalizer APO"),
                                        ({"mic_cal": {"name": "x.txt", "angle": 90, "f": [1.0], "db": [0.0]}}, "calibration")])
def test_sweeps_that_differ_in_more_than_position_are_refused(info, says):
    with pytest.raises(ValueError, match=says):
        average_reports([spot(1.1), spot(1.6, **info)], names(2), BAND)


def test_from_captures_and_from_the_command_line(tmp_path, monkeypatch, capsys):
    from speakercal import cli

    spec, paths = SweepSpec(dur=4.0), []
    sched = build_sweep_schedule(FS, spec)
    for k, seed in enumerate((1, 2)):
        rec, _ = simulate_chain(sched.samples, FS, FS, ppm=100.0, noise_dbfs=-75.0, seed=seed)
        folder = tmp_path / str(k)
        folder.mkdir()
        paths.append(save_sweep_capture(folder, spec, FS, rec * (1, 0.5)[k], FS, {}, {"source": "simulation", "channel": "Left"}))
    with pytest.raises(ValueError, match="at least two"):
        average_captures(paths[:1])
    with pytest.raises(ValueError, match="twice"):
        average_captures([paths[0], paths[0]])
    np.savez(tmp_path / "music_1.npz", music_spec="{}")
    with pytest.raises(ValueError, match="music_1.npz: not a sweep"):
        average_captures([paths[0], tmp_path / "music_1.npz"])
    monkeypatch.setattr(cli, "CAPTURE_DIR", tmp_path / "captures")
    assert cli.main(["correct", "--capture", str(paths[0]), str(paths[1]), "--label", "Left seat"]) == 0
    said = capsys.readouterr().out
    assert "not designed from" in said and "one position" in said
    (saved,) = (tmp_path / "corrections").glob("correction_*.npz")
    c = Correction.load(saved)
    assert c.label == "Left seat" and c.source.startswith("the average of 2 sweeps")
