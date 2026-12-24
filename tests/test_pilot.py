"""Single samples lost or repeated by the recording device: flagged by the clock check, and found
from the timing pilot and undone in a sweep."""
import json

import numpy as np
import pytest

from speakercal.correct import design_correction
from speakercal.pilot import track_pilot
from speakercal.session import analyze
from speakercal.signals import build_sync_schedule
from speakercal.sim import simulate_chain
from speakercal.sweep import (DEFAULT_PILOT_HZ, MAX_PILOT_DBFS, MAX_SWEEP_DBFS, SweepSpec, analyze_sweep, build_sweep_schedule,
                              load_sweep_capture, pilot_signal, save_sweep_capture)

FS = 48000
BAND = (200.0, 8000.0)
PLAIN = SweepSpec(level_dbfs=-20.0)
PILOT = SweepSpec(level_dbfs=-20.0, pilot_hz=DEFAULT_PILOT_HZ)


def at(clock, sched, spec, hz=None, t_play=None) -> int:
    """Index in the recording of the moment the sweep passes `hz`, or of a playback time."""
    seg = next(s for s in sched.segments if s.kind == "music")
    tp = seg.start / FS + spec.rate * np.log(hz / spec.f1) if hz else t_play
    return int(round((clock.offset_s + clock.ratio * tp) * FS))


def worst(rep, ref, lo=100.0, hi=15000.0) -> float:
    sel = (ref.grid >= lo) & (ref.grid <= hi)
    return float(np.nanmax(np.abs((rep.room_db - ref.room_db)[sel])))  # NaN above the swept range


def test_pilot_is_a_quiet_tone_and_the_level_limit_still_holds():
    assert DEFAULT_PILOT_HZ == 12000.0 and MAX_PILOT_DBFS == -30.0
    with pytest.raises(ValueError, match="pilot level"):
        SweepSpec(pilot_hz=12000.0, pilot_dbfs=-29.0)
    with pytest.raises(ValueError, match="negative"):
        SweepSpec(pilot_hz=-1.0)
    SweepSpec(pilot_hz=0.0, pilot_dbfs=0.0)  # no pilot: its level is not looked at
    p = pilot_signal(FS, FS, PILOT)
    assert abs(np.max(np.abs(p)) - 10 ** (-40 / 20)) < 1e-6 and abs(p[0]) < 1e-9 and abs(p[-1]) < 1e-4
    with pytest.raises(ValueError, match="pilot must stay below"):
        pilot_signal(FS, 22050, SweepSpec(pilot_hz=12000.0))
    without, with_pilot = build_sweep_schedule(FS, PLAIN), build_sweep_schedule(FS, PILOT)
    assert len(without.samples) == len(with_pilot.samples)
    # The markers already sit at the limit, so with the pilot on top the sum would pass it. Everything
    # is turned down together by the little that takes (under 1 dB), and the limit holds for the sum.
    cap = 10 ** (MAX_SWEEP_DBFS / 20)
    assert np.max(np.abs(with_pilot.samples)) <= cap * 1.0001
    for spec in (PILOT, SweepSpec(pilot_hz=12000.0)):
        total = build_sweep_schedule(FS, spec).samples
        base = build_sweep_schedule(FS, SweepSpec(level_dbfs=spec.level_dbfs)).samples
        summed = base + pilot_signal(len(base), FS, spec)
        gain = cap / np.max(np.abs(summed))
        assert 0.90 < gain < 1.0 and np.allclose(total, summed * gain, atol=1e-12)
    # A capture saved before the pilot existed describes a sweep without one.
    old = {"f1": 20.0, "f2": 20000.0, "dur": 8.0, "level_dbfs": -20.0, "treble_relief_db": 6.0,
           "relief_from_hz": 1500.0, "relief_to_hz": 3000.0}
    assert SweepSpec(**old).pilot_hz == 0.0


def test_a_tone_shows_every_lost_and_repeated_sample():
    rng = np.random.default_rng(0)
    n = 10 * FS
    t = np.arange(n) / FS
    tone = 1e-3 * np.sin(2 * np.pi * 12000.0 * t * (1 + 40e-6))  # as a recorder running 40 ppm slow hears it
    tone[: FS // 2] = 0.0  # the recording starts before the playback
    rec = tone + rng.normal(0.0, 3e-5, n)
    span = (0.6, 9.9)
    clean = track_pilot(rec, FS, 12000.0, span)
    assert clean.found and clean.steps == [] and clean.unresolved == 0 and clean.snr_db > 25
    assert abs(clean.rate_ppm - (-40.0)) < 0.2 and clean.scatter_us < 1.0
    # Two lost and one repeated.
    cut = np.insert(np.delete(rec, [2 * FS, 5 * FS]), 7 * FS, 0.0)
    got = track_pilot(cut, FS, 12000.0, span)
    assert [s for _, s in got.steps] == [-1, -1, +1] and got.unresolved == 0
    assert np.allclose([ts for ts, _ in got.steps], [2.0, 5.0, 7.0], atol=0.004)
    assert list(got.lost_before([1.0, 3.0, 6.0, 8.0])) == [0.0, 1.0, 2.0, 1.0]
    assert abs(got.rate_ppm - (-40.0)) < 0.2 and got.scatter_us < 1.0  # the rate is the clock's, steps taken out
    # A step inside a stretch where the pilot cannot be seen is still counted, placed at its middle.
    hid = track_pilot(np.delete(rec, 4 * FS), FS, 12000.0, span, hidden=[(3.8, 4.3)])
    assert [s for _, s in hid.steps] == [-1] and hid.in_hidden == [True] and abs(hid.steps[0][0] - 4.05) < 1e-6
    # Two samples at once is half a cycle of this pilot: it cannot say which way, and leaves it alone.
    two = track_pilot(np.delete(rec, [3 * FS, 3 * FS + 1]), FS, 12000.0, span)
    assert two.steps == [] and two.unresolved == 1
    # Two lost a millisecond apart are another matter: the phase is seen to turn through one sample
    # on its way to two, so they are counted as two. (The UMIK-1 did this on its second real sweep,
    # and the pair was first counted as one.) The same for three in a row, 6 ms apart. Closer than
    # a few milliseconds the pilot's band cannot keep three apart; the markers then have to settle it.
    pair = track_pilot(np.delete(rec, [3 * FS, 3 * FS + 60]), FS, 12000.0, span)
    assert [s for _, s in pair.steps] == [-2] and pair.unresolved == 0 and abs(pair.steps[0][0] - 3.0) < 0.004
    assert abs(pair.rate_ppm - (-40.0)) < 0.2 and pair.scatter_us < 1.0 and list(pair.lost_before([4.0])) == [2.0]
    triple = track_pilot(np.delete(rec, [3 * FS, 3 * FS + 300, 3 * FS + 600]), FS, 12000.0, span)
    assert sum(s for _, s in triple.steps) == -3 and triple.unresolved == 0 and triple.steady
    assert abs(triple.rate_ppm - (-40.0)) < 0.2 and triple.scatter_us < 1.0
    # And two 9 ms apart, close enough that their stretches run together.
    near = track_pilot(np.delete(rec, [3 * FS, 3 * FS + 432]), FS, 12000.0, span)
    assert sum(s for _, s in near.steps) == -2 and near.unresolved == 0 and near.steady and near.scatter_us < 1.0
    # Too weak a pilot is not used at all.
    weak = track_pilot(tone * 0.02 + rng.normal(0.0, 3e-5, n), FS, 12000.0, span)
    assert not weak.found and weak.steps == []
    # A microphone that is being moved: the path shortens by 30 cm between 3 s and 8 s, unevenly, as a
    # hand moves. The phase runs through many quarter cycles, which are not lost samples. Nothing is
    # taken from such a pilot, and it says so. (This happened on the second real UMIK-1 sweep.)
    travel = 0.30 / 343.0 * np.clip((t - 3.0) / 5.0, 0.0, 1.0) ** 2 * (1.0 + 0.3 * np.sin(2 * np.pi * 1.7 * t))
    moved = 1e-3 * np.sin(2 * np.pi * 12000.0 * (t * (1 + 40e-6) + travel))
    moved[: FS // 2] = 0.0
    carried = track_pilot(moved + rng.normal(0.0, 3e-5, n), FS, 12000.0, span)
    assert carried.found and not carried.steady and carried.steps == [] and carried.scatter_us > 20.0
    assert list(carried.lost_before([9.0])) == [0.0]
    assert clean.steady and got.steady and hid.steady


def test_sweep_with_a_pilot_finds_and_undoes_lost_samples(tmp_path):
    plain_sched, sched = build_sweep_schedule(FS, PLAIN), build_sweep_schedule(FS, PILOT)
    kw = dict(ppm=-33.0, nonlinearity=0.3, noise_dbfs=-75.0)
    ref = analyze_sweep(plain_sched, PLAIN, simulate_chain(plain_sched.samples, FS, FS, **kw)[0], FS)
    rec, _ = simulate_chain(sched.samples, FS, FS, **kw)

    # Nothing lost: the pilot reports none, and once taken out leaves the measurement as it was.
    clean = analyze_sweep(sched, PILOT, rec, FS)
    s = clean.summary()
    assert clean.timing_text() == ("none", "good") and s["pilot_found"] and s["timing_steps"] == []
    assert worst(clean, ref, 100.0, 20000.0) < 0.05 and abs(s["drift_ppm"] + 33.0) < 0.05
    assert abs(s["pilot_rate_ppm"] + 33.0) < 0.1 and abs(s["pilot_rate_gap_ppm"]) < 0.1 and s["pilot_scatter_us"] < 1.0
    assert ref.summary()["pilot_hz"] == 0.0 and ref.timing_text() == ("not watched (no pilot)", "dim")

    # One lost where the sweep is at 1 kHz and one at 6 kHz, and one repeated at 3 kHz.
    ck = clean.clock
    hurt = np.insert(np.delete(rec, [at(ck, sched, PILOT, 1000.0), at(ck, sched, PILOT, 6000.0)]),
                     at(ck, sched, PILOT, 3000.0), 0.0)
    fixed = analyze_sweep(sched, PILOT, hurt, FS, {"source": "test"})
    steps = fixed.summary()["timing_steps"]
    assert [x["samples"] for x in steps] == [-1, +1, -1] and not any(x["time_uncertain"] for x in steps)
    assert np.allclose([x["sweep_hz"] for x in steps], [1000.0, 3000.0, 6000.0], rtol=0.02)
    text, kind = fixed.timing_text()
    assert kind == "warn" and text.startswith("3 repaired: -1 at 1000 Hz, +1 at 3.0 kHz, -1 at 6.0 kHz")
    assert worst(fixed, ref) < 0.05 and abs(fixed.summary()["drift_ppm"] + 33.0) < 0.05
    c0 = design_correction(ref.f, ref.h_room, BAND, max_boost_db=6.0)
    c1 = design_correction(fixed.f, fixed.h_room, BAND, max_boost_db=6.0)
    assert np.max(np.abs(c1.gain_db - c0.gain_db)) < 0.03
    assert abs(fixed.explained_pct - ref.explained_pct) < 0.2

    # The same damage with no pilot to show it goes into the result.
    blind_rec = simulate_chain(plain_sched.samples, FS, FS, **kw)[0]
    blind = analyze_sweep(plain_sched, PLAIN, np.delete(blind_rec, at(ck, plain_sched, PLAIN, 6000.0)), FS)
    assert worst(blind, ref) > 0.5 and abs(blind.summary()["drift_ppm"] + 33.0) > 1.0

    # Saved and loaded, the capture is repaired the same way: the pilot is part of the sweep's description.
    path = save_sweep_capture(tmp_path, PILOT, FS, hurt, FS, {}, {"source": "test"})
    again = load_sweep_capture(path)
    assert again.spec.pilot_hz == DEFAULT_PILOT_HZ and [x["samples"] for x in again.summary()["timing_steps"]] == [-1, +1, -1]
    json.dumps(again.summary())  # the summary stays plain data


def test_steps_outside_the_sweep_and_steps_of_three_samples():
    sched = build_sweep_schedule(FS, PILOT)
    plain_sched = build_sweep_schedule(FS, PLAIN)
    kw = dict(ppm=60.0, nonlinearity=0.0, noise_dbfs=-75.0)
    ref = analyze_sweep(plain_sched, PLAIN, simulate_chain(plain_sched.samples, FS, FS, **kw)[0], FS)
    rec, _ = simulate_chain(sched.samples, FS, FS, **kw)
    ck = analyze_sweep(sched, PILOT, rec, FS).clock
    # Three lost about 6 s apart, as a UMIK-1 did: between the opening markers, in the sweep, after it.
    three = analyze_sweep(sched, PILOT, np.delete(rec, [at(ck, sched, PILOT, t_play=0.9), at(ck, sched, PILOT, t_play=6.4),
                                                        at(ck, sched, PILOT, t_play=11.3)]), FS)
    steps = three.summary()["timing_steps"]
    assert [x["samples"] for x in steps] == [-1, -1, -1]
    assert steps[0]["sweep_hz"] is None and steps[1]["sweep_hz"] is not None and steps[2]["sweep_hz"] is None
    assert "outside the sweep" in three.timing_text()[0]
    assert worst(three, ref) < 0.05 and abs(three.summary()["drift_ppm"] - 60.0) < 0.05
    # Three lost at once turn a 12 kHz pilot by the same angle as one repeated. The markers settle it:
    # undone as +1 the clock's rate would be 8 ppm off the pilot's own.
    i = at(ck, sched, PILOT, 5000.0)
    burst = analyze_sweep(sched, PILOT, np.delete(rec, [i, i + 1, i + 2]), FS)
    assert [x["samples"] for x in burst.summary()["timing_steps"]] == [-3]
    assert abs(burst.summary()["pilot_rate_gap_ppm"]) < 0.2 and worst(burst, ref) < 0.2
    # A sample lost while the sweep is passing the pilot's frequency: counted, its moment only roughly known.
    hid = analyze_sweep(sched, PILOT, np.delete(rec, at(ck, sched, PILOT, 12000.0)), FS)
    (only,) = hid.summary()["timing_steps"]
    assert only["samples"] == -1 and only["time_uncertain"] and "(about)" in hid.timing_text()[0]
    assert abs(hid.summary()["drift_ppm"] - 60.0) < 0.05 and worst(hid, ref, 100.0, 9000.0) < 0.05


def test_a_sweep_buried_in_noise_is_called_too_quiet_and_a_click_does_not_hide_the_pilot():
    # A sweep that barely clears the room noise: its arrival times are noise, and the fault to name
    # is the level, not lost samples (the first real UMIK-1 sweep was refused for the wrong reason).
    spec = SweepSpec(pilot_hz=DEFAULT_PILOT_HZ)  # -30 dBFS
    sched = build_sweep_schedule(FS, spec)
    rec, _ = simulate_chain(sched.samples, FS, FS, ppm=-37.0, nonlinearity=0.0, noise_dbfs=-38.0)
    with pytest.raises(ValueError, match="too quiet to analyse.*dB over the noise"):
        analyze_sweep(sched, spec, rec, FS)
    # The pilot's strength is judged against the steady noise before playback, not against a click
    # as the stream opens.
    rng = np.random.default_rng(5)
    n = 6 * FS
    t = np.arange(n) / FS
    tone = np.where(t > 0.5, 1e-3 * np.sin(2 * np.pi * 12000.0 * t), 0.0)
    rec = tone + rng.normal(0.0, 3e-5, n)
    quiet = track_pilot(rec, FS, 12000.0, (0.6, 5.9))
    rec[:200] += 0.05 * rng.normal(size=200)  # a click in the first few milliseconds
    clicked = track_pilot(rec, FS, 12000.0, (0.6, 5.9))
    assert quiet.found and clicked.found and abs(clicked.snr_db - quiet.snr_db) < 1.0


def test_lead_in_gets_a_slow_starting_speaker_past_its_start():
    """A Bluetooth speaker plays nothing for the first two seconds of a stream (JBL PartyBox, 2026-12-23)."""
    with pytest.raises(ValueError, match="lead-in"):
        SweepSpec(lead_in_s=0.0)
    assert SweepSpec().lead_in_s == 0.5  # also what a capture saved before the setting existed reads as
    short = SweepSpec(level_dbfs=-20.0, pilot_hz=DEFAULT_PILOT_HZ)
    long = SweepSpec(level_dbfs=-20.0, pilot_hz=DEFAULT_PILOT_HZ, lead_in_s=6.0)
    s_short, s_long = build_sweep_schedule(FS, short), build_sweep_schedule(FS, long)
    assert len(s_long.samples) - len(s_short.samples) == int(5.5 * FS)
    assert s_long.marker_starts()[0] == 6 * FS and s_short.marker_starts()[0] == FS // 2
    # The pilot plays through the lead-in, which is what keeps such a link awake.
    assert np.sqrt(np.mean(s_long.samples[FS : 5 * FS] ** 2)) > 0.5 * 10 ** (-40 / 20) / np.sqrt(2)

    def swallowed(sched):  # the speaker's first two seconds never sound
        played = sched.samples.copy()
        played[: 2 * FS] = 0.0
        return simulate_chain(played, FS, FS, ppm=-140.0, nonlinearity=0.0, noise_dbfs=-75.0)[0]

    with pytest.raises(ValueError, match="markers before or after the sweep were not found"):
        analyze_sweep(s_short, short, swallowed(s_short), FS)
    rec = swallowed(s_long)
    rep = analyze_sweep(s_long, long, rec, FS)
    s = rep.summary()
    assert s["markers_found"] == 6 and abs(s["drift_ppm"] + 140.0) < 0.1
    # The pilot is judged against the room before playback, not against its own lead-in, and from the first marker on.
    assert s["pilot_found"] and s["pilot_steady"] and s["pilot_snr_db"] > 30 and rep.timing_text() == ("none", "good")
    # A sample lost in the lead-in is before the measurement and is nobody's concern; one after it is repaired.
    i_lead, i_sweep = int(3.0 * FS), at(rep.clock, s_long, long, 2000.0)
    fixed = analyze_sweep(s_long, long, np.delete(rec, [i_lead, i_sweep]), FS)
    assert [x["samples"] for x in fixed.summary()["timing_steps"]] == [-1] and worst(fixed, rep) < 0.05


def test_pilot_is_judged_even_when_no_quiet_was_recorded():
    """A Bluetooth link that skips ahead as it wakes leaves nothing recorded before playback seems to begin.
    The pilot then read "inf dB over noise" (2026-12-23); the noise beside it is used instead."""
    rng = np.random.default_rng(2)
    t = np.arange(6 * FS) / FS
    rec = 1e-3 * np.sin(2 * np.pi * 12000.0 * t) * (t > 0.5) + rng.normal(0.0, 3e-5, len(t))
    usual = track_pilot(rec, FS, 12000.0, (0.7, 5.9))
    without = track_pilot(rec, FS, 12000.0, (0.7, 5.9), quiet_until=-0.6)
    assert usual.found and without.found and np.isfinite(without.snr_db) and abs(without.snr_db - usual.snr_db) < 1.5
    # So a pilot lost in the noise is still turned down, which "inf" would have let through.
    weak = track_pilot(rng.normal(0.0, 3e-5, len(t)), FS, 12000.0, (0.7, 5.9), quiet_until=-0.6)
    assert not weak.found


def wandering(rec, wander_s):
    """The recording as a clock that runs late by wander_s(t) would have made it."""
    from speakercal.sync import sinc_interp

    t = np.arange(len(rec)) / FS
    return sinc_interp(rec, (t - wander_s(t)) * FS)


def test_pilot_follows_a_clock_that_wanders():
    """A Bluetooth speaker's clock does not hold one rate: tens of microseconds of wander over seconds (JBL PartyBox)."""
    plain_sched, sched = build_sweep_schedule(FS, PLAIN), build_sweep_schedule(FS, PILOT)
    kw = dict(ppm=-140.0, nonlinearity=0.0, noise_dbfs=-75.0)
    ref = analyze_sweep(plain_sched, PLAIN, simulate_chain(plain_sched.samples, FS, FS, **kw)[0], FS)
    rec, _ = simulate_chain(sched.samples, FS, FS, **kw)

    def arc(t):  # 100 us from end to end of the run and back, with a quicker ripple on it
        return 50e-6 * np.sin(2 * np.pi * t / 22.0) + 8e-6 * np.sin(2 * np.pi * t / 3.1)

    rep = analyze_sweep(sched, PILOT, wandering(rec, arc), FS)
    s = rep.summary()
    assert s["pilot_steady"] and s["pilot_scatter_us"] < 1.0 and 25.0 < s["pilot_wander_span_us"] < 80.0
    text, kind = rep.timing_text()
    assert kind == "good" and text.startswith("none; clock wander of") and text.endswith("us followed")
    # Followed, the markers fit as if the clock were steady, and the measurement is the steady one's.
    assert np.max(np.abs(rep.clock.resid_s)) < 1e-6 and worst(rep, ref) < 0.15 and rep.explained_pct > 99.9
    # The wander read off the pilot is the wander that was put in, give or take a straight line.
    t = rep.pilot.wander_t
    diff = rep.pilot.wander_s - arc(t)
    diff -= np.polyval(np.polyfit(t, diff, 1), t)
    assert np.std(diff) < 1e-6
    # Lost samples are still found on top of it, and still repaired.
    i = at(rep.clock, sched, PILOT, 1500.0)
    both = analyze_sweep(sched, PILOT, np.delete(wandering(rec, arc), [i, i + 4 * FS]), FS)
    assert [x["samples"] for x in both.summary()["timing_steps"]] == [-1, -1] and worst(both, ref) < 0.15
    # Without a pilot the same wander goes unfollowed. The response is hardly hurt, since a slow change of
    # delay becomes a change of phase; this is what following buys in timing, not in level.
    blind = analyze_sweep(plain_sched, PLAIN, wandering(simulate_chain(plain_sched.samples, FS, FS, **kw)[0], arc), FS)
    assert np.max(np.abs(blind.clock.resid_s)) > 2e-6 and worst(blind, ref) < 0.3


def test_explained_does_not_depend_on_where_the_direct_sound_falls():
    """The markers put the direct sound within a sample or two of zero delay, not at it. A model set at
    exactly zero read 94 % for one sample off and 76 % for two, with nothing wrong (found 2026-12-23)."""
    sched = build_sweep_schedule(FS, PLAIN)
    seg = next(s for s in sched.segments if s.kind == "music")
    found = {}
    for shift in (0, -2, 2, 5):  # the sweep played that many samples late against its markers
        played = sched.samples.copy()
        played[seg.start - 10 : seg.start + seg.length + 10] = np.roll(played[seg.start - 10 : seg.start + seg.length + 10], shift)
        rec, _ = simulate_chain(played, FS, FS, ppm=60.0, nonlinearity=0.0, noise_dbfs=-80.0)
        rep = analyze_sweep(sched, PLAIN, rec, FS)
        n = len(rep.ir_full)
        found[shift] = rep.i0 if rep.i0 < n // 2 else rep.i0 - n
        assert rep.explained_pct > 99.9, (shift, rep.explained_pct)
    assert [found[s] - found[0] for s in (-2, 2, 5)] == [-2, 2, 5]  # the direct sound really did move


def test_clock_check_flags_a_single_lost_sample():
    sched = build_sync_schedule(fs=FS)
    rec, _ = simulate_chain(sched.samples, FS, FS, ppm=-33.0, noise_dbfs=-70.0)
    clean = analyze(sched, rec, FS).summary()
    assert clean["discontinuities"] == 0 and clean["discontinuity_samples"] == []
    assert clean["interval_threshold_us"] < 15.0  # 0.6 of a sample at 48 kHz is 12.5 us
    marks = sched.marker_starts() / FS
    cut = [int((0.137 + 0.5 * (marks[k] + marks[k + 1])) * FS) for k in (3, 8)]  # between markers 4-5 and 9-10
    s = analyze(sched, np.delete(rec, cut), FS).summary()
    assert s["discontinuities"] == 2 and np.allclose(s["discontinuity_samples"], [-1.0, -1.0], atol=0.05)
    # With the breaks named, the rate is the clock's own and the residual is small again.
    assert abs(s["drift_ppm"] + 33.0) < 0.3 and s["resid_rms_us"] < 1.0
    doubled = analyze(sched, np.insert(rec, cut[0], rec[cut[0]]), FS).summary()
    assert doubled["discontinuities"] == 1 and abs(doubled["discontinuity_samples"][0] - 1.0) < 0.05
