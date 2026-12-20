"""The clock check must fail a stream that loses audio, even when its timing looks perfect."""
import json

import numpy as np
import pytest

from speakercal.session import analyze, load_capture, save_capture, schedule_params
from speakercal.signals import MarkerSpec, build_sync_schedule, marker_stagger
from speakercal.sim import block_fault, simulate_chain

FS = 48000


def run(sched, fault=None, **kw):
    play = sched.samples if fault is None else block_fault(sched.samples, mode=fault)
    rec, _ = simulate_chain(play, FS, FS, ppm=35.0, **kw)
    return analyze(sched, rec, FS)


def test_markers_fall_at_different_points_of_every_buffer_rhythm():
    sched = build_sync_schedule()
    starts = sched.marker_starts()
    for period in (480, 960, 1920):  # 10, 20 and 40 ms at 48 kHz
        assert len(set(int(s) % period for s in starts)) >= 10
    # The stagger never reaches the tone: every tone segment still fits between its markers.
    assert all(seg.length > 0.4 * FS for seg in sched.tone_segments())
    assert sched.tone_segments()[0].freq == 997.0
    assert marker_stagger(5, FS, stagger=False) == [0, 0, 0, 0, 0]


def test_block_fault_replaces_half_of_every_cycle():
    x = np.arange(1, 3841, dtype=float)
    stale = block_fault(x)
    assert np.array_equal(stale[:960], x[:960]) and np.array_equal(stale[960:1920], x[:960])
    silent = block_fault(x, mode="silence")
    assert np.array_equal(silent[1920:2880], x[1920:2880]) and not np.any(silent[2880:3840])


def test_intact_stream_passes():
    integ = run(build_sync_schedule()).integrity
    assert integ.ok is True and integ.staggered
    assert integ.match_min > 0.99
    assert integ.jump_median < 1.0 and integ.wobble_max < 1.0


def test_noise_does_not_fail_an_intact_stream():
    integ = run(build_sync_schedule(), noise_dbfs=-40.0).integrity
    assert integ.ok is True
    assert integ.jump_median < 5.0


@pytest.mark.parametrize("fault", ["stale", "silence"])
def test_stream_that_loses_audio_fails(fault):
    rep = run(build_sync_schedule(), fault)
    integ = rep.integrity
    assert integ.ok is False
    assert integ.match_median < 0.7  # each marker was damaged differently
    assert integ.jump_median > 20.0  # and the tone jumps at the buffer edges
    assert rep.summary()["integrity_ok"] is False


def test_old_schedule_could_not_see_lost_audio_in_its_timing_or_markers():
    # Regular markers and a 1 kHz tone, with every second 20 ms missing: the kind of fault that
    # passed the old check on 2026-12-19.
    old = build_sync_schedule(tone_hz=1000.0, stagger=False)
    rep = run(old, "silence")
    s = rep.summary()
    assert s["resid_rms_us"] < 1.0 and s["discontinuities"] == 0  # timing looks perfect
    assert rep.integrity.match_min > 0.99  # every marker damaged identically
    assert not rep.integrity.staggered
    assert rep.integrity.ok is False  # only the tone gives it away


def test_slow_wobble_is_reported_but_is_not_a_stream_fault():
    # A room that changes slowly (someone moving): the level of everything drifts by +-25 % at 3 Hz.
    sched = build_sync_schedule()
    rec, _ = simulate_chain(sched.samples, FS, FS, ppm=35.0)
    t = np.arange(len(rec)) / FS
    rep = analyze(sched, rec * (1.0 + 0.25 * np.sin(2 * np.pi * 3.0 * t)), FS)
    integ = rep.integrity
    assert integ.wobble_max > 10.0 and integ.room_still is False
    assert integ.jump_median < 10.0 and integ.ok is True


def test_tone_segments_too_short_to_measure_leave_only_the_marker_test():
    sched = build_sync_schedule(interval=0.75)
    integ = run(sched).integrity
    assert np.all(np.isnan(integ.tone_jump_pct))
    assert integ.jump_ok is None and integ.ok is True  # decided by the markers alone
    assert run(sched, "stale").integrity.ok is False


def test_captures_made_before_the_redesign_load_as_they_were_played(tmp_path):
    old = build_sync_schedule(tone_hz=1000.0, stagger=False)
    rec, _ = simulate_chain(old.samples, FS, FS, ppm=35.0)
    params = schedule_params(FS, 12, 1.0, 1000.0, -20.0, MarkerSpec())
    del params["stagger"]  # as saved by the earlier version
    path = save_capture(tmp_path, params, rec, FS, {}, {})
    rep = load_capture(path)
    assert not rep.integrity.staggered
    assert rep.summary()["resid_rms_us"] < 1.0
    # A new capture records that its markers were staggered.
    new = build_sync_schedule()
    rec, _ = simulate_chain(new.samples, FS, FS, ppm=35.0)
    path = save_capture(tmp_path / "new", schedule_params(FS, 12, 1.0, 997.0, -20.0, MarkerSpec()), rec, FS, {}, {})
    with np.load(path, allow_pickle=False) as d:
        assert json.loads(str(d["schedule_params"]))["stagger"] is True
    assert load_capture(path).integrity.staggered
