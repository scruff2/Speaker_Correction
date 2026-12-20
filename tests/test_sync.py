"""Synchronization tests against the simulated chain, where the truth is known."""
import numpy as np
import pytest

from speakercal.session import analyze
from speakercal.signals import build_sync_schedule
from speakercal.sim import simulate_chain
from speakercal.sync import sinc_interp


def run(fs_play=48000, fs_rec=48000, **sim_kw):
    sched = build_sync_schedule(fs=fs_play, n_markers=12, interval=1.0)
    rec, truth = simulate_chain(sched.samples, fs_play, fs_rec, **sim_kw)
    return analyze(sched, rec, fs_rec), truth


def test_sinc_interp_fractional_delay():
    fs = 48000
    n = np.arange(4000)
    f = 5000.0
    x = np.sin(2 * np.pi * f * n / fs)
    pos = np.arange(100, 3900) + 0.37
    y = sinc_interp(x, pos)
    want = np.sin(2 * np.pi * f * pos / fs)
    assert np.max(np.abs(y - want)) < 2e-4


@pytest.mark.parametrize("ppm", [35.0, -120.0, 0.0])
def test_recovers_drift_and_offset_same_rate(ppm):
    rep, truth = run(ppm=ppm, offset_s=0.137)
    s = rep.summary()
    assert s["markers_found"] == s["markers_total"]
    assert abs(s["drift_ppm"] - ppm) < 0.3
    # Offset includes the simulated channel's group delay, so allow 0.2 ms.
    assert abs(rep.clock.offset_s - truth.offset_s * truth.ratio) < 2e-4
    assert s["resid_rms_us"] < 3.0
    assert s["discontinuities"] == 0


def test_recovers_drift_with_different_nominal_rates():
    rep, truth = run(fs_play=48000, fs_rec=44100, ppm=-80.0, offset_s=0.21)
    s = rep.summary()
    assert abs(s["drift_ppm"] - (-80.0)) < 0.3
    assert s["resid_rms_us"] < 3.0
    assert s["discontinuities"] == 0


def test_retiming_flattens_tone_phase():
    rep, _ = run(ppm=60.0)
    s = rep.summary()
    # 60 ppm at 1 kHz is 21.6 degrees per second before correction.
    assert s["phase_span_before_deg"] > 150.0
    assert s["phase_span_after_deg"] < 1.0


def test_dropout_is_located_and_runs_are_split():
    rep, _ = run(ppm=35.0, dropout_at_s=6.37, dropout_samples=480)
    c = rep.clock
    assert len(c.bad_intervals) == 1
    k = int(c.bad_intervals[0])
    t_drop_play = 6.37 - 0.137  # recording time minus the start offset
    assert rep.hits.t_play[k] < t_drop_play < rep.hits.t_play[k + 1]
    # 480 samples at 48 kHz dropped: later markers arrive 10 ms early.
    assert abs((c.run_offsets[1] - c.run_offsets[0]) - (-0.010)) < 20e-6
    assert abs(c.drift_ppm - 35.0) < 0.5
    assert c.resid_rms_s * 1e6 < 3.0


def test_noisy_recording_still_locks():
    rep, _ = run(ppm=20.0, noise_dbfs=-35.0)
    s = rep.summary()
    assert s["markers_found"] == s["markers_total"]
    assert abs(s["drift_ppm"] - 20.0) < 1.0
