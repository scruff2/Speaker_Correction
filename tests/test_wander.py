"""Slow timing wander: a known triangle-wave delay is put into the simulated chain and must be followed."""
import numpy as np
from scipy.signal import butter, sosfilt

from speakercal.music import analyze_music, build_music_schedule, smooth_track
from speakercal.sim import simulate_chain, timing_wander

FS = 48000
OFFSET = 0.137


def fake_music(seconds, seed=1):
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    x = sosfilt(butter(2, [150.0, 9000.0], btype="bandpass", fs=FS, output="sos"), rng.normal(size=n))
    x = x * (0.55 + 0.45 * np.sin(2 * np.pi * 0.7 * np.arange(n) / FS))
    return 0.4 * x / np.max(np.abs(x))


def detrend(t, v):
    return v - np.polyval(np.polyfit(t, v, 1), t)


def truth_at(rep, sched, peak_us, period_s):
    """The wander that was put in, at the times of the report's fine delay track, in microseconds."""
    seg = next(s for s in sched.segments if s.kind == "music")
    return timing_wander(OFFSET + seg.start / FS + rep.fine_t, peak_us, period_s) * 1e6


def test_smooth_track_follows_a_curve_and_ignores_a_stray_point():
    t = np.arange(0.25, 20.0, 0.25)
    true = 8.0 * np.sin(2 * np.pi * t / 8.0)
    r = true + np.random.default_rng(0).normal(0.0, 0.3, len(t))
    r[30] += 60.0
    curve, scatter = smooth_track(t, r, np.ones(len(t)))
    assert np.max(np.abs(curve - true)) < 1.5
    assert 0.1 < scatter < 0.6


def test_known_wander_is_recovered_and_removed():
    sched = build_music_schedule(fake_music(16.0), FS)
    rec, _ = simulate_chain(sched.samples, FS, FS, ppm=40.0, nonlinearity=0.0, noise_dbfs=-70.0,
                            wander_us=10.0, wander_period_s=8.0)
    on = analyze_music(sched, rec, FS)
    off = analyze_music(sched, rec, FS, track_wander=False)
    s = on.summary()
    assert s["wander_tracked"]
    assert abs(s["wander_peak_us"] - 10.0) < 2.5
    ok = on.fine_ok
    err = detrend(on.fine_t[ok], on.wander_us[ok]) - detrend(on.fine_t[ok], truth_at(on, sched, 10.0, 8.0)[ok])
    assert np.sqrt(np.mean(err**2)) < 1.5  # microseconds
    assert abs(s["drift_ppm"] - 40.0) < 1.5
    assert s["discontinuities"] == 0
    # Removing it lowers the residual: +-10 us is a large phase error at a few kilohertz.
    assert s["residual_db"] < off.summary()["residual_db"] - 6.0
    assert not off.summary()["wander_tracked"]


def test_nothing_is_invented_when_the_clocks_are_steady():
    sched = build_music_schedule(fake_music(10.0), FS)
    rec, _ = simulate_chain(sched.samples, FS, FS, ppm=40.0, nonlinearity=0.0, noise_dbfs=-70.0)
    on = analyze_music(sched, rec, FS).summary()
    off = analyze_music(sched, rec, FS, track_wander=False).summary()
    assert on["wander_rms_us"] < 0.5
    assert abs(on["residual_db"] - off["residual_db"]) < 0.3


def test_a_noisy_recording_is_not_made_worse():
    sched = build_music_schedule(fake_music(10.0), FS)
    rec, _ = simulate_chain(sched.samples, FS, FS, ppm=40.0, nonlinearity=0.0, noise_dbfs=-22.0)
    on = analyze_music(sched, rec, FS).summary()
    off = analyze_music(sched, rec, FS, track_wander=False).summary()
    assert on["residual_db"] <= off["residual_db"] + 0.3


def test_wander_and_dropped_samples_are_told_apart():
    sched = build_music_schedule(fake_music(16.0), FS)
    rec, _ = simulate_chain(sched.samples, FS, FS, ppm=40.0, nonlinearity=0.0, noise_dbfs=-70.0,
                            wander_us=10.0, wander_period_s=8.0, dropout_at_s=OFFSET + 9.4, dropout_samples=8)
    rep = analyze_music(sched, rec, FS)
    s = rep.summary()
    assert s["discontinuities"] == 1
    assert abs(s["step_samples"][0] - (-8.0)) < 0.5
    assert s["wander_tracked"] and abs(s["wander_peak_us"] - 10.0) < 3.5
    # The removed model holds both: a step of 8 samples (167 us) and the wander on top of it.
    assert np.ptp(rep.fine_model_us) > 150.0
