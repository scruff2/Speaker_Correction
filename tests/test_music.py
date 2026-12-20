"""Music-run analysis against the simulated chain."""
import numpy as np
from scipy.signal import butter, sosfilt

from speakercal.music import analyze_music, build_music_schedule, steady_lag_points
from speakercal.sim import simulate_chain

FS = 48000


def fake_music(seconds=6.0, seed=1):
    """Band-limited noise with a slow level envelope: broadband and non-stationary like music."""
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    x = sosfilt(butter(2, [150.0, 9000.0], btype="bandpass", fs=FS, output="sos"), rng.normal(size=n))
    env = 0.55 + 0.45 * np.sin(2 * np.pi * 0.7 * np.arange(n) / FS)
    x = x * env
    return 0.4 * x / np.max(np.abs(x))


def run(nonlinearity, ppm=40.0, noise_dbfs=-85.0):
    sched = build_music_schedule(fake_music(), FS)
    rec, _ = simulate_chain(sched.samples, FS, FS, ppm=ppm, nonlinearity=nonlinearity, noise_dbfs=noise_dbfs)
    return analyze_music(sched, rec, FS).summary()


def test_linear_chain_is_explained_by_the_linear_model():
    s = run(nonlinearity=0.0)
    assert s["markers_found"] == s["markers_total"] == 6
    assert abs(s["drift_ppm"] - 40.0) < 1.0
    assert s["discontinuities"] == 0
    assert s["linear_power_pct"] > 99.9
    assert s["residual_db"] < -35.0
    assert s["coherence_median_300_6k"] > 0.999
    assert s["song_track_rms_us"] < 1.0


def test_dropped_samples_inside_the_music_are_found_and_corrected():
    sched = build_music_schedule(fake_music(seconds=10.0), FS)
    # Remove 8 samples from the recording about 5 s into the music.
    rec, truth = simulate_chain(sched.samples, FS, FS, ppm=40.0, nonlinearity=0.0, noise_dbfs=-85.0,
                                dropout_at_s=0.137 + 7.4, dropout_samples=8)
    rep = analyze_music(sched, rec, FS)
    s = rep.summary()
    assert s["discontinuities"] == 1
    assert abs(s["step_samples"][0] - (-8.0)) < 0.2
    music_start = next(seg.start for seg in sched.segments if seg.kind == "music") / FS
    zone = rep.steps[0]["zone_s"]
    assert zone[0] < 7.4 - music_start < zone[1]
    assert abs(s["drift_ppm"] - 40.0) < 1.0
    assert s["linear_power_pct"] > 99.5  # still explained once the break is removed
    assert s["song_track_rms_us"] < 2.0


def test_long_marker_run_has_no_false_breaks():
    from speakercal.session import analyze
    from speakercal.signals import build_sync_schedule

    sched = build_sync_schedule(fs=FS, n_markers=40, interval=1.0)
    rec, _ = simulate_chain(sched.samples, FS, FS, ppm=-25.0)
    s = analyze(sched, rec, FS).summary()
    assert s["discontinuities"] == 0
    assert abs(s["drift_ppm"] - (-25.0)) < 0.1
    assert s["resid_rms_us"] < 1.0


def test_distortion_raises_the_residual():
    clean = run(nonlinearity=0.0)
    dirty = run(nonlinearity=0.6)
    assert dirty["residual_db"] > clean["residual_db"] + 10.0
    # Timing is still recovered in the presence of distortion.
    assert abs(dirty["drift_ppm"] - 40.0) < 1.0


def test_plot_scaling_keeps_steps_and_rejects_strays():
    # A drift ramp with a lasting -8 sample step (a real break) and two isolated strays.
    lag = 0.002 * np.arange(400) - 1.3
    lag[250:] -= 8.0
    lag[100] += 19.0
    lag[320] -= 400.0
    steady = steady_lag_points(lag)
    assert not steady[100] and not steady[320]
    assert np.sum(~steady) == 2
    # Both sides of the step count as steady, so the step stays on scale.
    assert steady[245:255].all()
