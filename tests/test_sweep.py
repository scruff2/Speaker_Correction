"""Sweep measurement against the simulated chain, whose response and distortion are known exactly."""
import numpy as np
import pytest
from scipy.signal import butter, sosfilt, sosfreqz

from speakercal.correct import design_correction, smooth_fractional_octave
from speakercal.music import analyze_music, build_music_schedule
from speakercal.sim import simulate_chain
from speakercal.sweep import (
    DEFAULT_SWEEP_DBFS, MAX_SWEEP_DBFS, SweepSpec, analyze_sweep, build_sweep_schedule, load_sweep_capture, regate,
    save_sweep_capture, sweep_signal,
)

FS = 48000
BAND = (200.0, 8000.0)


def chain(f, comb=True):
    """Response of the simulated speaker: a band-pass, and (with comb) its two reflections."""
    _, h = sosfreqz(butter(2, [80.0, 16000.0], btype="bandpass", fs=FS, output="sos"), worN=f, fs=FS)
    if comb:
        h = h * (1 + 0.30 * np.exp(-2j * np.pi * f * round(0.0013 * FS) / FS)
                 - 0.15 * np.exp(-2j * np.pi * f * round(0.0041 * FS) / FS))
    return h


def smoothed_truth_db(grid, comb=True):
    f = np.linspace(1.0, FS / 2, 32768)
    return 10 * np.log10(smooth_fractional_octave(f, np.abs(chain(f, comb)) ** 2, grid, 12))


def measure(spec=SweepSpec(), gate_ms=1.0, **kw):
    sched = build_sweep_schedule(FS, spec)
    rec, _ = simulate_chain(sched.samples, FS, FS, noise_dbfs=-70.0, **{"ppm": 100.0, "nonlinearity": 0.0, **kw})
    return analyze_sweep(sched, spec, rec, FS, gate_ms=gate_ms), sched, rec


def test_level_limits_are_enforced_in_the_signal_itself():
    assert DEFAULT_SWEEP_DBFS == -30.0 and MAX_SWEEP_DBFS == -20.0
    with pytest.raises(ValueError, match="above the limit"):
        SweepSpec(level_dbfs=-19.0)
    with pytest.raises(ValueError, match="only ever lowers"):
        SweepSpec(treble_relief_db=-3.0)
    spec = SweepSpec()
    x = sweep_signal(FS, spec)
    assert np.max(np.abs(x)) <= 10 ** (-30 / 20) * 1.0001  # never above the set level
    assert abs(x[0]) < 1e-9 and abs(x[-1]) < 1e-4  # fades at both ends
    # Treble relief: 6 dB quieter above 3 kHz, untouched below 1.5 kHz.
    assert np.isclose(20 * np.log10(spec.amplitude(1000.0) / spec.amplitude(5000.0)), 6.0)
    assert np.isclose(20 * np.log10(spec.amplitude(1000.0)), -30.0)
    # In the last second of the sweep (above 8 kHz) the level really is 6 dB down.
    assert np.max(np.abs(x[-FS:])) <= 10 ** (-36 / 20) * 1.01
    # The whole schedule, markers included, stays at or below -20 dBFS.
    assert np.max(np.abs(build_sweep_schedule(FS, spec).samples)) <= 10 ** (-20 / 20) * 1.0001


def test_response_is_recovered_across_two_clocks():
    rep, _, _ = measure()
    s = rep.summary()
    assert s["markers_found"] == 6 and abs(s["drift_ppm"] - 100.0) < 1.0
    assert s["explained_pct"] > 99.5 and s["snr_db"] > 40.0
    sel = (rep.grid >= 100.0) & (rep.grid <= 10000.0)
    diff = rep.room_db[sel] - smoothed_truth_db(rep.grid[sel])
    diff -= np.median(diff)  # the overall level is arbitrary
    assert np.max(np.abs(diff)) < 0.5


def test_gate_shows_the_speaker_without_its_reflections():
    rep, _, _ = measure(gate_ms=1.0)  # the reflections arrive after 1.3 ms and 4.1 ms
    assert rep.valid_from_hz == 1500.0
    assert np.all(np.isnan(rep.gated_db[rep.grid < 1500.0]))
    sel = (rep.grid >= 1500.0) & (rep.grid <= 10000.0)
    diff = rep.gated_db[sel] - smoothed_truth_db(rep.grid[sel], comb=False)
    diff -= np.median(diff)
    assert np.max(np.abs(diff)) < 0.5
    # With the room in, the same range shows the comb the reflections make.
    with_room = rep.room_db[sel] - smoothed_truth_db(rep.grid[sel], comb=False)
    assert np.ptp(with_room) > 3.0
    # A longer gate lets the first reflection in, and resolves lower frequencies.
    regate(rep, 3.0)
    assert rep.gate_ms == 3.0 and rep.valid_from_hz == 500.0
    assert np.isfinite(rep.gated_db[np.argmin(np.abs(rep.grid - 800.0))])


def test_harmonic_distortion_matches_the_known_nonlinearity():
    # The simulated speaker adds n*x^2 - 0.5*n*x^3. For a sine of amplitude A that is a second
    # harmonic of n*A/2 relative to the fundamental.
    n = 0.5
    spec = SweepSpec(level_dbfs=-20.0)
    rep, _, _ = measure(spec, nonlinearity=n)
    for f0 in (200.0, 500.0, 1000.0, 2000.0):
        a = spec.amplitude(f0) * abs(chain(np.array([f0]))[0])
        assert abs(rep.hd_at(2, f0) - 20 * np.log10(n * a / 2)) < 1.5
    assert -40.0 < rep.summary()["thd_1k_db"] < -30.0
    # A linear chain shows nothing above what the noise alone would read.
    clean, _, _ = measure(spec, nonlinearity=0.0)
    j = int(np.argmin(np.abs(clean.hd_f - 1000.0)))
    assert clean.hd_db[2][j] < rep.hd_db[2][j] - 15.0
    assert abs(clean.hd_db[2][j] - clean.hd_noise_db[j]) < 4.0


def test_correction_from_a_sweep_agrees_with_one_from_music():
    def coloured(rec):  # a 12 dB hump around 1 kHz and a falling treble
        hump = sosfilt(butter(2, [700.0, 1400.0], btype="bandpass", fs=FS, output="sos"), rec)
        return sosfilt(butter(1, 3000.0, btype="lowpass", fs=FS, output="sos"), rec + 3.0 * hump)

    spec = SweepSpec()
    sched = build_sweep_schedule(FS, spec)
    rec, _ = simulate_chain(sched.samples, FS, FS, ppm=100.0, nonlinearity=0.0, noise_dbfs=-80.0)
    sweep_rep = analyze_sweep(sched, spec, coloured(rec), FS)
    from_sweep = design_correction(sweep_rep.f, sweep_rep.h_room, BAND)

    rng = np.random.default_rng(1)
    music = sosfilt(butter(2, [150.0, 9000.0], btype="bandpass", fs=FS, output="sos"), rng.normal(size=8 * FS))
    music = 0.4 * music / np.max(np.abs(music))
    msched = build_music_schedule(music, FS)
    mrec, _ = simulate_chain(msched.samples, FS, FS, ppm=100.0, nonlinearity=0.0, noise_dbfs=-80.0)
    music_rep = analyze_music(msched, coloured(mrec), FS)
    from_music = design_correction(music_rep.f, music_rep.h, BAND)

    inb = (from_sweep.f >= BAND[0]) & (from_sweep.f <= BAND[1])
    diff = (from_sweep.gain_db - from_music.gain_db)[inb]
    assert np.sqrt(np.mean(diff**2)) < 0.5 and np.max(np.abs(diff)) < 1.5
    assert abs(sweep_rep.flatness() - music_rep.flatness()) < 0.5


def test_dropped_samples_during_the_sweep_stop_the_analysis():
    spec = SweepSpec()
    sched = build_sweep_schedule(FS, spec)
    # 2 ms lost while the sweep is passing through the midrange: the bands played after the break
    # arrive 2 ms early compared with those before it.
    rec, _ = simulate_chain(sched.samples, FS, FS, ppm=100.0, nonlinearity=0.0, dropout_at_s=8.0, dropout_samples=96)
    with pytest.raises(ValueError, match="repeat the run"):
        analyze_sweep(sched, spec, rec, FS)
    # The same loss early in the sweep, below the bands that are compared, shows as a tilt instead:
    # the markers either side now imply a clock rate that the sweep contradicts.
    rec, _ = simulate_chain(sched.samples, FS, FS, ppm=100.0, nonlinearity=0.0, dropout_at_s=4.0, dropout_samples=96)
    with pytest.raises(ValueError, match="repeat the run"):
        analyze_sweep(sched, spec, rec, FS)


def test_jittery_markers_do_not_stop_a_good_sweep():
    # Markers that land tens of microseconds early or late make the clock rate seen inside each
    # group of three useless as a yardstick. Two good sweeps were refused for this on 2026-12-20.
    spec = SweepSpec()
    sched = build_sweep_schedule(FS, spec)
    rec, _ = simulate_chain(sched.samples, FS, FS, ppm=60.0, nonlinearity=0.0, noise_dbfs=-70.0)
    import speakercal.sweep as sweep_module
    real_find = sweep_module.find_markers

    def jittery(*args, **kw):
        hits = real_find(*args, **kw)
        hits.t_rec = hits.t_rec + np.array([0.0, 30.0, -25.0, 20.0, -30.0, 25.0]) * 1e-6
        return hits

    sweep_module.find_markers = jittery
    try:
        rep = analyze_sweep(sched, spec, rec, FS)
    finally:
        sweep_module.find_markers = real_find
    s = rep.summary()
    assert abs(s["drift_ppm"] - 60.0) < 6.0
    assert abs(s["arrival_tilt_us_per_s"]) < 10.0 and s["arrival_step_us"] < 100.0
    sel = (rep.grid >= 100.0) & (rep.grid <= 10000.0)
    diff = rep.room_db[sel] - smoothed_truth_db(rep.grid[sel])
    assert np.max(np.abs(diff - np.median(diff))) < 0.7


def test_slow_timing_wander_is_not_mistaken_for_dropped_samples():
    # A wander of +-10 us with a 5 s period makes the rate inside each marker group differ from
    # the rate across the sweep by enough to trip the usual 30 us test. No samples were dropped.
    spec = SweepSpec()
    sched = build_sweep_schedule(FS, spec)
    rec, _ = simulate_chain(sched.samples, FS, FS, ppm=100.0, nonlinearity=0.0, noise_dbfs=-70.0,
                            wander_us=10.0, wander_period_s=5.0)
    rep = analyze_sweep(sched, spec, rec, FS)
    assert rep.summary()["discontinuities"] == 0
    assert abs(rep.summary()["drift_ppm"] - 100.0) < 5.0
    sel = (rep.grid >= 100.0) & (rep.grid <= 10000.0)
    diff = rep.room_db[sel] - smoothed_truth_db(rep.grid[sel])
    assert np.max(np.abs(diff - np.median(diff))) < 0.7  # the response is still right


def test_capture_round_trip(tmp_path):
    spec = SweepSpec(dur=4.0, level_dbfs=-36.0, treble_relief_db=3.0)
    rep, _, rec = measure(spec)
    path = save_sweep_capture(tmp_path, spec, FS, rec, FS, rep.summary(), {"source": "test"})
    again = load_sweep_capture(path, gate_ms=1.0)
    assert again.spec == spec
    assert abs(again.summary()["flatness_db"] - rep.summary()["flatness_db"]) < 0.01
    assert again.info["source"] == "test"
