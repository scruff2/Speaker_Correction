"""Splitting the residual: model-length sweep and repeat passes, against the simulated chain."""
import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

from speakercal.music import analyze_music, analyze_passes, build_music_schedule, load_music_capture, save_music_capture
from speakercal.separate import inband_power, model_lengths
from speakercal.sim import simulate_chain

FS = 48000
BAND = (200.0, 8000.0)


def fake_music(seconds, seed=1):
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    x = sosfilt(butter(2, [150.0, 9000.0], btype="bandpass", fs=FS, output="sos"), rng.normal(size=n))
    x = x * (0.55 + 0.45 * np.sin(2 * np.pi * 0.7 * np.arange(n) / FS))
    return 0.4 * x / np.max(np.abs(x))


def reverb(sig, rt60=0.3, level_db=-8.0):
    """A room: the direct sound plus a decaying noise tail holding level_db of its energy."""
    n = int(1.5 * rt60 * FS)
    tail = np.random.default_rng(5).normal(size=n) * 10.0 ** (-3.0 * np.arange(n) / (rt60 * FS))
    tail *= 10.0 ** (level_db / 20.0) / np.sqrt(np.sum(tail**2))
    return fftconvolve(sig, np.concatenate([[1.0], tail]))[: len(sig)]


def record(sched, room=True, **kw):
    rec, _ = simulate_chain(sched.samples, FS, FS, ppm=40.0, **kw)
    return reverb(rec) if room else rec


def test_model_lengths_respect_the_excerpt_length():
    assert model_lengths(5 * FS, 8192)[-1] == 8192  # too short for anything longer
    assert model_lengths(30 * FS, 8192)[-1] == 65536
    assert model_lengths(3600 * FS, 8192)[-1] == 2**18
    assert 8192 in model_lengths(30 * FS, 8192)


def test_sweep_is_flat_when_the_residual_is_noise():
    # A short linear channel and plenty of noise: a longer model has nothing more to explain,
    # and must not explain the noise away either.
    sched = build_music_schedule(fake_music(12.0), FS)
    s = analyze_music(sched, record(sched, room=False, nonlinearity=0.0, noise_dbfs=-50.0), FS).summary()
    assert s["long_model_s"] > 0.6
    assert abs(s["residual_long_db"] - s["residual_db"]) < 0.5


def test_long_model_absorbs_reverberation():
    sched = build_music_schedule(fake_music(12.0), FS)
    s = analyze_music(sched, record(sched, nonlinearity=0.0, noise_dbfs=-85.0), FS).summary()
    assert s["residual_db"] > -22.0  # the standard model cannot reach the tail
    assert s["residual_long_db"] < s["residual_db"] - 10.0
    # The residual falls steadily as the model gets longer.
    assert np.all(np.diff(s["sweep_residual_db"]) < 0)


def test_repeat_passes_separate_noise_from_distortion():
    sched = build_music_schedule(fake_music(12.0), FS)
    recs = [record(sched, nonlinearity=0.3, noise_dbfs=-50.0, seed=seed, offset_s=off)
            for seed, off in ((0, 0.137), (1, 0.151))]
    rep = analyze_passes(sched, recs, FS)
    sp = rep.split
    assert sp.passes == 2
    assert abs(sp.pass_delay_us[0]) < 0.2

    # The noise that was added, as it reaches the recording (the room acts on it too).
    noise = reverb(np.random.default_rng(0).normal(0.0, 10.0 ** (-50.0 / 20.0), size=len(sched.samples)))
    expected_noise_db = 10 * np.log10(inband_power(noise, FS, BAND, 8192) / rep.inband_rec_power)
    assert abs(sp.nonrep_db - expected_noise_db) < 1.0

    # The same chain without noise shows what is left once the room is modelled: the distortion.
    clean = analyze_music(sched, record(sched, nonlinearity=0.3, noise_dbfs=-140.0), FS).summary()
    assert sp.remainder_resolved
    assert abs(sp.remainder_db - clean["residual_long_db"]) < 1.5

    shares = sp.shares_pct()
    assert abs(sum(shares.values()) - 100.0) < 1.0
    assert shares["late"] > 60.0  # this simulated room dominates the standard residual


def test_remainder_is_an_upper_limit_when_there_is_no_distortion(tmp_path):
    sched = build_music_schedule(fake_music(6.0), FS)
    recs = [record(sched, room=False, nonlinearity=0.0, noise_dbfs=-50.0, seed=seed) for seed in (0, 1)]
    sp = analyze_passes(sched, recs, FS).split
    assert not sp.remainder_resolved
    assert sp.remainder_db < sp.nonrep_db - 9.0

    # Both passes survive a save and a load.
    music = next(sched.samples[s.start : s.start + s.length] for s in sched.segments if s.kind == "music")
    path = save_music_capture(tmp_path, music, FS, recs, FS, {}, {"source": "test"})
    again = load_music_capture(path).split
    assert again.passes == 2
    assert abs(again.nonrep_db - sp.nonrep_db) < 0.3
