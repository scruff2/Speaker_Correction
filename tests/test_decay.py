"""Decay times are read back from rooms whose decay is known."""
import numpy as np
import pytest

from speakercal.decay import LEAD_S, analyse_ir, of_sweep
from speakercal.sim import simulate_chain
from speakercal.sweep import SweepSpec, analyze_sweep, build_sweep_schedule

FS = 48000


def room(t60_of, noise_db=-80.0, seed=0, seconds=1.0, direct=1.0):
    """A direct sound and noise that dies away at a rate of its own at each frequency."""
    rng, n = np.random.default_rng(seed), int(seconds * FS)
    t = np.arange(n) / FS
    out = np.zeros(int(LEAD_S * FS) + n)
    F = np.fft.rfftfreq(n, 1 / FS)
    edges = 31.5 * 2.0 ** (np.arange(0, 29) / 3 - 1 / 6)
    for a, b in zip(edges[:-1], edges[1:]):
        x = np.fft.irfft(np.fft.rfft(rng.normal(size=n)) * ((F >= a) & (F < b)), n)
        out[-n:] += x * 10 ** (-3 * t / t60_of(np.sqrt(a * b)))
    out *= 0.05
    out[int(LEAD_S * FS)] += direct
    return out + 10 ** (noise_db / 20) * rng.normal(size=len(out))


def test_known_decay_times_are_found():
    truth = lambda f: 0.7 if f < 200 else 0.45 if f < 2000 else 0.3  # noqa: E731
    got = np.array([analyse_ir(room(truth, seed=s, direct=0.0), int(LEAD_S * FS), FS, 30, 13000).t20 for s in range(4)])
    f = analyse_ir(room(truth, direct=0.0), int(LEAD_S * FS), FS, 30, 13000).f
    mean = np.nanmean(got, axis=0)
    for lo, hi in ((60, 125), (300, 1500), (2600, 10000)):
        sel = (f >= lo) & (f <= hi)
        assert np.all(np.abs(mean[sel] / [truth(v) for v in f[sel]] - 1) < 0.2), (lo, hi, mean[sel])


def test_noise_and_short_decays_give_no_figure():
    loud = analyse_ir(room(lambda f: 0.5, noise_db=-38.0), int(LEAD_S * FS), FS, 30, 13000)
    assert np.all(np.isnan(loud.t20))
    dry = np.zeros(int((LEAD_S + 1.0) * FS))
    dry[int(LEAD_S * FS)] = 1.0
    d = analyse_ir(dry + 1e-6 * np.random.default_rng(1).normal(size=len(dry)), int(LEAD_S * FS), FS, 30, 13000)
    assert np.all(np.isnan(d.t20))  # what is left is the filters' own ringing, and it is not reported


def test_a_ringing_bass_note_stands_out():
    # A room mode at 63 Hz that rings three times as long as the rest.
    ir = room(lambda f: 0.3, seed=2)
    t = np.arange(FS) / FS
    ir[int(LEAD_S * FS) :] += 0.02 * np.sin(2 * np.pi * 63 * t) * 10 ** (-3 * t / 0.95)
    d = analyse_ir(ir, int(LEAD_S * FS), FS, 30, 13000)
    hz, secs = d.longest()
    assert abs(np.log2(hz / 63)) < 0.4 and secs > 0.7 and d.typical() < 0.4
    k = int(np.argmin(np.abs(d.map_t - 0.3)))
    row = lambda f: int(np.argmin(np.abs(d.map_f - f)))  # noqa: E731
    assert d.map_db[row(63), k] > d.map_db[row(1000), k] + 8


def test_from_a_sweep():
    spec = SweepSpec(dur=4.0)
    sched = build_sweep_schedule(FS, spec)
    ir = room(lambda f: 0.4, noise_db=-200, seed=3, direct=4.0)[int(LEAD_S * FS) :]
    x = sched.samples
    n = len(x) + len(ir)
    x = np.fft.irfft(np.fft.rfft(x, n) * np.fft.rfft(ir, n), n)[: len(x)]
    rec, _ = simulate_chain(x, FS, FS, ppm=80.0, channel=False, nonlinearity=0.02, noise_dbfs=-85.0)
    d = of_sweep(analyze_sweep(sched, spec, rec, FS), "x")
    assert d.typical() == pytest.approx(0.4, rel=0.15)
    assert d.map_db.shape == (len(d.map_f), len(d.map_t)) and np.max(d.map_db) == 0
