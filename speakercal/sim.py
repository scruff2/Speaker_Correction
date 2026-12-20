"""Simulated playback-to-microphone chain with an independent recording clock.

Used to develop and test the synchronization code against a known answer.
The resampling here deliberately uses a different method (oversampling plus a
cubic spline) from the windowed-sinc interpolator in sync.py, so the two do
not share a bug.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, resample_poly, sosfilt


@dataclass
class SimTruth:
    offset_s: float  # true time between record start and playback start
    ratio: float  # recording clock rate / nominal rate
    ppm: float
    dropout_at_s: float | None
    dropout_samples: int


def timing_wander(t_s: np.ndarray, peak_us: float, period_s: float = 8.0) -> np.ndarray:
    """Extra delay of the recording, in seconds, at recording times t_s: a triangle wave of +-peak_us."""
    phase = (np.asarray(t_s, dtype=np.float64) / period_s) % 1.0
    return peak_us * 1e-6 * (4.0 * np.abs(phase - 0.5) - 1.0)


def block_fault(play: np.ndarray, period: int = 1920, good: int = 960, mode: str = "stale") -> np.ndarray:
    """What a faulty playback stream makes of a signal: part of every buffer cycle is not the audio that was sent.

    In each `period` samples the first `good` are played correctly. The rest
    is replaced: "stale" repeats the start of the same cycle (an old buffer
    played again), "silence" plays nothing. The defaults reproduce the fault
    seen on a USB receiver: 20 ms right, 20 ms wrong, at 48 kHz.
    """
    out = np.array(play, dtype=np.float64, copy=True)
    for c in range(0, len(out), period):
        a, b = c + good, min(c + period, len(out))
        if a >= b:
            continue
        if mode == "stale":
            out[a:b] = out[c : c + (b - a)]
        elif mode == "silence":
            out[a:b] = 0.0
        else:
            raise ValueError("mode must be 'stale' or 'silence'")
    return out


def simulate_chain(
    play: np.ndarray,
    fs_play: int,
    fs_rec: int,
    offset_s: float = 0.137,
    ppm: float = 35.0,
    noise_dbfs: float = -60.0,
    channel: bool = True,
    nonlinearity: float = 0.02,
    dropout_at_s: float | None = None,
    dropout_samples: int = 480,
    tail_s: float = 0.4,
    seed: int = 0,
    wander_us: float = 0.0,
    wander_period_s: float = 8.0,
) -> tuple[np.ndarray, SimTruth]:
    """Return the simulated recording and the ground truth.

    The playback clock is the time reference. The recorder runs at
    fs_rec * (1 + ppm * 1e-6) true samples per second and starts `offset_s`
    before playback does.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(play, dtype=np.float64)

    if channel:
        # Band-limited "speaker", one early reflection and one later one.
        sos = butter(2, [80.0, 16000.0], btype="bandpass", fs=fs_play, output="sos")
        x = sosfilt(sos, x)
        h = np.zeros(int(0.006 * fs_play))
        h[0] = 1.0
        h[int(0.0013 * fs_play)] = 0.30
        h[int(0.0041 * fs_play)] = -0.15
        x = np.convolve(x, h)[: len(play)]
    if nonlinearity:
        x = x + nonlinearity * x * x - 0.5 * nonlinearity * x**3

    over = 4
    xo = resample_poly(x, over, 1)
    fs_o = fs_play * over
    spline = CubicSpline(np.arange(len(xo)) / fs_o, xo, extrapolate=False)

    ratio = 1.0 + ppm * 1e-6
    fs_true = fs_rec * ratio
    n_rec = int(np.ceil((offset_s + len(play) / fs_play + tail_s) * fs_true))
    t_play = np.arange(n_rec) / fs_true - offset_s
    if wander_us:
        # A rate-control loop hunting about the true rate: the delay traces a
        # triangle wave (see timing_wander).
        t_play = t_play - timing_wander(np.arange(n_rec) / fs_true, wander_us, wander_period_s)
    rec = np.nan_to_num(spline(t_play), nan=0.0)

    rec = rec + rng.normal(0.0, 10.0 ** (noise_dbfs / 20.0), size=n_rec)

    if dropout_at_s is not None:
        i = int(dropout_at_s * fs_rec)
        rec = np.concatenate([rec[:i], rec[i + dropout_samples :]])

    truth = SimTruth(offset_s, ratio, ppm, dropout_at_s, dropout_samples if dropout_at_s is not None else 0)
    return rec, truth
