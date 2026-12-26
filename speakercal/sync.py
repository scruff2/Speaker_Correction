"""Clock synchronization between a playback device and a recording device.

Playback and recording run on separate clocks, so a recording has an unknown
start offset and a slightly different sample rate. This module finds the
marker chirps in the recording, fits the mapping

    t_rec = a + b * t_play        (b - 1 is the clock drift)

and resamples the recording onto the playback timebase.

Stages
------
1. Matched filter against the ideal chirp, envelope peak: coarse position of
   every marker (robust to the phase response of speaker and room).
2. Cross-spectrum phase slope between each received marker and one received
   reference marker: fine relative timing. The channel is the same for every
   marker, so it cancels and only the timing difference is left.
3. Interval check and least-squares clock fit. An interval whose length is
   off by more than the threshold marks a discontinuity (dropped or inserted
   samples); each continuous run gets its own offset, with one shared rate.
4. Windowed-sinc resampling of the recording onto the playback sample grid.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
from scipy.fft import next_fast_len, rfft, rfftfreq
from scipy.ndimage import maximum_filter1d
from scipy.signal import fftconvolve, hilbert, resample_poly
from scipy.signal.windows import tukey

from .signals import MarkerSpec


@dataclass
class MarkerHits:
    t_play: np.ndarray  # marker start, seconds on the playback timebase
    t_rec: np.ndarray  # marker start, seconds on the recording timebase
    t_rec_coarse: np.ndarray
    snr_db: np.ndarray  # matched-filter peak over the median envelope
    ok: np.ndarray  # bool


@dataclass
class ClockFit:
    ratio: float  # b: recording seconds per playback second
    drift_ppm: float
    run_id: np.ndarray  # continuous-run index for each marker
    run_offsets: np.ndarray  # a for each run, seconds
    run_starts_play: np.ndarray  # playback time at which each run begins
    resid_s: np.ndarray  # per-marker residual of the fit (NaN if not used)
    resid_rms_s: float
    interval_dev_s: np.ndarray  # per-interval deviation from the fitted rate
    bad_intervals: np.ndarray  # indices k: discontinuity between marker k and k+1
    threshold_s: float

    @property
    def offset_s(self) -> float:
        return float(self.run_offsets[0])


def _to_rate(x: np.ndarray, fs_from: int, fs_to: int) -> np.ndarray:
    if fs_from == fs_to:
        return x
    fr = Fraction(fs_to, fs_from)
    return resample_poly(x, fr.numerator, fr.denominator)


def _parabolic(y: np.ndarray, i: int) -> float:
    if i <= 0 or i >= len(y) - 1:
        return 0.0
    y0, y1, y2 = y[i - 1], y[i], y[i + 1]
    den = y0 - 2.0 * y1 + y2
    return 0.0 if den == 0.0 else float(0.5 * (y0 - y2) / den)


def find_markers(
    rec: np.ndarray,
    fs_rec: int,
    marker: np.ndarray,
    fs_play: int,
    marker_starts: np.ndarray,
    spec: MarkerSpec = MarkerSpec(),
    search_s: float = 0.005,
    track_s: float = 0.2,
    min_snr_db: float = 14.0,
) -> MarkerHits:
    """Locate every marker of the schedule in the recording."""
    rec = np.asarray(rec, dtype=np.float64)
    tmpl = _to_rate(marker, fs_play, fs_rec)
    m_len = len(tmpl)
    if len(rec) < m_len * 2:
        raise ValueError("recording is shorter than two markers")

    # corr[i] = sum_j rec[i + j] * tmpl[j]: peak index is the marker's first sample.
    corr = fftconvolve(rec, tmpl[::-1], mode="valid")
    env = np.abs(hilbert(corr, N=next_fast_len(len(corr)))[: len(corr)])
    floor = float(np.median(env)) + 1e-15

    expected = marker_starts / fs_play * fs_rec  # relative to the unknown offset
    expected = expected - expected[0]
    w = max(2, int(round(search_s * fs_rec)))

    # Global offset: slide the expected marker comb along the (widened) envelope.
    env_wide = maximum_filter1d(env, size=2 * w + 1)
    span = int(np.ceil(expected[-1])) + 1
    n_lags = len(env) - span
    if n_lags <= 0:
        raise ValueError("recording is shorter than the schedule")
    score = np.zeros(n_lags)
    for e in expected:
        i = int(round(e))
        score += env_wide[i : i + n_lags]
    d0 = int(np.argmax(score))

    # Per-marker search. The window is wide (but holds only one marker) so a
    # marker displaced by dropped or inserted samples is still found at its
    # true peak, not on the reverberant tail of where it was expected.
    n = len(expected)
    spacing = float(np.min(np.diff(expected))) if n > 1 else fs_rec
    w_track = max(w, int(min(track_s * fs_rec, 0.4 * spacing)))
    coarse = np.zeros(n)
    snr = np.zeros(n)
    ok = np.zeros(n, dtype=bool)
    last_good = None
    for k in range(n):
        if last_good is None:
            pred = d0 + expected[k]
        else:
            pred = coarse[last_good] + (expected[k] - expected[last_good])
        lo = max(1, int(round(pred)) - w_track)
        hi = min(len(env) - 1, int(round(pred)) + w_track + 1)
        if hi <= lo:
            coarse[k] = pred
            continue
        i = lo + int(np.argmax(env[lo:hi]))
        coarse[k] = i + _parabolic(env, i)
        snr[k] = 20.0 * np.log10(max(float(env[i]), 1e-300) / floor)
        ok[k] = snr[k] >= min_snr_db
        if ok[k]:
            last_good = k

    fine = _refine_relative(rec, fs_rec, coarse, ok, snr, m_len, spec)
    return MarkerHits(
        t_play=marker_starts / fs_play,
        t_rec=fine / fs_rec,
        t_rec_coarse=coarse / fs_rec,
        snr_db=snr,
        ok=ok,
    )


def _refine_relative(rec, fs_rec, coarse, ok, snr, m_len, spec, max_refine_samples: float = 2.0) -> np.ndarray:
    """Fine timing of each marker relative to one received reference marker.

    For a pure delay tau between two received markers the cross-spectrum phase
    is -2*pi*f*tau. A weighted fit through the origin over the chirp band gives
    tau to a small fraction of a sample.
    """
    fine = coarse.copy()
    good = np.flatnonzero(ok)
    if len(good) < 2:
        return fine
    ref = int(good[np.argmax(snr[good])])

    pad = int(round(0.002 * fs_rec))
    n = m_len + 2 * pad
    win = tukey(n, 0.2)
    nfft = next_fast_len(2 * n)
    f = rfftfreq(nfft, 1.0 / fs_rec)
    band = (f >= spec.f0 * 1.05) & (f <= spec.f1 * 0.95) & (f < 0.45 * fs_rec)
    fb = f[band]

    def spectrum(pos):
        r = int(round(pos))
        a = r - pad
        if a < 0 or a + n > len(rec):
            return r, None
        return r, rfft(rec[a : a + n] * win, nfft)[band]

    r_ref, x_ref = spectrum(coarse[ref])
    if x_ref is None:
        return fine
    c_ref = coarse[ref] - r_ref

    for k in good:
        r_k, x_k = spectrum(coarse[k])
        if x_k is None:
            continue
        cross = x_k * np.conj(x_ref)
        wgt = np.abs(cross)
        # No phase unwrapping: unwrapping across the band lets one noisy bin (a
        # notch from a reflection) add 2*pi to everything above it, which shifts
        # the result by several samples. Instead the delay is found by repeated
        # small corrections, each computed from the wrapped phase after removing
        # the delay found so far. That is unambiguous while the remaining delay
        # is under half a period of the highest frequency, about 3 samples, and
        # the coarse stage is far better than that.
        tau = 0.0
        for _ in range(4):
            ph = np.angle(cross * np.exp(2j * np.pi * fb * tau))
            tau += -np.sum(wgt * fb * ph) / (2.0 * np.pi * np.sum(wgt * fb * fb))
        candidate = r_k + tau * fs_rec + c_ref
        # The fine stage refines the coarse estimate; it must never move it far.
        if abs(candidate - coarse[k]) <= max_refine_samples:
            fine[k] = candidate
    return fine


def fit_clock(hits: MarkerHits, min_threshold_s: float = 30e-6) -> ClockFit:
    """Fit t_rec = a_run + b * t_play, splitting runs at discontinuities."""
    idx = np.flatnonzero(hits.ok)
    if len(idx) < 3:
        raise ValueError(f"only {len(idx)} usable markers; need at least 3")
    tp, tr = hits.t_play[idx], hits.t_rec[idx]
    dp, dr = np.diff(tp), np.diff(tr)

    b0 = float(np.median(dr / dp))
    dev = dr - b0 * dp
    mad = float(np.median(np.abs(dev - np.median(dev))))
    thr = max(min_threshold_s, 6.0 * 1.4826 * mad)
    bad = np.abs(dev) > thr

    run = np.concatenate([[0], np.cumsum(bad)]).astype(int)
    n_runs = int(run[-1]) + 1

    # Shared rate, one intercept per run.
    a_mat = np.zeros((len(tp), n_runs + 1))
    a_mat[:, 0] = tp
    a_mat[np.arange(len(tp)), run + 1] = 1.0
    coef, *_ = np.linalg.lstsq(a_mat, tr, rcond=None)
    b = float(coef[0])
    offsets = coef[1:]
    resid_used = tr - a_mat @ coef

    resid = np.full(len(hits.t_play), np.nan)
    resid[idx] = resid_used
    run_id = np.full(len(hits.t_play), -1)
    run_id[idx] = run

    # A run begins halfway through the interval that contains the discontinuity.
    starts = [-np.inf]
    for j in np.flatnonzero(bad):
        starts.append(0.5 * (tp[j] + tp[j + 1]))

    interval_dev = np.full(len(hits.t_play) - 1, np.nan)
    interval_dev[idx[:-1]] = dr - b * dp

    return ClockFit(
        ratio=b,
        drift_ppm=(b - 1.0) * 1e6,
        run_id=run_id,
        run_offsets=np.asarray(offsets, dtype=np.float64),
        run_starts_play=np.asarray(starts, dtype=np.float64),
        resid_s=resid,
        resid_rms_s=float(np.sqrt(np.mean(resid_used**2))),
        interval_dev_s=interval_dev,
        bad_intervals=idx[:-1][bad],
        threshold_s=thr,
    )


def sinc_interp(x: np.ndarray, pos: np.ndarray, cutoff: float = 1.0, half: int = 24, chunk: int = 32768) -> np.ndarray:
    """Band-limited interpolation of x at fractional sample positions `pos`.

    Hann-windowed sinc with 2*half taps. `cutoff` (<= 1, relative to Nyquist of
    x) must be lowered when the output is sampled more coarsely than the input.
    """
    x = np.asarray(x, dtype=np.float64)
    pos = np.asarray(pos, dtype=np.float64)
    out = np.empty(len(pos))
    taps = np.arange(-half + 1, half + 1)
    n_x = len(x)

    def one(s: int) -> None:
        p = pos[s : s + chunk]
        i0 = np.floor(p).astype(np.int64)
        u = taps[None, :] - (p - i0)[:, None]
        wgt = cutoff * np.sinc(cutoff * u) * (0.5 + 0.5 * np.cos(np.pi * u / half))
        wgt /= np.sum(wgt, axis=1, keepdims=True)
        idx = i0[:, None] + taps[None, :]
        valid = (idx >= 0) & (idx < n_x)
        vals = np.where(valid, x[np.clip(idx, 0, n_x - 1)], 0.0)
        out[s : s + chunk] = np.sum(vals * wgt, axis=1)

    starts = range(0, len(pos), chunk)
    if len(starts) > 4:  # a whole recording: the pieces do not depend on each other
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(one, starts))
    else:
        for s in starts:
            one(s)
    return out


def retime(
    rec: np.ndarray,
    fs_rec: int,
    fs_play: int,
    n_out: int,
    ratio: float,
    run_offsets: np.ndarray,
    run_starts_play: np.ndarray | None = None,
) -> np.ndarray:
    """Resample the recording onto the playback sample grid.

    Output sample n is the recording at t_rec = a_run + ratio * (n / fs_play).
    """
    t = np.arange(n_out) / fs_play
    offsets = np.atleast_1d(np.asarray(run_offsets, dtype=np.float64))
    if run_starts_play is None or len(offsets) == 1:
        a = offsets[0]
    else:
        which = np.searchsorted(np.asarray(run_starts_play)[1:], t, side="right")
        a = offsets[which]
    pos = (a + ratio * t) * fs_rec
    step = ratio * fs_rec / fs_play
    cutoff = min(1.0, 1.0 / step)
    return sinc_interp(rec, pos, cutoff=cutoff)


def retime_piecewise(
    rec: np.ndarray,
    fs_rec: int,
    fs_play: int,
    n_out: int,
    t_play_m: np.ndarray,
    t_rec_m: np.ndarray,
    ratio: float,
) -> np.ndarray:
    """Resample using a piecewise-linear time map through the marker points.

    Follows clock wander that is slower than the marker spacing. Outside the
    first and last marker the map continues at the fitted rate.
    """
    t = np.arange(n_out) / fs_play
    tp = np.asarray(t_play_m, dtype=np.float64)
    tr = np.asarray(t_rec_m, dtype=np.float64)
    t_rec = np.interp(t, tp, tr)
    before = t < tp[0]
    after = t > tp[-1]
    t_rec[before] = tr[0] + ratio * (t[before] - tp[0])
    t_rec[after] = tr[-1] + ratio * (t[after] - tp[-1])
    step = ratio * fs_rec / fs_play
    return sinc_interp(rec, t_rec * fs_rec, cutoff=min(1.0, 1.0 / step))


def tone_phasors(y: np.ndarray, fs: int, segments, trim_s: float = 0.02) -> np.ndarray:
    """Complex amplitude of each tone segment, referenced to absolute sample index."""
    trim = int(round(trim_s * fs))
    out = np.zeros(len(segments), dtype=np.complex128)
    for i, seg in enumerate(segments):
        n = np.arange(seg.start + trim, seg.start + seg.length - trim)
        n = n[n < len(y)]
        if len(n) == 0:
            continue
        out[i] = 2.0 * np.mean(y[n] * np.exp(-2j * np.pi * seg.freq * n / fs))
    return out


def relative_phase_deg(phasors: np.ndarray) -> np.ndarray:
    """Phase of each segment relative to the first, unwrapped, in degrees."""
    ph = np.unwrap(np.angle(phasors))
    return np.degrees(ph - ph[0])
