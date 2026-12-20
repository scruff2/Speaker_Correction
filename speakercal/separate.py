"""Splitting the music-run residual into its parts.

The residual of a music run (recording minus the linear prediction) mixes
three things that need telling apart before any of it is called distortion:

late reverberation   linear, but it arrives later than the model can reach.
                     A longer model absorbs it. The model length is swept
                     and the residual plotted against it: where the curve
                     levels off, the room has been accounted for.

noise                not repeatable. Play the same excerpt again and the
                     noise is different while everything the speaker and the
                     room do to the music is the same. The part that differs
                     between passes is the noise.

the remainder        repeats exactly, and is not a fixed linear filter of the
                     music however long. This is the upper bound on
                     distortion (it also holds any signal-dependent
                     processing in the playback chain).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
from scipy.signal import csd, welch

from .sync import sinc_interp

# Every model needs enough averages behind it. With fewer than this many
# window lengths of music, the fit starts to absorb noise and the residual
# reads low (by about 1 / MIN_WINDOWS of the noise power).
MIN_WINDOWS = 16
MAX_NPERSEG = 2**18
MIN_NPERSEG = 2**11
# A repeatable remainder smaller than this fraction of the non-repeatable
# power cannot be told from zero: it is reported as an upper limit.
RESOLVE_RATIO = 0.1


@dataclass
class ModelSweep:
    nperseg: np.ndarray  # model length in samples
    length_s: np.ndarray  # the same in seconds
    resid_power: np.ndarray  # in-band residual power for each length
    rec_power: float  # in-band recorded power, same units
    resid_long: np.ndarray  # residual trace of the longest model
    f_long: np.ndarray
    h_long: np.ndarray

    @property
    def residual_db(self) -> np.ndarray:
        return 10.0 * np.log10(np.maximum(self.resid_power, 1e-30) / max(self.rec_power, 1e-30))


def model_lengths(n: int, base: int) -> list[int]:
    """Powers of two from MIN_NPERSEG up to the longest the excerpt supports; always includes `base`."""
    top = min(MAX_NPERSEG, max(base, n // MIN_WINDOWS))
    out = []
    k = MIN_NPERSEG
    while k <= top:
        out.append(k)
        k *= 2
    if base not in out:
        out = sorted(set(out + [base]))
    return out


def inband_power(sig: np.ndarray, fs: int, band: tuple[float, float], nperseg: int) -> float:
    f, p = welch(sig, fs, nperseg=min(nperseg, len(sig)))
    sel = (f >= band[0]) & (f <= band[1])
    return float(np.sum(p[sel]))


def sweep_model_length(x: np.ndarray, xm: np.ndarray, ym: np.ndarray, mask: np.ndarray, fs: int,
                       band: tuple[float, float], base: int) -> ModelSweep:
    """Fit the linear model at a ladder of lengths and measure the in-band residual of each.

    x is the played signal, xm and ym the played and recorded signals with
    the untrusted stretches faded out by `mask`. The procedure at each length
    is the one the main analysis uses at `base`: an H1 estimate with that
    window length, applied to the whole excerpt in the frequency domain.
    """
    n = len(x)
    lengths = model_lengths(n, base)
    nfft = next_fast_len(n + 2 * lengths[-1])
    ff = rfftfreq(nfft, 1.0 / fs)
    xf = rfft(x, nfft)
    rec_power = inband_power(ym, fs, band, base)
    powers = []
    resid = np.zeros(0)
    f = h = np.zeros(0)
    for nper in lengths:
        f, pxy = csd(xm, ym, fs, nperseg=nper)
        _, pxx = welch(xm, fs, nperseg=nper)
        h = pxy / np.maximum(pxx, 1e-30)
        hi = np.interp(ff, f, h.real) + 1j * np.interp(ff, f, h.imag)
        resid = ym - irfft(xf * hi, nfft)[:n] * mask
        powers.append(inband_power(resid, fs, band, base))
    return ModelSweep(
        nperseg=np.array(lengths), length_s=np.array(lengths) / fs, resid_power=np.array(powers),
        rec_power=rec_power, resid_long=resid, f_long=f, h_long=h,
    )


def track_delay(ref: np.ndarray, y: np.ndarray, fs: int, mask: np.ndarray, win_s: float = 1.0,
                hop_s: float = 0.5, band: tuple[float, float] = (300.0, 4000.0)):
    """Delay of y against ref in sliding windows, from the phase slope of their cross-spectrum.

    Both must already be within a fraction of a sample of each other (no
    unwrapping is done). Returns window centre times (s), delay (s, positive =
    y later) and a weight for each window.
    """
    win, hop = int(win_s * fs), int(hop_s * fs)
    w = np.hanning(win)
    fw = rfftfreq(win, 1.0 / fs)
    sel = (fw >= band[0]) & (fw <= band[1])
    fb = fw[sel]
    tt, tau, wt = [], [], []
    for a in range(0, len(ref) - win + 1, hop):
        if np.min(mask[a : a + win]) < 0.5:
            continue
        cross = rfft(y[a : a + win] * w)[sel] * np.conj(rfft(ref[a : a + win] * w)[sel])
        wgt = np.abs(cross)
        den = float(np.sum(wgt * fb * fb))
        if den <= 0:
            continue
        tau.append(-float(np.sum(wgt * fb * np.angle(cross))) / (2.0 * np.pi * den))
        wt.append(float(np.sum(wgt)))
        tt.append((a + win / 2) / fs)
    return np.array(tt), np.array(tau), np.array(wt)


def fit_delay_line(t: np.ndarray, tau: np.ndarray, wt: np.ndarray) -> tuple[float, float]:
    """Weighted straight line through a delay track, ignoring quiet windows and outliers. Returns (a, b)."""
    if len(t) < 4:
        return (float(np.median(tau)) if len(tau) else 0.0), 0.0
    keep = wt >= 0.05 * np.median(wt)
    for _ in range(3):
        if np.sum(keep) < 4:
            break
        b, a = np.polyfit(t[keep], tau[keep], 1, w=np.sqrt(wt[keep]))
        dev = tau - (a + b * t)
        mad = 1.4826 * np.median(np.abs(dev[keep] - np.median(dev[keep])))
        new = (wt >= 0.05 * np.median(wt)) & (np.abs(dev) <= max(4.0 * mad, 1e-9))
        if np.array_equal(new, keep):
            break
        keep = new
    if np.sum(keep) < 4:
        return float(np.median(tau)), 0.0
    b, a = np.polyfit(t[keep], tau[keep], 1, w=np.sqrt(wt[keep]))
    return float(a), float(b)


def align_pass(ref: np.ndarray, y: np.ndarray, fs: int, mask: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Bring a repeat pass onto the timing of the reference pass.

    Each pass is timed against the played signal on its own, which leaves
    them a microsecond or so apart. The two recordings are almost identical,
    so their relative delay can be measured far more finely than that and
    removed. Returns (aligned y, delay at mid-run in s, relative drift in ppm).
    """
    t, tau, wt = track_delay(ref, y, fs, mask)
    a, b = fit_delay_line(t, tau, wt)
    n = len(y)
    t_mid = 0.5 * n / fs
    idx = np.arange(n, dtype=np.float64)
    aligned = sinc_interp(y, idx + (a + b * idx / fs) * fs)
    return aligned, a + b * t_mid, b * 1e6


@dataclass
class RepeatSplit:
    """What repeating the excerpt shows about the residual. Powers are in-band and share one unit."""

    passes: int
    rec_power: float  # recorded power, mean over the passes
    resid_power: float  # residual of the standard model, mean over the passes
    resid_long_power: float  # residual of the longest model, mean over the passes
    nonrep_power: float  # the part of the recording that differs from pass to pass
    band_nonrep_db: np.ndarray  # the same per third-octave band, dBFS
    pass_delay_us: list  # delay of each later pass against the first, before it was removed
    pass_drift_ppm: list
    pass_residual_db: list  # standard-model residual of each pass on its own

    @staticmethod
    def _db(p: float, ref: float) -> float:
        return float(10.0 * np.log10(p / ref)) if p > 0 and ref > 0 else float("-inf")

    @property
    def nonrep_db(self) -> float:
        return self._db(self.nonrep_power, self.rec_power)

    @property
    def late_power(self) -> float:
        return max(self.resid_power - self.resid_long_power, 0.0)

    @property
    def late_db(self) -> float:
        return self._db(self.late_power, self.rec_power)

    @property
    def remainder_power(self) -> float:
        return self.resid_long_power - self.nonrep_power

    @property
    def remainder_resolved(self) -> bool:
        return self.remainder_power > RESOLVE_RATIO * self.nonrep_power

    @property
    def remainder_db(self) -> float:
        """The repeatable remainder, or its upper limit when it cannot be resolved."""
        p = self.remainder_power if self.remainder_resolved else RESOLVE_RATIO * self.nonrep_power
        return self._db(p, self.rec_power)

    def shares_pct(self) -> dict:
        """How the standard-model residual divides up, in percent of its power."""
        tot = self.resid_power
        if tot <= 0:
            return {"late": float("nan"), "nonrep": float("nan"), "remainder": float("nan")}
        return {
            "late": 100.0 * self.late_power / tot,
            "nonrep": 100.0 * self.nonrep_power / tot,
            "remainder": 100.0 * max(self.remainder_power, 0.0) / tot,
        }

    def summary(self) -> dict:
        sh = self.shares_pct()
        return {
            "passes": self.passes,
            "not_repeatable_db": self.nonrep_db,
            "late_reverberation_db": self.late_db,
            "repeatable_remainder_db": self.remainder_db,
            "repeatable_remainder_resolved": bool(self.remainder_resolved),
            "share_late_pct": sh["late"],
            "share_not_repeatable_pct": sh["nonrep"],
            "share_remainder_pct": sh["remainder"],
            "pass_delay_us": [round(v, 3) for v in self.pass_delay_us],
            "pass_drift_ppm": [round(v, 4) for v in self.pass_drift_ppm],
            "pass_residual_db": [round(v, 2) for v in self.pass_residual_db],
        }


def nonrepeatable_psd(passes: list[np.ndarray], mask: np.ndarray, fs: int, nperseg: int):
    """Power spectrum of the part of the recording that changes from pass to pass.

    With R passes of the same excerpt, each is the repeatable signal plus its
    own noise. The spread about the mean, scaled by 1 / (R - 1), is an
    unbiased estimate of one pass's noise power.
    """
    mean = np.mean(passes, axis=0)
    total = None
    f = np.zeros(0)
    for y in passes:
        f, p = welch((y - mean) * mask, fs, nperseg=min(nperseg, len(mean)))
        total = p if total is None else total + p
    return f, total / (len(passes) - 1)
