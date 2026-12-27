"""How the sound dies away in the room, frequency by frequency.

From a sweep's impulse response. For every band the envelope after the direct
sound is followed down:

* The map: level against time and frequency, each frequency relative to its
  own peak or to the loudest of all.
* The decay time: how long the level would take to fall 60 dB. It is read from
  a straight line fitted to the first 20 dB after the first 5 (T20) of the
  energy still to come (Schroeder's backward integral), and the first 10 dB
  (early decay, EDT, closer to what is heard).

A band only gets a figure where the measurement can support one: the decay
must stand clear of the noise far enough down, and must be slower than the
ringing of the band filter itself.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import fft, ifft, next_fast_len

USABLE_S = 1.0  # of the impulse response after the direct sound
LEAD_S = 0.05
MAP_BANDS = 12  # per octave, in the map
MAP_WIDTH = 1.0 / 3.0  # octaves, of each of its filters
MIN_FALL_DB = 35.0  # peak over noise needed for T20
MIN_BT = 4.0  # bandwidth times decay time below which the filter's own ringing would be read


@dataclass
class Decay:
    name: str
    f: np.ndarray  # band centres, third octaves, Hz
    t20: np.ndarray  # s; NaN where there is no trustworthy figure
    edt: np.ndarray
    map_f: np.ndarray  # band centres of the map
    map_t: np.ndarray  # s after the direct sound
    map_db: np.ndarray  # [frequency, time], 0 dB = the loudest peak of any band
    about: str = ""

    def longest(self, lo: float = 0.0, hi: float = 1e9) -> tuple[float, float]:
        """Frequency and T20 of the slowest band."""
        ok = np.isfinite(self.t20) & (self.f >= lo) & (self.f <= hi)
        if not np.any(ok):
            return float("nan"), float("nan")
        i = int(np.argmax(np.where(ok, self.t20, -1.0)))
        return float(self.f[i]), float(self.t20[i])

    def typical(self, lo: float = 200.0, hi: float = 4000.0) -> float:
        """The median T20 from lo to hi, s."""
        v = self.t20[(self.f >= lo) & (self.f <= hi)]
        v = v[np.isfinite(v)]
        return float(np.median(v)) if len(v) else float("nan")


def _envelopes(ir: np.ndarray, fs: int, centres: np.ndarray, width: float) -> np.ndarray:
    """Power envelope in each band. The filters are Gaussian in log frequency and have no delay."""
    n = next_fast_len(len(ir) + int(0.3 * fs))
    X = fft(ir, n)
    f = np.arange(n) * fs / n
    up = (f > 0) & (f < 0.5 * fs)
    lf = np.log2(np.maximum(f, 1e-9))
    out = np.empty((len(centres), len(ir)))
    for k, c in enumerate(centres):
        # -3 dB at half the width on either side
        w = np.where(up, np.exp(-0.5 * np.log(2.0) * ((lf - np.log2(c)) / (0.5 * width)) ** 2), 0.0)
        out[k] = np.abs(ifft(2.0 * X * w)[: len(ir)]) ** 2
    return out


def _fit(t: np.ndarray, db: np.ndarray, top: float, bottom: float) -> float:
    """Time for 60 dB at the slope between two levels of a falling curve."""
    sel = (db <= top) & (db >= bottom)
    if np.count_nonzero(sel) < 5:
        return float("nan")
    slope = np.polyfit(t[sel], db[sel], 1)[0]
    return float(-60.0 / slope) if slope < 0 else float("nan")


def band_decay(env: np.ndarray, start: int, fs: int, width_hz: float) -> tuple[float, float]:
    """T20 and early decay time of one band's power envelope, whose direct sound is at `start`."""
    e = env[start:]
    noise = float(np.mean(e[int(0.85 * len(e)) :]))
    peak = float(np.max(e[: max(1, int(0.1 * fs))]))
    if peak <= 0:
        return float("nan"), float("nan")
    fall = 10.0 * np.log10(peak / max(noise, 1e-30))
    if fall < 20.0:
        return float("nan"), float("nan")
    # Integrate up to where the envelope, smoothed over 20 ms, comes within 5 dB of the noise. What
    # the cut leaves out is added as the rest of an exponential decay at the slope just before it.
    k = max(1, int(0.02 * fs))
    smooth = np.convolve(e, np.ones(k) / k, mode="same")
    near = np.nonzero(smooth < noise * 10**0.5)[0]
    end = int(near[0]) if len(near) else len(e)
    if end < int(0.03 * fs):
        return float("nan"), float("nan")
    s = np.maximum(e[:end] - noise, 0.0)
    t = np.arange(end) / fs
    back = np.cumsum(s[::-1])[::-1]
    half = slice(end // 2, end)
    rate = np.polyfit(t[half], np.log(np.maximum(smooth[:end][half], 1e-30)), 1)[0]
    if rate < 0:
        back = back + max(float(smooth[end - 1]) - noise, 0.0) * fs / -rate
    db = 10.0 * np.log10(np.maximum(back, 1e-30) / back[0])
    t20 = _fit(t, db, -5.0, -25.0) if fall >= MIN_FALL_DB and db[-1] < -25.0 else float("nan")
    edt = _fit(t, db, 0.0, -10.0)
    return tuple(v if np.isfinite(v) and v * width_hz >= MIN_BT else float("nan") for v in (t20, edt))


def analyse_ir(ir: np.ndarray, start: int, fs: int, f_lo: float, f_hi: float, name: str = "", about: str = "") -> Decay:
    """`ir` holds the direct sound at index `start`, with a little before it, and the decay after it."""
    centres = 1000.0 * 2.0 ** (np.arange(-17, 14) / 3.0)
    centres = centres[(centres >= f_lo) & (centres <= f_hi)]
    width = 2.0 ** (1 / 6) - 2.0 ** (-1 / 6)
    figures = np.array([band_decay(e, start, fs, width * c) for c, e in zip(centres, _envelopes(ir, fs, centres, 1.0 / 3.0))])
    mf = 1000.0 * 2.0 ** (np.arange(-5 * MAP_BANDS - 8, int(4.4 * MAP_BANDS)) / MAP_BANDS)
    mf = mf[(mf >= f_lo) & (mf <= f_hi)]
    env = _envelopes(ir, fs, mf, MAP_WIDTH)
    step = max(1, int(0.002 * fs))
    first = max(0, start - int(0.02 * fs))
    n = (len(ir) - first) // step
    env = env[:, first : first + n * step].reshape(len(mf), n, step).mean(axis=2)
    db = 10.0 * np.log10(np.maximum(env, 1e-30) / np.max(env))
    return Decay(name, centres, figures[:, 0], figures[:, 1], mf, (first + (np.arange(n) + 0.5) * step - start) / fs, db, about)


def of_sweep(rep, name: str = "", about: str = "") -> Decay:
    fs = rep.fs
    lead, n = int(LEAD_S * fs), int(USABLE_S * fs)
    ir = np.roll(rep.ir_full, lead - rep.i0)[: lead + n]
    return analyse_ir(ir, lead, fs, rep.spec.f1 * 1.5, rep.spec.f2 / 1.5, name, about)
