"""Linear correction: an equaliser designed from a measured response.

A music run measures the response of the whole chain, speaker and room and
microphone, from the played signal to the recording. The correction is the
filter that brings that response to a flat target inside a chosen band:

* The measured response is smoothed over a fraction of an octave first, so
  that narrow notches from reflections are not "corrected". They belong to
  one microphone position and move when the microphone does.
* Boost and cut are limited. A speaker cannot be made to produce output it
  does not have, and boosting a deep hole only adds distortion.
* Outside the band the correction fades to 0 dB and leaves the music alone.
* The filter is minimum phase: it has no pre-ringing and adds no delay.

Only the magnitude of the response is corrected this way. Late reverberation
and the repeatable non-linear remainder are not touched.

A correction can hold a timing filter instead (`design_timing_correction`, see
`waveform.py`). It corrects level and timing together, so that the waveform at
the microphone comes closer to the source, at the price of a fixed delay.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.fft import irfft, rfft, rfftfreq
from scipy.io import wavfile
from scipy.signal import fftconvolve

from .waveform import FILTER_HZ, PRE_S, Timing, WaveformMatch, cut_out, design_timing, waveform_match

GRID_LO, GRID_HI, GRID_PER_OCTAVE = 20.0, 20000.0, 48
FADE_OCTAVES = 0.5  # the correction fades out over this much beyond each band edge


def log_grid() -> np.ndarray:
    n = int(round(np.log2(GRID_HI / GRID_LO) * GRID_PER_OCTAVE)) + 1
    return GRID_LO * 2.0 ** (np.arange(n) / GRID_PER_OCTAVE)


def smooth_fractional_octave(f: np.ndarray, power: np.ndarray, grid: np.ndarray, fraction: int) -> np.ndarray:
    """Mean of `power` over a window 1/fraction octave wide, centred on each grid frequency."""
    f = np.asarray(f, dtype=np.float64)
    csum = np.concatenate([[0.0], np.cumsum(power)])
    half = 2.0 ** (0.5 / fraction)
    a = np.searchsorted(f, grid / half, side="left")
    b = np.searchsorted(f, grid * half, side="right")
    wide = b > a
    out = np.interp(grid, f, power)  # where the window is narrower than one bin
    out[wide] = (csum[b[wide]] - csum[a[wide]]) / (b[wide] - a[wide])
    return out


def band_weight(grid: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    """1 inside the band, falling to 0 over FADE_OCTAVES beyond each edge."""
    lo, hi = band
    below = np.clip(np.log2(lo / grid) / FADE_OCTAVES, 0.0, 1.0)
    above = np.clip(np.log2(grid / hi) / FADE_OCTAVES, 0.0, 1.0)
    return 0.5 * (1.0 + np.cos(np.pi * np.maximum(below, above)))


def flatness_db(grid: np.ndarray, resp_db: np.ndarray, band: tuple[float, float]) -> float:
    """RMS deviation of a response from its own mean inside the band, in dB.

    The grid is logarithmic, so every octave counts equally.
    """
    sel = (grid >= band[0]) & (grid <= band[1])
    if not np.any(sel):
        return float("nan")
    return float(np.std(resp_db[sel]))


def minimum_phase_fir(grid: np.ndarray, gain_db: np.ndarray, fs: int, n_taps: int | None = None,
                      hold_ends: bool = False) -> np.ndarray:
    """A minimum-phase FIR filter whose magnitude follows gain_db.

    Outside the grid the gain is 0 dB, or with `hold_ends` the value at the
    nearest end of the grid, for a curve that does not come back to 0 dB there.
    """
    if n_taps is None:
        n_taps = 2 * int(round(4096 * fs / 48000.0))
    nfft = 1 << int(np.ceil(np.log2(8 * n_taps)))
    ff = rfftfreq(nfft, 1.0 / fs)
    left, right = (float(gain_db[0]), float(gain_db[-1])) if hold_ends else (0.0, 0.0)
    g = np.interp(np.log(np.maximum(ff, 1e-3)), np.log(grid), gain_db, left=left, right=right)
    cep = irfft(g * (np.log(10.0) / 20.0), nfft)
    # Fold the cepstrum onto positive time: the minimum-phase system with the same magnitude.
    fold = np.zeros(nfft)
    fold[0] = 1.0
    fold[1 : nfft // 2] = 2.0
    fold[nfft // 2] = 1.0
    h = irfft(np.exp(rfft(cep * fold)), nfft)[:n_taps]
    tail = n_taps // 8
    h[-tail:] *= 0.5 * (1.0 + np.cos(np.pi * np.arange(tail) / tail))
    return h


@dataclass
class Correction:
    f: np.ndarray  # log-spaced frequency grid, Hz
    gain_db: np.ndarray  # correction gain on that grid
    before_db: np.ndarray  # smoothed measured response on that grid, before correction
    band: tuple
    max_boost_db: float
    max_cut_db: float
    fraction: int  # smoothing, 1/fraction octave
    target_db: float
    source: str = ""  # the capture it was designed from
    created: str = ""
    path: str = ""
    label: str = ""  # which speaker or setup it is for, e.g. "Left"
    # Smoothed response predicted with the correction in place, on the grid: the gain
    # applied to the measured response first and the result smoothed. None in files
    # saved before this was stored.
    after_db: np.ndarray | None = None
    # The microphone calibration the run was analysed with, e.g. "7226051.txt (0 deg)". Empty: none,
    # so the microphone's own response is part of what the correction corrects.
    mic: str = ""
    # The filter itself, when it corrects timing as well as level. gain_db is then its smoothed gain,
    # for display and for equalisers that have no other way. None: minimum phase, from gain_db.
    timing: Timing | None = None

    @property
    def delay_s(self) -> float:
        """How much later everything comes out of the filter."""
        return self.timing.delay_s if self.timing is not None else 0.0

    @property
    def peak_gain_db(self) -> float:
        """The filter's largest gain at any frequency, fine structure included."""
        if self.timing is None:
            return float(np.max(self.gain_db))
        r = np.abs(self.timing.response_at(np.arange(1.0, FILTER_HZ)))
        return float(20.0 * np.log10(np.max(r)))

    @property
    def name(self) -> str:
        return Path(self.path).stem if self.path else f"correction {self.created}"

    @property
    def title(self) -> str:
        """How the correction is listed: its label if it has one, then when it was made."""
        when = self.created[:16] if self.created else self.name
        what = f", timing {self.timing.name}" if self.timing is not None else ""
        return f"{self.label}{what}  ({when})" if self.label else f"{self.name}{what}"

    def describe(self) -> str:
        """A few lines on what the correction is and where it came from."""
        inb = (self.f >= self.band[0]) & (self.f <= self.band[1])
        lines = [
            f"{self.label or 'no label'}: {self.name}",
            f"made {self.created or 'unknown'} from {self.source or 'an unknown run'}",
            f"microphone calibration: {self.mic or 'none (its response is part of the correction)'}",
            f"band {self.band[0]:.0f} to {self.band[1]:.0f} Hz, smoothing 1/{self.fraction} octave",
            f"limits +{self.max_boost_db:.0f} / -{self.max_cut_db:.0f} dB, "
            f"gain used {np.min(self.gain_db[inb]):+.1f} to {np.max(self.gain_db[inb]):+.1f} dB",
            f"response in band: {flatness_db(self.f, self.before_db, self.band):.1f} dB rms before, "
            f"{flatness_db(self.f, self.predicted_db, self.band):.1f} dB rms predicted"
            + ("" if self.prediction_is_exact else " (older file: reads too well)"),
        ]
        if self.timing is not None:
            lines.append(f"corrects timing too, window {self.timing.name}; delays the sound by {1e3 * self.delay_s:.0f} ms")
        return "\n".join(lines)

    def write(self, path: Path) -> Path:
        """Save to a given file (replacing it), for example after changing the label."""
        np.savez_compressed(Path(path), kind="correction", **self.arrays())
        self.path = str(path)
        return Path(path)

    def gain_at(self, freqs: np.ndarray) -> np.ndarray:
        fr = np.maximum(np.asarray(freqs, dtype=np.float64), 1e-3)
        return np.interp(np.log(fr), np.log(self.f), self.gain_db, left=0.0, right=0.0)

    def power_gain_at(self, freqs: np.ndarray) -> np.ndarray:
        """The filter's gain as a power ratio, with the fine structure a timing filter has."""
        if self.timing is None:
            return 10.0 ** (self.gain_at(freqs) / 10.0)
        return np.abs(self.timing.response_at(freqs)) ** 2

    @property
    def prediction_is_exact(self) -> bool:
        """Whether the prediction was made the way the real chain works (see predicted_db)."""
        return self.after_db is not None

    @property
    def predicted_db(self) -> np.ndarray:
        """The smoothed response the correction should give, on the grid.

        The real chain applies the gain to the response as it is, fine structure
        and all, and a measurement smooths the result afterwards. Where the gain
        and the response both change quickly inside one smoothing window, that
        is not the smoothed response plus the gain: the sum reads too flat.
        The prediction stored at design time is made in the right order. Files
        saved before it was stored fall back to the sum.
        """
        if self.after_db is not None:
            return self.after_db
        return self.before_db + self.gain_db

    def fir(self, fs: int) -> np.ndarray:
        """The filter at one sample rate. It delays the sound by `delay_s`."""
        if self.timing is not None:
            return self.timing.fir(fs)
        return minimum_phase_fir(self.f, self.gain_db, fs)

    def apply(self, x: np.ndarray, fs: int) -> np.ndarray:
        """Filter a signal (samples in rows, channels in columns if 2-D). Same length out.

        A timing filter's delay is taken off again, so the result lines up
        with the original.
        """
        h = self.fir(fs)
        d = int(round(self.delay_s * fs))
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            return fftconvolve(x, h)[d : d + len(x)]
        return np.stack([fftconvolve(x[:, c], h)[d : d + len(x)] for c in range(x.shape[1])], axis=1)

    def apply_within(self, x: np.ndarray, fs: int, ceiling: float) -> tuple[np.ndarray, float]:
        """Filter, then turn the result down if its peak would pass `ceiling`. Returns (signal, trim in dB <= 0)."""
        y = self.apply(x, fs)
        peak = float(np.max(np.abs(y))) if y.size else 0.0
        if peak <= ceiling or peak <= 0:
            return y, 0.0
        return y * (ceiling / peak), float(20.0 * np.log10(ceiling / peak))

    def meta(self) -> dict:
        m = {"band": [float(self.band[0]), float(self.band[1])], "max_boost_db": self.max_boost_db,
             "max_cut_db": self.max_cut_db, "fraction": self.fraction, "target_db": self.target_db,
             "source": self.source, "created": self.created, "label": self.label, "mic": self.mic}
        if self.timing is not None:
            m["timing"] = {"periods": self.timing.periods, "delay_s": self.timing.delay_s, "length_s": self.timing.length_s}
        return m

    def arrays(self) -> dict:
        """What a capture or a correction file stores."""
        out = {"corr_f": self.f, "corr_gain_db": self.gain_db, "corr_before_db": self.before_db,
               "corr_meta": json.dumps(self.meta())}
        if self.after_db is not None:
            out["corr_after_db"] = self.after_db
        if self.timing is not None:
            out["corr_response"] = self.timing.response
        return out

    def save(self, folder: Path) -> Path:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"correction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.npz"
        np.savez_compressed(path, kind="correction", **self.arrays())
        self.path = str(path)
        return path

    @staticmethod
    def from_arrays(d, path: str = "") -> "Correction":
        m = json.loads(str(d["corr_meta"]))
        keys = d.files if hasattr(d, "files") else d.keys()
        after = np.asarray(d["corr_after_db"], dtype=np.float64) if "corr_after_db" in keys else None
        timing = Timing(np.asarray(d["corr_response"]), **m["timing"]) if "timing" in m else None
        return Correction(
            f=np.asarray(d["corr_f"], dtype=np.float64), gain_db=np.asarray(d["corr_gain_db"], dtype=np.float64),
            before_db=np.asarray(d["corr_before_db"], dtype=np.float64), band=tuple(m["band"]),
            max_boost_db=m["max_boost_db"], max_cut_db=m["max_cut_db"], fraction=m["fraction"],
            target_db=m["target_db"], source=m.get("source", ""), created=m.get("created", ""), path=path, label=m.get("label", ""),
            after_db=after, mic=m.get("mic", ""), timing=timing,
        )

    @staticmethod
    def load(path: Path) -> "Correction":
        with np.load(Path(path), allow_pickle=False) as d:
            if "corr_f" not in d.files:
                raise ValueError(f"{Path(path).name} does not hold a correction")
            return Correction.from_arrays(d, str(path))


def list_corrections(folder: Path) -> list[Correction]:
    """Every correction saved in a folder, newest first. Files that cannot be read are skipped."""
    out = []
    for p in sorted(Path(folder).glob("correction_*.npz"), reverse=True):
        try:
            out.append(Correction.load(p))
        except Exception:
            continue
    return out


def smoothed_response_db(f: np.ndarray, h: np.ndarray, fraction: int = 6, applied: Correction | None = None,
                         trim_db: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Smoothed magnitude response on the log grid, in dB.

    `h` is the response from the signal that was played to the recording. If
    that signal had a correction applied, pass it as `applied` (with the level
    trim that went with it): the result is then the response from the
    original music to the recording, which is what the listener gets.

    The correction's gain goes onto the response before the smoothing, as it
    does in the real chain. Adding it to the smoothed response instead reads
    too flat wherever the gain is steep (1.5 dB at 87 dB per octave, measured).
    """
    grid = log_grid()
    power = np.abs(h) ** 2
    if applied is not None:
        power = power * applied.power_gain_at(f)
    p = smooth_fractional_octave(f, power, grid, fraction)
    db = 10.0 * np.log10(np.maximum(p, 1e-30))
    if applied is not None:
        db = db + trim_db
    return grid, db


def design_correction(f: np.ndarray, h: np.ndarray, band: tuple[float, float] = (200.0, 8000.0),
                      max_boost_db: float = 12.0, max_cut_db: float = 24.0, fraction: int = 6,
                      source: str = "", label: str = "", mic: str = "") -> Correction:
    """Design the correction that flattens a measured response inside `band`.

    `h` is the response from the signal that was played to the recording, so
    it is the response of the chain itself whether or not the played signal
    had a correction applied. A correction designed from a corrected run
    therefore replaces the earlier one; it is not added to it.
    """
    if band[1] <= band[0]:
        raise ValueError("the band's high limit must be above its low limit")
    grid, chain_db = smoothed_response_db(f, h, fraction)
    inb = (grid >= band[0]) & (grid <= band[1])
    if not np.any(inb):
        raise ValueError("the band holds no measured frequencies")
    target = float(np.median(chain_db[inb]))
    gain = np.clip(target - chain_db, -abs(max_cut_db), abs(max_boost_db)) * band_weight(grid, band)
    c = Correction(
        f=grid, gain_db=gain, before_db=chain_db, band=(float(band[0]), float(band[1])),
        max_boost_db=float(abs(max_boost_db)), max_cut_db=float(abs(max_cut_db)), fraction=int(fraction),
        target_db=target, source=source, created=datetime.now().strftime("%Y-%m-%d %H:%M:%S"), label=label, mic=mic,
    )
    c.after_db = predict_response_db(c, f, h)
    return c


def design_timing_correction(ir_full: np.ndarray, i0: int, fs: int, periods: float, band: tuple[float, float] = (200.0, 8000.0),
                             max_boost_db: float = 6.0, max_cut_db: float = 24.0, fraction: int = 6,
                             source: str = "", label: str = "", mic: str = "") -> Correction:
    """Design a correction of level and timing together from a sweep's impulse response.

    `i0` is the index of the direct sound. `periods` is the window: how many
    periods of each frequency are taken as belonging to the sound, or
    waveform.WHOLE_ROOM for everything measured. See waveform.py for what a
    long window costs away from the microphone.
    """
    if band[1] <= band[0]:
        raise ValueError("the band's high limit must be above its low limit")
    weight = band_weight(np.maximum(np.arange(int(FILTER_HZ) + 1, dtype=np.float64), 1e-3), band)
    timing = design_timing(ir_full, i0, fs, band, weight, periods, max_boost_db, max_cut_db)
    f = np.arange(1.0, FILTER_HZ)
    h = np.abs(rfft(cut_out(ir_full, i0, fs), fs))[1 : len(f) + 1]
    grid, before = smoothed_response_db(f[: len(h)], h, fraction)
    # The window sees the speaker and part of the room; the ear judges the tone with all of it. So the
    # level is evened out as in the other design, on what the filter so far leaves. The timing stays.
    # Twice, because the limit on boost takes back some of the first round.
    k = slice(1, len(h) + 1)
    inb = (f[: len(h)] >= band[0]) & (f[: len(h)] <= band[1])
    share = (1.0 / f[: len(h)])[inb] / np.sum(1.0 / f[: len(h)][inb])  # every octave counts equally
    for _ in range(2):
        gain = np.abs(timing.response[k])
        level = np.interp(np.log(f[: len(h)]), np.log(grid), smoothed_response_db(f[: len(h)], gain * h, fraction)[1])
        gain_db = 20.0 * np.log10(gain) + (float(np.sum(level[inb] * share)) - level) * weight[k]
        gain_db = np.clip(gain_db, -abs(max_cut_db), abs(max_boost_db))
        timing.response[k] *= 10.0 ** (gain_db / 20.0) / gain
    gain = 10.0 * np.log10(smooth_fractional_octave(f, np.abs(timing.response_at(f)) ** 2, grid, fraction))
    gain = np.where(band_weight(grid, band) > 0, gain, 0.0)
    c = Correction(
        f=grid, gain_db=gain, before_db=before, band=(float(band[0]), float(band[1])),
        max_boost_db=float(abs(max_boost_db)), max_cut_db=float(abs(max_cut_db)), fraction=int(fraction),
        target_db=float(np.median(before[(grid >= band[0]) & (grid <= band[1])])), source=source,
        created=datetime.now().strftime("%Y-%m-%d %H:%M:%S"), label=label, mic=mic, timing=timing,
    )
    c.after_db = predict_response_db(c, f[: len(h)], h)
    return c


def predict_match(correction: Correction, ir_full: np.ndarray, i0: int, fs: int, band: tuple[float, float]) -> WaveformMatch:
    """The waveform match `correction` should give on a chain with this impulse response, room included.

    Applied to the sweep it was designed from, it reads too well for a long
    window: that sweep's own noise and chance details were corrected as well.
    Applied to another sweep it is a fair test.
    """
    y = fftconvolve(cut_out(ir_full, i0, fs), correction.fir(fs))
    return waveform_match(y, fs, band, at=int(round(PRE_S * fs)) + int(round(correction.delay_s * fs)))


def predict_response_db(correction: Correction, f: np.ndarray, h: np.ndarray) -> np.ndarray:
    """The smoothed response `correction` should give on a chain whose response is `h`, on the grid."""
    return smoothed_response_db(f, h, correction.fraction, applied=correction)[1]


def export_corrected_wav(correction, src: Path, dst: Path, ceiling_dbfs: float = -0.3) -> dict:
    """Write a corrected copy of a WAV file at the file's own rate.

    `correction` is one Correction, applied to every channel, or a sequence
    with one Correction per channel (left first), so that each speaker gets
    the correction that was measured for it.

    The result is turned down just enough to keep its peaks below the
    ceiling. All channels are turned down by the same amount, so the balance
    between them is not changed. 16-bit files are written as 16-bit with
    triangular dither.
    """
    sr, data = wavfile.read(str(src))
    per_channel = None if isinstance(correction, Correction) else list(correction)
    n_ch = 1 if data.ndim == 1 else data.shape[1]
    if per_channel is not None and len(per_channel) != n_ch:
        raise ValueError(f"{len(per_channel)} corrections were given for a file with {n_ch} channels")
    if np.issubdtype(data.dtype, np.integer):
        if data.dtype == np.uint8:
            x = (data.astype(np.float64) - 128.0) / 128.0
        else:
            x = data.astype(np.float64) / float(np.iinfo(data.dtype).max)
    else:
        x = data.astype(np.float64)
    before_peak = float(np.max(np.abs(x))) if x.size else 0.0
    ceiling = 10.0 ** (ceiling_dbfs / 20.0)
    if per_channel is None:
        y = correction.apply(x, sr)
    elif n_ch == 1:
        y = per_channel[0].apply(x, sr)
    else:
        y = np.stack([c.apply(x[:, k], sr) for k, c in enumerate(per_channel)], axis=1)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    trim_db = 0.0
    if peak > ceiling:
        trim_db = float(20.0 * np.log10(ceiling / peak))
        y = y * (ceiling / peak)
    if data.dtype in (np.int16, np.uint8):
        rng = np.random.default_rng(0)
        dither = rng.random(y.shape) - rng.random(y.shape)  # triangular, 2 LSB peak to peak
        out = np.clip(np.round(y * 32767.0 + dither), -32768, 32767).astype(np.int16)
    elif np.issubdtype(data.dtype, np.integer):
        out = np.clip(np.round(y * 2147483647.0), -2147483648, 2147483647).astype(np.int32)
    else:
        out = y.astype(np.float32)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(dst), sr, out)
    return {"sample_rate": int(sr), "channels": 1 if x.ndim == 1 else int(x.shape[1]),
            "seconds": len(x) / sr, "trim_db": trim_db,
            "peak_before_dbfs": float(20 * np.log10(max(before_peak, 1e-12))),
            "peak_after_dbfs": float(20 * np.log10(max(float(np.max(np.abs(y))), 1e-12))),
            "bits": int(out.dtype.itemsize * 8), "path": str(dst)}
