"""Linear correction: an equaliser designed from a measured response.

A music run measures the response of the whole chain, speaker and room and
microphone, from the played signal to the recording. The correction is the
filter that brings that response to a target (target.py), flat unless another
is chosen, inside a chosen band:

* The measured response is smoothed over a fraction of an octave first, so
  that narrow notches from reflections are not "corrected". They belong to
  one microphone position and move when the microphone does.
* Boost and cut are limited. A speaker cannot be made to produce output it
  does not have, and boosting a deep hole only adds distortion.
* Outside the band the correction fades to 0 dB and leaves the music alone.
* The filter is minimum phase: it has no pre-ringing and adds no delay.

Only the magnitude of the response is corrected this way. Late reverberation
and the repeatable non-linear remainder are not touched.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.fft import irfft, rfft, rfftfreq
from scipy.io import wavfile
from scipy.signal import fftconvolve

from .target import FLAT, Target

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
    # The target's shape on the grid, dB, and its name. None: flat.
    shape_db: np.ndarray | None = None
    target: str = "flat"
    # Dips that were left alone because no correction can fill them (dips.py): [{"hz", "depth_db", "why"}].
    dips: list = field(default_factory=list)

    def unevenness(self, resp_db: np.ndarray, band: tuple | None = None) -> float:
        """How far a response on the grid is from the target's shape inside the band, dB rms."""
        d = resp_db if self.shape_db is None else resp_db - self.shape_db
        return flatness_db(self.f, d, band or self.band)

    @property
    def peak_gain_db(self) -> float:
        """The filter's largest gain at any frequency."""
        return float(np.max(self.gain_db))

    @property
    def name(self) -> str:
        return Path(self.path).stem if self.path else f"correction {self.created}"

    @property
    def title(self) -> str:
        """How the correction is listed: its label if it has one, then when it was made."""
        when = self.created[:16] if self.created else self.name
        return f"{self.label}  ({when})" if self.label else self.name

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
            f"target: {self.target}",
            f"unevenness in band: {self.unevenness(self.before_db):.1f} dB rms before, "
            f"{self.unevenness(self.predicted_db):.1f} dB rms predicted"
            + ("" if self.prediction_is_exact else " (older file: reads too well)"),
        ]
        if self.dips:
            lines.append("dips left alone, from reflections: " + ", ".join(f"{d['hz']:.0f} Hz" for d in self.dips))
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
        """The filter's gain as a power ratio."""
        return 10.0 ** (self.gain_at(freqs) / 10.0)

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
        """The filter at one sample rate. It adds no delay."""
        return minimum_phase_fir(self.f, self.gain_db, fs)

    def apply(self, x: np.ndarray, fs: int) -> np.ndarray:
        """Filter a signal (samples in rows, channels in columns if 2-D). Same length out."""
        h = self.fir(fs)
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            return fftconvolve(x, h)[: len(x)]
        return np.stack([fftconvolve(x[:, c], h)[: len(x)] for c in range(x.shape[1])], axis=1)

    def apply_within(self, x: np.ndarray, fs: int, ceiling: float) -> tuple[np.ndarray, float]:
        """Filter, then turn the result down if its peak would pass `ceiling`. Returns (signal, trim in dB <= 0)."""
        y = self.apply(x, fs)
        peak = float(np.max(np.abs(y))) if y.size else 0.0
        if peak <= ceiling or peak <= 0:
            return y, 0.0
        return y * (ceiling / peak), float(20.0 * np.log10(ceiling / peak))

    def meta(self) -> dict:
        return {"band": [float(self.band[0]), float(self.band[1])], "max_boost_db": self.max_boost_db,
             "max_cut_db": self.max_cut_db, "fraction": self.fraction, "target_db": self.target_db,
             "source": self.source, "created": self.created, "label": self.label, "mic": self.mic,
             "target": self.target, "dips": self.dips}

    def arrays(self) -> dict:
        """What a capture or a correction file stores."""
        out = {"corr_f": self.f, "corr_gain_db": self.gain_db, "corr_before_db": self.before_db,
               "corr_meta": json.dumps(self.meta())}
        if self.after_db is not None:
            out["corr_after_db"] = self.after_db
        if self.shape_db is not None:
            out["corr_shape_db"] = self.shape_db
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
        if "timing" in m:
            # Made between 25 and 26 December 2026. Its curve alone would not be the correction it was.
            raise ValueError("this is a timing correction, which speakercal no longer makes or uses: design a new one")
        keys = d.files if hasattr(d, "files") else d.keys()
        after = np.asarray(d["corr_after_db"], dtype=np.float64) if "corr_after_db" in keys else None
        return Correction(
            f=np.asarray(d["corr_f"], dtype=np.float64), gain_db=np.asarray(d["corr_gain_db"], dtype=np.float64),
            before_db=np.asarray(d["corr_before_db"], dtype=np.float64), band=tuple(m["band"]),
            max_boost_db=m["max_boost_db"], max_cut_db=m["max_cut_db"], fraction=m["fraction"],
            target_db=m["target_db"], source=m.get("source", ""), created=m.get("created", ""), path=path, label=m.get("label", ""),
            after_db=after, mic=m.get("mic", ""), target=m.get("target", "flat"), dips=m.get("dips", []),
            shape_db=np.asarray(d["corr_shape_db"], dtype=np.float64) if "corr_shape_db" in keys else None,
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
                      source: str = "", label: str = "", mic: str = "", target: Target = FLAT, dips=None) -> Correction:
    """Design the correction that brings a measured response to `target` inside `band`.

    `dips` are dips no correction can fill, as dips.find_dips gives them:
    where the response sits in one, it is boosted no further than its
    surroundings need.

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
    shape = np.zeros_like(grid) if target.flat else target.shape(grid, band)
    level = float(np.median((chain_db - shape)[inb]))
    need = level - (chain_db - shape)
    for d in dips or ():
        # Never more than what is needed around the dip, and never turned into a cut.
        here = d.region & (need > 0)
        need[here] = np.minimum(need, np.maximum(level - (d.filled_db - shape), 0.0))[here]
    # Outside the band the correction of the response fades out. The target's shape is held above it
    # (held, not faded: the treble would step back up) and fades with the rest below it.
    fade = band_weight(grid, band)
    held = np.where(grid > band[1], shape, 0.0) * (1.0 - fade)
    gain = np.clip(need, -abs(max_cut_db), abs(max_boost_db)) * fade + held
    c = Correction(
        f=grid, gain_db=gain, before_db=chain_db, band=(float(band[0]), float(band[1])),
        max_boost_db=float(abs(max_boost_db)), max_cut_db=float(abs(max_cut_db)), fraction=int(fraction),
        target_db=level, source=source, created=datetime.now().strftime("%Y-%m-%d %H:%M:%S"), label=label, mic=mic,
        shape_db=None if target.flat else shape, target=target.title,
        dips=[{"hz": d.hz, "depth_db": d.depth_db, "why": d.why} for d in dips or ()],
    )
    c.after_db = predict_response_db(c, f, h)
    return c


def predict_response_db(correction: Correction, f: np.ndarray, h: np.ndarray) -> np.ndarray:
    """The smoothed response `correction` should give on a chain whose response is `h`, on the grid."""
    return smoothed_response_db(f, h, correction.fraction, applied=correction)[1]


def export_corrected_wav(correction, src: Path, dst: Path, ceiling_dbfs: float = -0.3, distortion=None,
                         volume_db: float = 0.0) -> dict:
    """Write a corrected copy of a WAV file at the file's own rate.

    `correction` is one Correction, applied to every channel, or a sequence
    with one Correction per channel (left first), so that each speaker gets
    the correction that was measured for it.

    The result is turned down just enough to keep its peaks below the
    ceiling. All channels are turned down by the same amount, so the balance
    between them is not changed. 16-bit files are written as 16-bit with
    triangular dither.

    `distortion` is a DistortionModel for each channel. It comes last, and
    after the turning down, because it holds for the level that reaches the
    speaker. `volume_db` is how much higher the volume control will be than
    when those models were measured.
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
    went = None
    if distortion is not None:
        if len(distortion) != n_ch:
            raise ValueError(f"{len(distortion)} distortion models were given for a file with {n_ch} channels")
        clean = y if y.ndim == 2 else y[:, None]
        for _ in range(4):
            done = [m.apply(clean[:, k], sr, volume_db) for k, m in enumerate(distortion)]
            z, went = np.stack([d[0] for d in done], axis=1), [d[1] for d in done]
            peak = float(np.max(np.abs(z))) if z.size else 0.0
            if peak <= ceiling:
                break
            step = 0.999 * ceiling / peak
            clean, trim_db = clean * step, trim_db + float(20.0 * np.log10(step))
        y = z if y.ndim == 2 else z[:, 0]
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
            "bits": int(out.dtype.itemsize * 8), "path": str(dst), "distortion": went}
