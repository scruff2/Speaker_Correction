"""Measurements side by side, and exchange of measurements with REW (Room EQ Wizard).

A trace is a level against frequency, from one of our sweeps or from a text
file. REW, and most other measurement programs, read and write the same plain
text: one line per frequency with the frequency in Hz, the level in dB and,
optionally, the phase in degrees. Lines that do not start with a number are
comments. That makes an independent check possible: export a sweep, open it in
REW, and lay REW's curve over ours.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from .correct import log_grid, smooth_fractional_octave
from .mic_cal import mic_title
from .spl import SplScale
from .sweep import SweepReport, load_sweep_capture

PRE_S, POST_S = 0.1, 1.2  # of the exported impulse response, before and after the direct sound
TEXT_STEP_HZ = 2.5
TEXT_LEVEL_DB = 75.0  # exported curves have this mean level between 200 and 8000 Hz
SMOOTHING = (("1/3 octave", 3), ("1/6 octave", 6), ("1/12 octave", 12), ("1/24 octave", 24), ("none", 0))
_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"


@dataclass
class Trace:
    name: str
    f: np.ndarray  # rising, Hz
    db: np.ndarray  # as measured, unsmoothed unless the file it came from was smoothed
    about: str = ""
    report: SweepReport | None = field(default=None, repr=False)  # for a sweep of ours
    path: str = ""

    def curve(self, fraction: int = 6) -> tuple[np.ndarray, np.ndarray]:
        """Level on the log grid, smoothed over 1/fraction octave (0: not smoothed); NaN outside what was measured."""
        g = log_grid()
        if fraction:
            v = 10.0 * np.log10(np.maximum(smooth_fractional_octave(self.f, 10.0 ** (self.db / 10.0), g, fraction), 1e-30))
        else:
            v = np.interp(np.log(g), np.log(np.maximum(self.f, 1e-3)), self.db)
        lo, hi = float(self.f[0]), float(self.f[-1])
        if self.report is not None:
            lo, hi = self.report.spec.f1 * 1.2, self.report.spec.f2 / 1.05
        return g, np.where((g >= lo * 0.999) & (g <= hi * 1.001), v, np.nan)


def read_curve(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Frequencies and levels from a text file in the form REW and others use. Raises ValueError if there are none."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as err:
        raise ValueError(f"{path.name} cannot be read: {err}") from err
    f, db = [], []
    for line in text.splitlines():
        line = line.strip()
        if ("\t" in line or ";" in line) and re.search(r"\d,\d", line):
            line = re.sub(r"(?<=\d),(?=\d)", ".", line)  # a decimal comma, with another separator between the columns
        m = re.match(rf"({_NUM})[\s,;]+({_NUM})(?=$|[\s,;])", line)
        if m:
            f.append(float(m.group(1)))
            db.append(float(m.group(2)))
    f, db = np.asarray(f), np.asarray(db)
    keep = f > 0
    f, db = f[keep], db[keep]
    if len(f) < 2:
        raise ValueError(f"{path.name} holds no frequency and level pairs")
    if np.any(np.diff(f) <= 0):
        raise ValueError(f"{path.name}: its frequencies are not in rising order")
    if not np.all(np.isfinite(db)) or np.max(np.abs(db)) > 400.0:
        raise ValueError(f"{path.name}: its second column does not look like levels in dB")
    return f, db


def trace_of(rep: SweepReport, name: str = "") -> Trace:
    keep = (rep.f >= 10.0) & (rep.f <= 0.5 * rep.fs)
    info = rep.info
    about = ", ".join(v for v in (info.get("channel", ""), info.get("out_device", ""), mic_title(info) or "no mic calibration") if v)
    path = str(info.get("loaded_from") or info.get("saved_to") or "")
    return Trace(name or (Path(path).stem if path else "sweep on screen"), rep.f[keep],
                 20.0 * np.log10(np.maximum(np.abs(rep.h_room[keep]), 1e-15)), about, rep, path)


def load_trace(path: Path) -> Trace:
    """A sweep capture of ours, or a text file from REW or another program."""
    path = Path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as d:
            if "sweep_spec" not in d.files:
                raise ValueError(f"{path.name} is not a sweep")
        try:
            return trace_of(load_sweep_capture(path))
        except ValueError as err:
            raise ValueError(f"{path.name}: {err}") from err
    f, db = read_curve(path)
    if len(f) < 10:
        raise ValueError(f"{path.name} holds only {len(f)} points, too few for a measurement")
    return Trace(path.stem, f, db, "text file", path=str(path))


def level_in(g: np.ndarray, db: np.ndarray, band: tuple[float, float]) -> float:
    v = db[(g >= band[0]) & (g <= band[1])]
    v = v[np.isfinite(v)]
    return float(np.mean(v)) if len(v) else 0.0


def difference(a: Trace, b: Trace, band: tuple[float, float], fraction: int = 6, align: bool = True):
    """a minus b on the log grid, and its rms over the band. With `align`, a difference in level alone counts as none."""
    g, x = a.curve(fraction)
    d = x - b.curve(fraction)[1]
    if align:
        d = d - level_in(g, d, band)
    v = d[(g >= band[0]) & (g <= band[1])]
    v = v[np.isfinite(v)]
    return g, d, float(np.sqrt(np.mean(v**2))) if len(v) else float("nan")


def export_for_rew(rep: SweepReport, folder: Path, name: str) -> dict:
    """Write a sweep as a text curve and an impulse response, both of which REW opens. Returns the paths and the scale."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    fs = rep.fs
    pre, n = int(PRE_S * fs), int((PRE_S + POST_S) * fs)
    ir = np.roll(rep.ir_full, pre - rep.i0)[:n]
    peak = float(np.max(np.abs(ir)))
    scale = min(1.0, 0.9 / peak) if peak > 0 else 1.0
    wav = folder / f"{name}.wav"
    wavfile.write(str(wav), fs, (ir * scale).astype(np.float32))

    # The curve, its phase counted from the direct sound. In a room it changes every 6 Hz or so (170 ms
    # of sound), so the points are a fixed step apart: so many per octave would miss detail in the treble.
    lo, hi = rep.spec.f1 * 1.2, min(rep.spec.f2 / 1.05, 0.45 * fs)
    f = np.arange(lo, hi, TEXT_STEP_HZ)
    turn = np.exp(2j * np.pi * rep.f * int(0.002 * fs) / fs)  # h_room starts 2 ms ahead of the direct sound
    h = rep.h_room * turn
    h = np.interp(f, rep.f, h.real) + 1j * np.interp(f, rep.f, h.imag)
    db = 20.0 * np.log10(np.maximum(np.abs(h), 1e-15))
    spl = SplScale.from_info(rep.info)
    if spl is not None:
        # As REW shows a sweep: the level it had at the microphone.
        db += rep.spec.level_dbfs - 10.0 * np.log10(2.0) + spl.offset_db
        level = "Level: dB SPL at the microphone during the sweep, " + ("measured scale" if spl.measured else "approximate scale")
    else:
        db += TEXT_LEVEL_DB - level_in(*Trace(name, f, db).curve(0), (200.0, 8000.0))  # every octave counting the same
        level = f"The level is not absolute: the mean from 200 to 8000 Hz is set to {TEXT_LEVEL_DB:.0f} dB"
    lines = [f"* {name}, exported by speakercal {datetime.now():%Y-%m-%d %H:%M}",
             f"* Response with the room, first 170 ms after the direct sound, no smoothing. {trace_of(rep).about}",
             f"* {level}",
             "* Freq(Hz) SPL(dB) Phase(degrees)"]
    lines += [f"{a:.4f} {b:.3f} {c:.2f}" for a, b, c in zip(f, db, np.degrees(np.angle(h)))]
    txt = folder / f"{name}.txt"
    txt.write_text("\n".join(lines) + "\n", encoding="ascii", errors="replace")
    return {"text": txt, "wav": wav, "scale_db": float(20.0 * np.log10(scale))}
