"""Microphone calibration: take the microphone's own response out of a recording.

A measurement microphone comes with a calibration file: its measured response
in dB against frequency, for that one unit. A measured speaker response is the
speaker's times the microphone's, so the file's curve is divided out. Here
that is done once, on the recording, before anything is analysed: every figure
and curve that follows (response, flatness, distortion, residual, a correction
designed from the run) is then in terms of the sound and not of the microphone.

File format, as miniDSP writes it for the UMIK-1 and as REW reads it: text
lines of frequency in Hz and level in dB, separated by tabs, spaces or commas;
a third column, phase, is accepted and ignored. Lines that do not start with a
number are headers. The first may carry `Sens Factor =0.871dB, SERNO: 7226051`.

Two files come with a UMIK-1. The plain one is for the microphone pointed at
the speaker (0 degrees). The `_90deg` one is for the microphone pointed at the
ceiling, sound arriving from the side. They differ only in the treble: by 2 dB
at 8 kHz and 6 dB at 20 kHz for the unit this was written with.

Only magnitude is given, so the phase that goes with it is taken to be minimum
phase, which is what a microphone capsule's response very nearly is. The
filter that removes it is then minimum phase too: no pre-ringing, no delay,
and the timing of the recording is not disturbed.

The sensitivity figure is read and kept but not used: levels here are relative
to digital full scale, not sound pressure.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

from .correct import minimum_phase_fir

MIC_DIR = Path(__file__).resolve().parent.parent / "Microphone"  # where calibration files are looked for
INFO_KEY = "mic_cal"  # a run's info carries its calibration under this key
_NUMBER = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$")


@dataclass
class MicCalibration:
    f: np.ndarray  # Hz, rising
    db: np.ndarray  # the microphone's response at those frequencies
    sens_db: float | None = None  # the header's sensitivity factor, if it has one
    serial: str = ""
    note: str = ""  # the rest of the header
    path: str = ""

    @property
    def name(self) -> str:
        return Path(self.path).name if self.path else "calibration"

    @property
    def angle(self) -> int:
        """0 for a file made for the microphone pointed at the source, 90 for one made for sound from the side."""
        text = f"{self.name} {self.note}".lower()
        return 90 if re.search(r"90[\s_-]*deg", text) else 0

    @property
    def title(self) -> str:
        return f"{self.name}  ({self.angle} deg)"

    def response_db(self, freqs) -> np.ndarray:
        """The microphone's response at any frequencies. Beyond the ends of the file the end values are held."""
        fr = np.maximum(np.asarray(freqs, dtype=np.float64), 1e-3)
        return np.interp(np.log(fr), np.log(self.f), self.db)

    def inverse_fir(self, fs: int) -> np.ndarray:
        """The minimum-phase filter that undoes the microphone's response at sample rate fs."""
        lo, hi = float(self.f[0]), min(float(self.f[-1]), 0.5 * fs)
        grid = np.geomspace(lo, hi, int(np.ceil(np.log2(hi / lo) * 96)) + 1)
        return minimum_phase_fir(grid, -self.response_db(grid), fs, hold_ends=True)

    def remove_from(self, rec: np.ndarray, fs: int) -> np.ndarray:
        """The recording as a microphone with a flat response would have made it. Same length."""
        rec = np.asarray(rec, dtype=np.float64)
        return fftconvolve(rec, self.inverse_fir(fs))[: len(rec)]

    def to_info(self) -> dict:
        """What a run's info, and so its capture file, keeps: enough to apply it again without the file."""
        return {"name": self.name, "angle": self.angle, "serial": self.serial, "sens_db": self.sens_db, "note": self.note,
                "path": self.path, "f": [round(float(v), 4) for v in self.f], "db": [round(float(v), 4) for v in self.db]}

    @staticmethod
    def from_info(info: dict | None) -> "MicCalibration | None":
        d = (info or {}).get(INFO_KEY)
        if not d or not d.get("f"):
            return None
        return MicCalibration(np.asarray(d["f"], dtype=np.float64), np.asarray(d["db"], dtype=np.float64),
                              d.get("sens_db"), d.get("serial", ""), d.get("note", ""), d.get("path", "") or d.get("name", ""))


def mic_title(info: dict | None) -> str:
    """How a run's microphone calibration is shown: the file and its angle, or that there was none."""
    d = (info or {}).get(INFO_KEY)
    if not d or not d.get("f"):
        return ""
    return f"{d.get('name', 'calibration')} ({d.get('angle', 0)} deg)"


def load_calibration(path: Path) -> MicCalibration:
    """Read a calibration file. Raises ValueError if it does not hold a usable curve."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as err:
        raise ValueError(f"{path.name} cannot be read: {err}") from err
    header, f, db = [], [], []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [p for p in re.split(r"[\s,;]+", line) if p]
        if len(parts) >= 2 and _NUMBER.match(parts[0]) and _NUMBER.match(parts[1]):
            f.append(float(parts[0]))
            db.append(float(parts[1]))
        elif not f:  # header lines come before the data
            header.append(line.strip('"*; '))
    f, db = np.asarray(f), np.asarray(db)
    if len(f) < 10:
        raise ValueError(f"{path.name} is not a calibration file: it holds {len(f)} frequency and level pairs")
    if np.any(f <= 0) or np.any(np.diff(f) <= 0):
        raise ValueError(f"{path.name} is not a calibration file: its frequencies are not positive and rising")
    if np.max(np.abs(db)) > 40.0:
        raise ValueError(f"{path.name} is not a calibration file: its levels reach {np.max(np.abs(db)):.0f} dB")
    joined = " | ".join(header)
    sens = re.search(r"sens\s*factor\s*=\s*([-+]?\d+\.?\d*)\s*dB", joined, re.IGNORECASE)
    serial = re.search(r"SERNO\s*:\s*([A-Za-z0-9-]+)", joined, re.IGNORECASE)
    note = " | ".join(h for h in header if not re.search(r"sens\s*factor", h, re.IGNORECASE))
    return MicCalibration(f, db, float(sens.group(1)) if sens else None, serial.group(1) if serial else "", note, str(path))


def find_calibrations(folder: Path | None = None) -> list[MicCalibration]:
    """Every calibration file under a folder: 0-degree files first, then by name. Other files are skipped."""
    folder = MIC_DIR if folder is None else Path(folder)
    out = []
    if folder.is_dir():
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.suffix.lower() in (".txt", ".cal", ".csv", ".frd"):
                try:
                    out.append(load_calibration(p))
                except ValueError:
                    continue
    return sorted(out, key=lambda c: (c.angle, c.name.lower()))


def default_for_device(device_name: str, cals: list[MicCalibration]) -> MicCalibration | None:
    """The calibration to start with for an input device: a UMIK's 0-degree file, and none for any other microphone.

    A calibration belongs to one microphone. Applying it to another would put
    an error in rather than take one out, so it is offered only where the
    device's name says it is the measurement microphone.
    """
    if "umik" not in device_name.lower():
        return None
    return next((c for c in cals if c.angle == 0), cals[0] if cals else None)


def choose(spec: str, device_name: str, folder: Path | None = None) -> MicCalibration | None:
    """The calibration a command-line run uses: "auto", "none", "90" (the 90-degree file), or a file's path."""
    word = (spec or "auto").strip()
    if word.lower() == "none":
        return None
    cals = find_calibrations(folder)
    if word.lower() == "auto":
        return default_for_device(device_name, cals)
    if word in ("0", "90"):
        found = next((c for c in cals if c.angle == int(word)), None)
        if found is None:
            raise ValueError(f"no {word}-degree calibration file was found under {MIC_DIR if folder is None else folder}")
        return found
    return load_calibration(Path(word))
