"""Real loudness: what a microphone's digital level stands for in dB SPL.

A UMIK's calibration file carries a sensitivity, "Sens Factor". REW's author
defines it as the rms level in dBFS (a full-scale sine being -3.01) that the
microphone gives at 94 dB SPL *with its volume in Windows at maximum*. So

    dB SPL = dBFS + 94 - Sens Factor + (gain at maximum - gain at the setting in use)

The last term is the uncertain one. Windows gives both gains in dB, but REW's
author also says that newer UMIK-1s do not follow the setting the way older
ones do. So there are two kinds of scale here:

* measured: the loudness check plays a steady noise and reads it at the
  setting in use and at maximum. The difference is the term itself. It holds
  for that setting and stream mode, and is remembered.
* from the setting: what Windows says. Shown with "about".

A scale by which a quiet room would be quieter than the microphone's own noise
is wrong, and is not used.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.signal import bilinear_zpk, zpk2sos

from .mic_volume import MicVolume, read_or_none

REFERENCE_DB = 94.0
UNITY_GAIN_DB = 24.0  # a UMIK-1's gain at maximum over no gain at all, by REW's author (2024)
LEAST_ROOM_SPL = 12.0  # 200 Hz to 8 kHz. The quietest rooms, and the microphone's own noise, read above this
SAME_SETTING_DB = 0.3
INFO_KEY = "spl"


@dataclass
class SplScale:
    offset_db: float  # dB SPL = dBFS (rms) + this
    measured: bool
    level_db: float | None = None  # the setting it holds for
    mode: str = ""  # "exclusive" or "shared"
    created: str = ""

    def text(self, dbfs: float, unit: str = "dB SPL") -> str:
        v = dbfs + self.offset_db
        return f"{'' if self.measured else 'about '}{v:.0f} {unit}" if np.isfinite(v) else "--"

    def to_info(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_info(info: dict | None) -> "SplScale | None":
        d = (info or {}).get(INFO_KEY)
        return SplScale(**d) if d else None


def from_setting(sens_db: float | None, volume: MicVolume | None, exclusive: bool) -> SplScale | None:
    """The scale by what Windows says the microphone's gain is. None if that is not known."""
    if sens_db is None or volume is None or volume.muted:
        return None
    if exclusive and not volume.hardware:
        below = UNITY_GAIN_DB  # the setting is Windows' own arithmetic, which exclusive mode bypasses
    else:
        below = volume.max_db - volume.level_db
    return SplScale(REFERENCE_DB - sens_db + below, False, volume.level_db, "exclusive" if exclusive else "shared")


def from_check(sens_db: float, at_setting_dbfs: float, at_max_dbfs: float, volume: MicVolume, exclusive: bool,
               created: str = "") -> SplScale:
    """The scale from one steady sound read at the setting in use and at maximum."""
    rise = at_max_dbfs - at_setting_dbfs
    if volume.max_db - volume.level_db > 2.0 and rise < 1.0:
        raise ValueError("turning up the microphone in Windows changed nothing in this mode, so its gain cannot be found this way")
    if rise < -1.0:
        raise ValueError("the sound got quieter while it was measured: keep it steady and try again")
    return SplScale(REFERENCE_DB - sens_db + rise, True, volume.level_db, "exclusive" if exclusive else "shared", created)


def plausible(scale: SplScale, room_dbfs: float) -> bool:
    """Whether a quiet room's level (200 Hz to 8 kHz, rms) comes out as something a microphone could have heard."""
    return not np.isfinite(room_dbfs) or room_dbfs + scale.offset_db >= LEAST_ROOM_SPL


def choose(sens_db: float | None, volume: MicVolume | None, exclusive: bool, remembered: dict | None) -> SplScale | None:
    """The remembered check if it was made at this setting and in this mode, else the scale by the setting."""
    if volume is None:
        return None
    if remembered:
        s = SplScale(**remembered)
        if s.mode == ("exclusive" if exclusive else "shared") and abs(s.level_db - volume.level_db) <= SAME_SETTING_DB:
            return s
    return from_setting(sens_db, volume, exclusive)


def for_device(name: str, sens_db: float | None, exclusive: bool, settings: dict) -> SplScale | None:
    """The scale for a recording device as it is set now. None for one whose sensitivity is not known.

    A calibration file made for another microphone may be chosen by hand, so the name has to fit too.
    """
    if sens_db is None or "umik" not in name.lower():
        return None
    return choose(sens_db, read_or_none(name), exclusive, settings.get("loudness", {}).get(name))


def a_weighting(fs: int) -> np.ndarray:
    """The A curve (IEC 61672), 0 dB at 1 kHz, as filter sections."""
    p1, p2, p3, p4 = (2.0 * np.pi * v for v in (20.598997, 107.65265, 737.86223, 12194.217))
    z, p, k = bilinear_zpk([0.0] * 4, [-p1, -p1, -p2, -p3, -p4, -p4], p4**2, fs)
    w = np.exp(1j * 2.0 * np.pi * 1000.0 / fs)
    k = k / abs(k * np.prod(w - z) / np.prod(w - p))
    return zpk2sos(z, p, k)
