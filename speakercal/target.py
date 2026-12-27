"""What a correction aims for: flat, a steady slope, or a curve from a file.

A speaker that measures flat at the seat usually sounds bright: in a room the
treble reaches the listener mostly directly and the bass with the room's help,
and recordings are made with that in mind. A target that falls gently towards
the treble is the usual choice; how much is a matter of taste.

Only the shape counts, not its level. Above the band the target's value at the
band's edge is held, so that the treble there does not step back up. Below the
band the correction fades to nothing: the deep bass is not raised.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAX_SLOPE = 3.0  # dB per octave
PIVOT_HZ = 1000.0


@dataclass(frozen=True)
class Target:
    slope: float = 0.0  # dB per octave: -1 means each octave higher is 1 dB quieter
    f: tuple = ()  # a curve from a file, added to the slope
    db: tuple = ()
    name: str = ""

    def __post_init__(self):
        if abs(self.slope) > MAX_SLOPE:
            raise ValueError(f"the target's slope must be within {MAX_SLOPE:.0f} dB per octave")

    @property
    def flat(self) -> bool:
        return self.slope == 0.0 and not self.f

    @property
    def title(self) -> str:
        parts = ([f"{self.slope:+.1f} dB per octave"] if self.slope else []) + ([self.name or "curve from a file"] if self.f else [])
        return " and ".join(parts) or "flat"

    def shape(self, grid: np.ndarray, band: tuple[float, float]) -> np.ndarray:
        """The target on the grid in dB, 0 at the pivot; beyond the band its value at the band's edge."""
        at = np.clip(np.asarray(grid, dtype=np.float64), band[0], band[1])
        out = self.slope * np.log2(at / PIVOT_HZ)
        if self.f:
            curve = np.interp(np.log(at), np.log(self.f), self.db)
            out = out + curve - np.interp(np.log(PIVOT_HZ), np.log(self.f), self.db)
        return out

    @staticmethod
    def from_file(path: Path, slope: float = 0.0) -> "Target":
        """A text file with a frequency and a level in dB on each line, two or more lines."""
        from .compare import read_curve

        f, db = read_curve(path)
        return Target(slope, tuple(float(v) for v in f), tuple(float(v) for v in db), Path(path).stem)


FLAT = Target()
