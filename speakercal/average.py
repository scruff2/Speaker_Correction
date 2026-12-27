"""One correction from sweeps at several microphone positions.

A sweep at one position holds dips and peaks that belong to that spot: a
reflection cancels a frequency here and not half a metre away. A correction
designed from it "corrects" them everywhere. Averaging the response over
several positions leaves what they have in common, which is the speaker and
the room's broad effect.

* Each spot is first brought to the same level, its mean over the band in dB,
  so that a nearer spot, or one measured at a higher volume, does not count
  for more.
* What is averaged is the power at each frequency. The phase is not used: it
  differs from spot to spot by the distance, and a correction does not use it.
* The fair test of the result is a spot it was not designed from. Each spot is
  left out in turn, a correction is designed from the others, and its effect
  is predicted at the spot left out.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .correct import Correction, design_correction, predict_response_db, smoothed_response_db
from .dips import find_dips, judge, speaker_alone
from .mic_cal import mic_title
from .sweep import SweepReport, load_sweep_capture
from .target import FLAT, Target

SAME_SPOT_DB = 0.5  # spots that differ by less than this were probably one position


@dataclass
class Spot:
    name: str  # the capture's name without its extension
    f: np.ndarray
    h: np.ndarray  # response with the room, as measured
    db: np.ndarray  # smoothed, on the log grid, brought to the common level (mean 0 dB over the band)
    level_db: float  # the level that was taken off
    before: float = float("nan")  # unevenness in the band against the target, dB rms
    after: float = float("nan")  # the same with the averaged correction
    fair: float = float("nan")  # the same with a correction designed from the other spots


@dataclass
class Average:
    spots: list
    f: np.ndarray
    h: np.ndarray  # square root of the averaged power
    grid: np.ndarray
    db: np.ndarray  # the average, smoothed, on the log grid
    spread_db: float  # how far the spots are from their average, dB rms over the band
    correction: Correction

    @property
    def before(self) -> float:
        return float(np.mean([s.before for s in self.spots]))

    @property
    def after(self) -> float:
        return float(np.mean([s.after for s in self.spots]))

    @property
    def fair(self) -> float:
        return float(np.mean([s.fair for s in self.spots]))

    def warnings(self) -> list[str]:
        out = []
        if self.spread_db < SAME_SPOT_DB:
            out.append(f"the sweeps differ by only {self.spread_db:.1f} dB: were they all made at one position?")
        if self.fair >= self.before:
            out.append("at a spot it was not designed from, this correction would not make the response more even")
        return out


def _agree(reports: list[SweepReport], what: str, values: list[str], why: str = "") -> None:
    if len(set(values)) > 1:
        seen = ", ".join(sorted({v or "not recorded" for v in values}))
        raise ValueError(f"the sweeps cannot be averaged: {what} differs ({seen}){why}")


def check_alike(reports: list[SweepReport]) -> None:
    """Raise ValueError unless the sweeps differ in microphone position only, as far as they record it."""
    info = [r.info for r in reports]
    if any(i.get("played_correction") for i in info):
        raise ValueError("a sweep that was played through a correction shows the corrected sound: average plain sweeps only")
    _agree(reports, "the channel", [i.get("channel", "") for i in info])
    _agree(reports, "the output device", [i.get("out_device", "") for i in info])
    _agree(reports, "the microphone", [i.get("in_device", "") for i in info])
    _agree(reports, "the microphone calibration", [mic_title(i) for i in info])
    _agree(reports, "the output mode", [i.get("out_mode", "") for i in info],
           ". Shared mode goes through Equalizer APO and exclusive mode does not")


def _dips(spots: list[Spot], gated: list, gate_ms: float, band, fraction: int) -> list:
    """The dips of an average that belong to the room."""
    grid, db = smoothed_response_db(spots[0].f, _mean_power(spots), fraction)
    alone = 10.0 * np.log10(np.mean([10.0 ** (g / 10.0) for g in gated], axis=0))
    return judge(find_dips(grid, db, band), grid, gated_db=alone, gate_ms=gate_ms, spots_db=[s.db for s in spots])


def _mean_power(spots: list[Spot]) -> np.ndarray:
    return np.sqrt(np.mean([np.abs(s.h) ** 2 * 10.0 ** (-s.level_db / 10.0) for s in spots], axis=0))


def average_reports(reports: list[SweepReport], names: list[str], band: tuple[float, float] = (200.0, 8000.0),
                    max_boost_db: float = 6.0, max_cut_db: float = 24.0, fraction: int = 6, label: str = "",
                    target: Target = FLAT, leave_dips: bool = False) -> Average:
    """Average the responses with the room, and design one correction from the result."""
    if len(reports) < 2:
        raise ValueError("averaging needs at least two sweeps")
    if band[1] <= band[0]:
        raise ValueError("the band's high limit must be above its low limit")
    check_alike(reports)
    f = reports[0].f
    spots = []
    for r, name in zip(reports, names):
        h = r.h_room
        if len(r.f) != len(f) or not np.allclose(r.f, f):
            h = np.interp(f, r.f, np.abs(h))
        grid, db = smoothed_response_db(f, h, fraction)
        inb = (grid >= band[0]) & (grid <= band[1])
        level = float(np.mean(db[inb]))
        spots.append(Spot(name, f, h, db - level, level))
    about = dict(band=band, max_boost_db=max_boost_db, max_cut_db=max_cut_db, fraction=fraction, target=target)
    h = _mean_power(spots)
    direct = [speaker_alone(r) for r in reports] if leave_dips else []
    gate = max((g for _, g in direct), default=np.inf)
    alone = [db - s.level_db for (db, _), s in zip(direct, spots)]

    def dips(keep):
        return _dips([spots[k] for k in keep], [alone[k] for k in keep], gate, band, fraction) if leave_dips else None

    every = range(len(spots))
    source = f"the average of {len(spots)} sweeps: " + ", ".join(s.name.removeprefix("sweep_") for s in spots)
    c = design_correction(f, h, source=source, label=label or reports[0].info.get("channel", ""),
                          mic=mic_title(reports[0].info), dips=dips(every), **about)
    for k, s in enumerate(spots):
        rest = [i for i in every if i != k]
        other = design_correction(f, _mean_power([spots[i] for i in rest]), dips=dips(rest), **about)
        s.before = c.unevenness(s.db)
        s.after = c.unevenness(predict_response_db(c, f, s.h))
        s.fair = c.unevenness(predict_response_db(other, f, s.h))
    db = c.before_db
    spread = float(np.sqrt(np.mean([(s.db[inb] - db[inb] + np.mean(db[inb])) ** 2 for s in spots])))
    return Average(spots, f, h, grid, db, spread, c)


def average_captures(paths: list[Path], band: tuple[float, float] = (200.0, 8000.0), progress=None, **about) -> Average:
    """Load sweep captures and average them. A sweep that cannot be used stops it, and is named."""
    paths = [Path(p) for p in paths]
    if len({p.resolve() for p in paths}) < len(paths):
        raise ValueError("the same sweep was given twice")
    if len(paths) < 2:
        raise ValueError("averaging needs at least two sweeps")
    reports = []
    for k, p in enumerate(paths):
        if progress:
            progress(f"Analysing {p.name}, {k + 1} of {len(paths)} ...")
        try:
            with np.load(p, allow_pickle=False) as d:
                if "sweep_spec" not in d.files:
                    raise ValueError("not a sweep")
            reports.append(load_sweep_capture(p, band=band))
        except (ValueError, OSError) as err:
            raise ValueError(f"{p.name}: {err}") from err
    return average_reports(reports, [p.stem for p in paths], band, **about)
