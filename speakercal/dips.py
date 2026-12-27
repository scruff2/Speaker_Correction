"""Dips that a correction should leave alone.

Where a reflection arrives half a period after the direct sound, the two
cancel and the response has a dip. Boosting that frequency boosts both, so
the dip stays or moves, while the speaker works harder and every other place
in the room gets a peak. A dip in the speaker's own output is another matter:
that can be filled.

A dip is a stretch of the smoothed response at least MIN_DEPTH_DB below its
surroundings within an octave. Whether it belongs to the speaker or to the
room is decided by the first of these that can tell:

1. The speaker alone, the gated response, has it or does not. It cannot tell
   at low frequencies, or for a dip narrower than 1 / gate, which it blurs.
   The gate is ended ahead of the first strong reflection.
2. Among several positions, half or more have it or do not.
3. For one position, its excess phase turns by half a cycle more across it
   than it does on either side: the sound that arrives late is then stronger
   than the direct sound. (Reverberation turns the phase everywhere, more the
   higher the frequency, so the turning on either side is taken off.)
4. For one position, it is narrower than a third of an octave: a speaker's
   own dips are wider.

What none of them can tell: a wide dip at a low frequency, measured at one
position, such as the lowest dip of a reflection off the floor or the wall
behind. It is corrected as if it were the speaker's. Average several
positions, or lower the largest boost.

"Left alone" means boosted no more than its surroundings need.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.fft import irfft, rfft
from scipy.ndimage import maximum_filter1d, minimum_filter1d

from .correct import GRID_PER_OCTAVE

MIN_DEPTH_DB = 3.0
SPAN_OCTAVES = 1.0  # a dip wider than this is part of the speaker's tone
NARROW_OCTAVES = 1.0 / 3.0
HALF_TURN = np.pi
REFLECTION_DB, REFLECTION_RISE_DB = -16.0, 6.0


@dataclass
class Dip:
    hz: float
    depth_db: float
    lo: float  # where it is half as deep
    hi: float
    why: str = ""  # why it is left alone; empty: it is the speaker's, or nothing says otherwise
    region: np.ndarray = field(default=None, repr=False)  # on the grid
    filled_db: np.ndarray = field(default=None, repr=False)  # the response with its dips filled to their surroundings


def fill(db: np.ndarray) -> np.ndarray:
    """The response with every dip narrower than SPAN_OCTAVES filled up to the lower of its two shoulders."""
    ok = np.isfinite(db)
    n = 2 * int(round(SPAN_OCTAVES * GRID_PER_OCTAVE / 2)) + 1
    v = np.where(ok, db, -1e9)
    top = maximum_filter1d(v, n, mode="nearest")
    out = minimum_filter1d(np.where(top > -1e8, top, 1e9), n, mode="nearest")
    return np.where(ok, np.maximum(out, v), np.nan)


def excess_phase(f: np.ndarray, h: np.ndarray, fs: int, lead_s: float = 0.002) -> np.ndarray:
    """The response's phase beyond what its magnitude alone calls for, unwrapped, in radians.

    `h` is on the uniform grid of a real FFT and starts `lead_s` before the direct sound.
    """
    n = 2 * (len(f) - 1)
    mag = np.log(np.maximum(np.abs(h), 1e-6 * np.max(np.abs(h))))
    cep = irfft(mag, n)
    fold = np.zeros(n)
    fold[0] = fold[n // 2] = 1.0
    fold[1 : n // 2] = 2.0
    least = np.imag(rfft(cep * fold))
    return np.unwrap(np.angle(h * np.exp(1j * (2 * np.pi * f * lead_s - least))))


def find_dips(grid: np.ndarray, db: np.ndarray, band: tuple[float, float]) -> list[Dip]:
    """Every dip whose deepest point lies in the band."""
    filled = fill(db)
    depth = np.nan_to_num(filled - db)
    out, k = [], 0
    while k < len(grid):
        if depth[k] <= 0.05:
            k += 1
            continue
        end = k
        while end < len(grid) and depth[end] > 0.05:
            end += 1
        i = k + int(np.argmax(depth[k:end]))
        if depth[i] >= MIN_DEPTH_DB and band[0] <= grid[i] <= band[1]:
            a, b = i, i
            while a > k and depth[a - 1] >= 0.5 * depth[i]:
                a -= 1
            while b < end - 1 and depth[b + 1] >= 0.5 * depth[i]:
                b += 1
            region = np.zeros(len(grid), dtype=bool)
            region[k:end] = True
            out.append(Dip(float(grid[i]), float(depth[i]), float(grid[a]), float(grid[b]), region=region, filled_db=filled))
        k = end
    return out


def _extra_turn(f: np.ndarray, turn: np.ndarray, d: Dip) -> float:
    """How much more the excess phase turns across a dip than over the half octave on either side of it."""
    a, lo, hi, b = np.interp([d.lo / 2**0.5, d.lo, d.hi, d.hi * 2**0.5], f, turn)
    beside = (lo - a + b - hi) / (d.lo - d.lo / 2**0.5 + d.hi * 2**0.5 - d.hi)
    return float(hi - lo - beside * (d.hi - d.lo))


def judge(dips: list[Dip], grid: np.ndarray, f=None, h=None, fs: int = 48000, gated_db=None, gate_ms: float = np.inf,
          spots_db=()) -> list[Dip]:
    """Set `why` on each dip, and return those to leave alone.

    `f`, `h`: the response of one position, for its phase. `gated_db`: the
    speaker alone on the grid, NaN where the gate cannot tell; a gate of
    `gate_ms` cannot show a dip narrower than 1 / gate either. `spots_db`:
    the smoothed response at each position, when `dips` are of their average.
    """
    turn = excess_phase(f, h, fs) if h is not None else None
    own = None if gated_db is None else np.nan_to_num(fill(gated_db) - gated_db, nan=np.nan)
    spots = [fill(s) - s for s in spots_db]
    for d in dips:
        half = (grid >= d.lo) & (grid <= d.hi)
        judged = own is not None and np.all(np.isfinite(own[half])) and d.hi - d.lo > 1000.0 / gate_ms
        if judged:
            if np.max(own[half]) < 0.5 * d.depth_db:
                d.why = "the speaker alone does not have it"
        elif spots:
            if 2 * sum(np.max(s[half]) >= 0.5 * MIN_DEPTH_DB for s in spots) < len(spots):
                d.why = "most positions do not have it"
        elif turn is not None and abs(_extra_turn(f, turn, d)) > HALF_TURN:
            d.why = "the late sound is stronger than the direct sound"
        elif np.log2(d.hi / d.lo) < NARROW_OCTAVES:
            d.why = "too narrow to be the speaker's"
    return [d for d in dips if d.why]


def first_reflection_ms(t_ms: np.ndarray, etc_db: np.ndarray, up_to: float) -> float | None:
    """When the first strong reflection peaks: within REFLECTION_DB of the direct sound, and REFLECTION_RISE_DB above
    the quietest moment since. `etc_db` is the envelope with the direct sound's peak at 0 dB and 0 ms."""
    sel = (t_ms >= 0.0) & (t_ms <= up_to)
    t, e = t_ms[sel], etc_db[sel]
    if len(t) < 3:
        return None
    k = max(1, int(round(0.1 / (t[1] - t[0]))))  # the envelope's level over 0.1 ms, so that a single null does not count
    e = 10.0 * np.log10(np.convolve(10.0 ** (e / 10.0), np.ones(k) / k, mode="same"))
    lowest = np.minimum.accumulate(e)
    hit = np.nonzero((t > 0.8) & (e > REFLECTION_DB) & (e > lowest + REFLECTION_RISE_DB))[0]
    if not len(hit):
        return None
    i = int(hit[0])
    while i + 1 < len(e) and e[i + 1] > e[i]:
        i += 1
    return float(t[i])


def speaker_alone(rep) -> tuple[np.ndarray, float]:
    """The gated response of a sweep and the gate used, ended ahead of the first strong reflection if that is sooner."""
    from .sweep import gated_response_db

    at = first_reflection_ms(rep.t_ms, rep.etc_db, rep.gate_ms)
    if at is None:
        return rep.gated_db, rep.gate_ms
    gate = max(0.7, at - 0.2)
    db, _ = gated_response_db(rep.ir_full, rep.i0, rep.fs, gate)
    return np.where(np.isfinite(rep.room_db), db, np.nan), gate


def of_sweep(rep, band: tuple[float, float], fraction: int = 6) -> list[Dip]:
    """The dips of a sweep that a correction should leave alone."""
    from .correct import smoothed_response_db

    grid, db = smoothed_response_db(rep.f, rep.h_room, fraction)
    return judge(find_dips(grid, db, band), grid, rep.f, rep.h_room, rep.fs, *speaker_alone(rep))
