"""Where the reflections come from: directions worked out from sweeps at several known places around the seat.

A reflection behaves like a second, mirrored speaker behind the surface that
makes it. How much later than the direct sound it arrives differs from place
to place, and those differences give the direction to the mirrored speaker.
How far away it is follows from the delay and the distance to the real one.
The surface lies half way between the two, and the sound bounces where the
line from the mirrored speaker to the seat goes through it. That is where a
panel would act.

Coordinates are in metres from the middle of the listener's head at the first
place: x to the right, y towards the speakers, z up.

What this rests on
------------------
* Only delays after the direct sound are used, so no clock and no absolute
  time comes in. The speaker's position has to be known from a tape measure.
* With thousands of directions to choose from, chance alone lines up some
  peaks. The same search is therefore also made on decoys, the same
  recordings shifted against each other so that no real reflection can line
  up. What does not stand out from the decoys is not reported.
* A tall speaker is heard from the part of it that is nearest: at ear height,
  directly and by way of the walls. Its reflections in the floor and the
  ceiling are drawn out along its length and cannot be placed (simulated:
  0 of 20 found, some wrong). For a tall speaker they are not reported.
* Trust what both speakers agree on. In 84 simulated rooms, with 2 to 4 cm of
  error in placing the microphone and in the tape measure, all 124 surfaces
  that both put at the same distance were real and within 25 cm of where they
  should be. Of those seen from one speaker only, 107 of 131 were.
* A bounce off two surfaces gives a mirrored speaker too, but the surface
  worked out from it is not a real one. It mostly comes out at a slant, or
  later than the wall's own reflection, and is reported without a surface.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.optimize import least_squares
from scipy.signal import butter, hilbert, sosfiltfilt

C = 343.0  # m/s
BAND = (1000.0, 8000.0)  # where a reflection is short enough to be told from the next, and panels work
FIRST_MS, LAST_MS = 0.9, 20.0  # after the direct sound. Earlier than the first the two are one
STEP_MS = 0.05
SMOOTH_MS = 0.25  # what 4 cm of error in placing the microphone is worth, both ways
LEAST_DB = -25.0  # under the direct sound: weaker reflections are of no interest
MOST = 8
OVER_CHANCE_DB = 1.0
PLACING_M = 0.02  # how well a microphone is put where it should be
SLANT_DEG = 12.0  # a surface further than this from square to the seat is not taken for a wall, floor or ceiling
TALL_M = 0.5
SAME_WALL_M = 0.3  # both speakers must put a wall this close to the same distance
FACES = {"left wall": (-1, 0, 0), "right wall": (1, 0, 0), "wall behind the speakers": (0, 1, 0), "wall behind the seat": (0, -1, 0),
         "ceiling": (0, 0, 1), "floor": (0, 0, -1)}
LEAST_PLACES = 4


@dataclass
class Reflection:
    delay_ms: float  # after the direct sound, at the first place
    level_db: float  # against the direct sound, mean over the places
    source: list  # the mirrored speaker, m
    direction: list  # towards it from the seat, a unit vector
    error_deg: float  # how well the direction is known
    miss_cm: float  # how far the places disagree, rms
    surface: str  # one of FACES, or empty
    distance: float | None = None  # from the seat to that surface, m
    bounce: list | None = None  # where on it, m

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Speaker:
    """Where a speaker stands, m: its middle to the right and forward of the seat, its lower and upper end from ear height."""

    x: float
    y: float
    low: float = 0.0
    high: float = 0.0

    @property
    def tall(self) -> bool:
        return self.high - self.low > TALL_M

    def point(self) -> np.ndarray:
        """The part of it that is heard: at ear height or as near as it comes, for a small one its middle."""
        return np.array([self.x, self.y, float(np.clip(0.0, self.low, self.high)) if self.tall else 0.5 * (self.low + self.high)])


def directions(n: int = 6000) -> np.ndarray:
    """Unit vectors spread evenly over the sphere, about 2.6 degrees apart."""
    k = np.arange(n) + 0.5
    z, a = 1.0 - 2.0 * k / n, np.pi * (1.0 + 5.0**0.5) * k
    r = np.sqrt(1.0 - z * z)
    return np.stack([r * np.cos(a), r * np.sin(a), z], axis=1)


def envelope(ir: np.ndarray, i0: int, fs: int) -> np.ndarray:
    """Power of the impulse response in BAND from the direct sound on, STEP_MS apart, its direct peak at 1."""
    lead, n = int(0.01 * fs), int((LAST_MS + 8.0) * 1e-3 * fs)
    seg = np.roll(ir, lead - i0)[: lead + n]
    y = sosfiltfilt(butter(2, BAND, btype="bandpass", fs=fs, output="sos"), seg)
    p = uniform_filter1d(np.abs(hilbert(y)) ** 2, max(1, int(SMOOTH_MS * 1e-3 * fs)))
    start = lead - int(0.0005 * fs) + int(np.argmax(p[lead - int(0.0005 * fs) : lead + int(0.0007 * fs)]))
    t = start + np.arange(int((LAST_MS + 6.0) / STEP_MS)) * STEP_MS * 1e-3 * fs
    return np.interp(t, np.arange(len(p)), p) / p[start]


def _delays(sources: np.ndarray, speaker: np.ndarray, places: np.ndarray) -> np.ndarray:
    """How much later than the direct sound each mirrored speaker is heard at each place, ms: [source, place]."""
    direct = np.linalg.norm(places - speaker, axis=1)
    return (np.linalg.norm(sources[:, None, :] - places[None], axis=2) - direct) / C * 1e3


def _search(env_db: np.ndarray, speaker, places, dirs, taus) -> tuple[np.ndarray, np.ndarray]:
    """For each delay at the first place: the best direction's score, and which. The score is the mean over the places in dB."""
    near = float(np.linalg.norm(speaker - places[0]))
    best, which = np.empty(len(taus)), np.empty(len(taus), dtype=int)
    rows = np.arange(len(places))
    for k, tau in enumerate(taus):
        d = _delays(places[0] + (near + tau * 1e-3 * C) * dirs, speaker, places)
        i = np.clip(np.rint(d / STEP_MS).astype(int), 0, env_db.shape[1] - 1)
        got = env_db[rows, i]
        # At the places' own zero the direct sound sits, not a reflection.
        score = np.where(np.any(d < 0.6 * FIRST_MS, axis=1), -200.0, got.mean(axis=1))
        which[k] = int(np.argmax(score))
        best[k] = score[which[k]]
    return best, which


def _refine(tau0: float, direction, env, speaker, places):
    """Read each place's own peak near where it should be, and fit the mirrored speaker to them."""
    near = float(np.linalg.norm(speaker - places[0]))
    s = places[0] + (near + tau0 * 1e-3 * C) * np.asarray(direction)
    for reach in (0.35, 0.2):
        want = _delays(s[None], speaker, places)[0]
        seen, level = [], []
        for e, d in zip(env, want):
            a = max(0, int(round((d - reach) / STEP_MS)))
            b = int(round((d + reach) / STEP_MS)) + 1
            part = e[a:b]
            i = int(np.argmax(part))
            seen.append((a + i) * STEP_MS)
            level.append(part[i])
        seen = np.array(seen)
        fit = least_squares(lambda v: (_delays(v[None], speaker, places)[0] - seen) * 1e-3 * C / PLACING_M, s, loss="soft_l1")
        s = fit.x
    miss = float(np.sqrt(np.mean((_delays(s[None], speaker, places)[0] - seen) ** 2))) * 1e-3 * C
    away = s - places[0]
    r = float(np.linalg.norm(away))
    u = away / r
    # The direction's uncertainty: the fit's, for the larger of the placing error and the misfit.
    cov = np.linalg.pinv(fit.jac.T @ fit.jac) * max(1.0, miss / PLACING_M) ** 2
    across = np.eye(3) - np.outer(u, u)
    err = float(np.degrees(np.sqrt(np.max(np.linalg.eigvalsh(across @ cov @ across))) / r))
    return s, u, miss, err, 10.0 * np.log10(np.mean(level))


def surface_of(source, speaker: Speaker) -> tuple[str, np.ndarray, float]:
    """The surface half way between a speaker and its mirror image: (name or "", unit normal away from the room, distance from the seat)."""
    source, real = np.asarray(source, dtype=np.float64), speaker.point()
    n = (source - real) / max(float(np.linalg.norm(source - real)), 1e-9)
    dist = float(n @ (source + real) / 2.0)
    name, cos = max(((k, float(n @ np.array(v))) for k, v in FACES.items() if not (speaker.tall and v[2])), key=lambda v: v[1])
    return (name if cos > np.cos(np.radians(SLANT_DEG)) and dist > 0.1 else ""), n, dist


def find(irs: list, places_m, where: Speaker, seed: int = 0) -> list[Reflection]:
    """The reflections in impulse responses [(ir, index of the direct sound, rate)] measured at `places_m`, earliest first."""
    places, speaker = np.asarray(places_m, dtype=np.float64), where.point()
    if len(irs) != len(places) or len(irs) < LEAST_PLACES:
        raise ValueError(f"finding reflections needs sweeps at {LEAST_PLACES} places or more")
    if np.min(np.linalg.norm(places - speaker, axis=1)) < 0.5:
        raise ValueError("the speaker's position is too close to the seat: check the distances")
    env = np.stack([envelope(*v) for v in irs])
    db = 10.0 * np.log10(np.maximum(env, 1e-7))
    dirs = directions()
    taus = np.arange(FIRST_MS, LAST_MS, STEP_MS)
    score, which = _search(db, speaker, places, dirs, taus)

    # Decoys: every place shifted by its own amount, no two alike, by more than the places are apart.
    rng = np.random.default_rng(seed)
    chance = np.full(len(taus), -200.0)
    apart = 2.0 * float(np.max(np.linalg.norm(places - places[0], axis=1))) / C * 1e3
    coarse = taus[::2]
    a = int(FIRST_MS / STEP_MS)
    for _ in range(5):
        moved = db.copy()
        for p, by in enumerate(rng.permutation(len(places)) * (apart + 0.5) + rng.uniform(0.0, 0.5, len(places))):
            moved[p, a:] = np.roll(db[p, a:], int(round(by / STEP_MS)))
        got, _ = _search(moved, speaker, places, dirs[::2], coarse)
        chance = np.maximum(chance, np.interp(taus, coarse, got))
    w = int(2.0 / STEP_MS)
    chance = np.array([np.max(chance[max(0, k - w) : k + w + 1]) for k in range(len(taus))])

    out: list[Reflection] = []
    left = score.copy()
    while len(out) < MOST:
        k = int(np.argmax(left))
        if left[k] < LEAST_DB:
            break
        good = left[k] > chance[k] + OVER_CHANCE_DB
        near = np.abs(taus - taus[k]) < 0.4
        left[near] = -200.0
        if not good:
            continue
        s, u, miss, err, level = _refine(taus[k], dirs[which[k]], env, speaker, places)
        delay = float(_delays(s[None], speaker, places)[0][0])
        if miss > 0.06 or err > 20.0 or any(abs(delay - o.delay_ms) < 0.35 and np.dot(u, o.direction) > 0.9 for o in out):
            continue
        name, n, dist = surface_of(s, where)
        bounce = places[0] + u * dist / float(u @ n) if name and float(u @ n) > 0.05 else None
        if bounce is None:
            name = ""
        out.append(Reflection(delay, float(level), s.tolist(), u.tolist(), err, 100.0 * miss, name, dist if name else None,
                              bounce.tolist() if name else None))
    out.sort(key=lambda r: r.delay_ms)
    seen = set()
    for r in out:  # nothing that involves a wall arrives before that wall's own reflection
        if r.surface in seen:
            r.surface, r.distance, r.bounce = "", None, None
        seen.add(r.surface)
    return out


@dataclass
class Surface:
    """One surface, as both speakers show it."""

    name: str
    distance: float  # from the seat, m
    agreed: bool  # both speakers put it at the same distance
    sides: dict  # "Left" or "Right" -> Reflection


def merge(found: dict) -> list[Surface]:
    """The surfaces in {side: reflections}, the one with the strongest reflection first."""
    out = []
    for name in FACES:
        sides = {side: r for side, rs in found.items() for r in rs if r.surface == name}
        if not sides:
            continue
        d = [r.distance for r in sides.values()]
        out.append(Surface(name, float(np.mean(d)), len(d) == 2 and abs(d[0] - d[1]) <= SAME_WALL_M, sides))
    return sorted(out, key=lambda v: (not v.agreed, -max(r.level_db for r in v.sides.values())))


def early_level(ir: np.ndarray, i0: int, fs: int) -> float:
    """All that arrives from FIRST_MS to LAST_MS after the direct sound against the direct sound itself, in BAND, dB."""
    e = envelope(ir, i0, fs)
    a, b = int(FIRST_MS / STEP_MS), int(LAST_MS / STEP_MS)
    return float(10.0 * np.log10(np.sum(e[a:b]) / np.sum(e[:a])))
