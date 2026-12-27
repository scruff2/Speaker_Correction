"""The frequency response live, while a speaker or the microphone is moved.

The noise is one period of a periodic signal, played over and over: every
frequency it holds comes round at the same strength each time. Any stretch of
the recording exactly one period long therefore gives the response with no
random scatter, wherever it starts, so the start need not be known and the two
clocks need not agree: 340 ppm shifts a frequency by a thirtieth of a percent.
A sample lost by the microphone spoils nothing that can be seen in the bass.

The room is listened to before the noise starts. Its power is taken off, and
where the noise is not at least 6 dB over it nothing is drawn.

Unlike a sweep's response, which stops 170 ms after the direct sound, this one
holds all of the ringing. Resonances in the bass stand out more.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .correct import flatness_db, log_grid, smooth_fractional_octave
from .level import MAX_LEVEL_DBFS, band_noise

PERIOD_S = 1.4  # a whole number of samples at 44.1 and at 48 kHz; frequencies 0.7 Hz apart
KEEP_PERIODS = 3  # a position that is kept is measured this many times over
BAND = (20.0, 20000.0)
REF = (500.0, 4000.0)  # every curve is drawn relative to its own mean here, where position matters least
BASS = (50.0, 300.0)  # where the evenness is judged unless something else is chosen
CLEAR_DB = 6.0  # over the room's noise, for a value to count
MOVED_DB = 1.0  # rms between one period and the next: more than this and something is moving
SCORE_FRACTION = 12
SAME_DB = 0.3  # positions this close are equals: in simulated rooms the microphone put back 3 cm off changes the figure by as much


def noise_period(fs: int, level_dbfs: float = MAX_LEVEL_DBFS) -> np.ndarray:
    """One period, peaks at `level_dbfs`, which cannot be above the limit for a sweep."""
    return band_noise(fs, PERIOD_S, level_dbfs, (BAND[0], min(BAND[1], 0.45 * fs)))


@dataclass
class Response:
    """Power gain from the signal to the microphone at each frequency of the noise, and what the room alone would read as."""

    f: np.ndarray
    power: np.ndarray
    noise: np.ndarray

    def curve(self, fraction: int = SCORE_FRACTION) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Frequencies, level and room noise in dB relative to the mean over REF. NaN where the noise is too near."""
        g = log_grid()
        g = g[(g >= self.f[0] * 1.02) & (g <= self.f[-1] / 1.02)]

        def smooth(p):
            return smooth_fractional_octave(self.f, p, g, fraction) if fraction else np.interp(g, self.f, p)

        total, noise = smooth(self.power), np.maximum(smooth(self.noise), 1e-30)
        clear = total > noise * 10.0 ** (CLEAR_DB / 10.0)
        db = np.where(clear, 10.0 * np.log10(np.maximum(total - noise, 1e-30)), np.nan)
        ref = db[(g >= REF[0]) & (g <= REF[1])]
        if np.mean(np.isfinite(ref)) < 0.8:
            return g, np.full(len(g), np.nan), np.full(len(g), np.nan)
        at = float(np.nanmean(ref))
        return g, db - at, 10.0 * np.log10(noise) - at

    def score(self, band: tuple[float, float] = BASS) -> "Score | None":
        """How even the response is in `band`, or None if too much of it is hidden by the room's noise."""
        g, db, _ = self.curve()
        inb = (g >= band[0]) & (g <= band[1])
        ok = inb & np.isfinite(db)
        if not np.any(inb) or np.sum(ok) < 0.9 * np.sum(inb):
            return None
        mean, k = float(np.mean(db[ok])), int(np.argmin(np.where(ok, db, np.inf)))
        return Score(flatness_db(g[ok], db[ok], band), float(g[k]), float(db[k]) - mean, mean)


@dataclass
class Score:
    uneven_db: float  # rms from the mean of the band
    dip_hz: float
    dip_db: float  # the deepest point, against that mean
    level_db: float  # that mean, against the mean over REF


@dataclass
class Position:
    """A response that was kept, to compare others with."""

    name: str
    speaker: str
    response: Response = field(repr=False)
    simulated: bool = False


def best_of(positions: list[Position], band: tuple[float, float] = BASS) -> set[int]:
    """The most even position of each speaker that has at least two to choose from, and any within SAME_DB of it."""
    groups: dict = {}
    for k, p in enumerate(positions):
        s = p.response.score(band)
        if s is not None:
            groups.setdefault((p.speaker, p.simulated), []).append((s.uneven_db, k))
    return {k for v in groups.values() if len(v) > 1 for score, k in v if score <= min(v)[0] + SAME_DB}


class LiveResponse:
    """Follows the recording as it arrives."""

    def __init__(self, fs: int, played: np.ndarray, fs_play: int, mic=None):
        self.fs = int(fs)
        self.n = int(round(len(played) / fs_play * fs))
        f = np.arange(len(played) // 2 + 1) * fs_play / len(played)
        self._bins = np.flatnonzero((f >= BAND[0]) & (f <= min(BAND[1], 0.45 * fs, 0.45 * fs_play)))
        self.f = f[self._bins]
        sent = np.abs(np.fft.rfft(played)[self._bins] / len(played)) ** 2
        self._scale = 1.0 / (sent * 10.0 ** ((mic.response_db(self.f) if mic is not None else 0.0) / 10.0))
        self._x = np.zeros(0)
        self.noise: np.ndarray | None = None
        self.seconds = 0.0

    def feed(self, block: np.ndarray) -> None:
        x = np.asarray(block, dtype=np.float64).reshape(-1)
        self._x = np.concatenate([self._x, x])[-KEEP_PERIODS * self.n :]
        self.seconds += len(x) / self.fs

    @property
    def periods(self) -> int:
        """Whole periods held."""
        return len(self._x) // self.n

    def peak_dbfs(self) -> float:
        return float(20.0 * np.log10(max(np.max(np.abs(self._x[-self.n :]), initial=0.0), 1e-12)))

    def _power(self, back: int) -> np.ndarray:
        """From the period that ended `back` periods ago."""
        end = len(self._x) - back * self.n
        return np.abs(np.fft.rfft(self._x[end - self.n : end])[self._bins] / self.n) ** 2 * self._scale

    def mark_room(self) -> None:
        """Take all that is held as the room on its own."""
        self.noise = np.mean([self._power(k) for k in range(self.periods)], axis=0)

    def now(self) -> Response:
        """Over the last period."""
        return Response(self.f, self._power(0), self.noise)

    def steady(self) -> Response:
        """Over the last KEEP_PERIODS periods, if nothing changed during them. Raises ValueError if it did."""
        each = [self._power(k) for k in range(KEEP_PERIODS)]
        curves = [Response(self.f, p, self.noise).curve()[1] for p in each]
        if max(changed_db(curves[0], c) for c in curves[1:]) > MOVED_DB:
            raise ValueError("something moved or made a noise during the measurement: keep still and try again")
        return Response(self.f, np.mean(each, axis=0), self.noise)

    def moving(self) -> bool:
        """Whether the response differs from the one a period ago."""
        if self.periods < 2 or self.noise is None:
            return False
        a, b = (Response(self.f, self._power(k), self.noise).curve()[1] for k in (0, 1))
        return changed_db(a, b) > MOVED_DB


def changed_db(a: np.ndarray, b: np.ndarray) -> float:
    d = (a - b)[np.isfinite(a - b)]
    return float(np.sqrt(np.mean(d**2))) if len(d) else 0.0


class SimulatedRoom:
    """In place of `audio_io.LiveLoop`: a simulated speaker in a simulated room, with the microphone at a distance
    `back_cm` behind the first place at the seat. No sound."""

    BLOCK = 4800

    def __init__(self, noise: np.ndarray, channels: tuple, back_cm: float = 0.0):
        self.noise, self.channels, self.back_cm = noise, tuple(channels), back_cm
        self.gain, self._at, self._made = 0.0, 0, None
        self._rng = np.random.default_rng(0)

    def start(self):
        pass

    stop = start

    def sound_on(self):
        self.gain = 1.0

    def play_on(self, channels: tuple):
        self.channels = tuple(channels)

    def read(self) -> np.ndarray:
        """A tenth of a second at each call."""
        key = (self.channels, self.back_cm)
        if self._made is None or self._made[0] != key:
            from .guided import SIDES, simulated_room

            n = len(self.noise)
            h = sum(np.fft.rfft(simulated_room(SIDES[c], (0.0, -self.back_cm, 0.0)), n) for c in self.channels)
            self._made = key, 0.3 * np.fft.irfft(np.fft.rfft(self.noise) * h, n)
        y = self._made[1][(self._at + np.arange(self.BLOCK)) % len(self.noise)]
        self._at += self.BLOCK
        return self.gain * y + self._rng.normal(0.0, 3e-5, self.BLOCK)
