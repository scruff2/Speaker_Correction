"""Calibrating inside the song, and following the air afterwards.

Sound travels 0.17 % slower for every degree Celsius the air cools. All the
reflections of the room then arrive later by one common factor, counted from
the direct sound: the room's impulse response is stretched, and nothing else
about it changes. A correction of the whole room is undone by very little of
that (0.3 C costs a match of 0.97 about five hundredths; on 2026-12-25 one
calibration went from 0.94 to 0.61 in a quarter of an hour). But one number
describes it, and one number can be measured quickly and put right.

Three things work together here:

chirps in the song   In a calibration pass the song is paused a few times and a
                     short sweep is played in each pause. Every chirp measures
                     the room again. Lined up for the air and averaged, they
                     give the impulse response; the stretch from one to the
                     next shows how the air is moving.
the song itself      The recording of any later playing is compared with the
                     song sent through that impulse response, stretched by
                     various amounts. The one that fits best tells the air's
                     state, without a chirp. The next correction is designed
                     for the air as it should be when it is played.
the error            (only if asked for) What the recording holds that the
                     impulse response does not explain is kept, moment by
                     moment, and the next playing of the same passage is altered
                     to cancel it. The error cannot be subtracted from the
                     samples as it is, because the change would come back with
                     reflections of its own: it has to go through the correction
                     first. It helps where the error is the same at every
                     playing. On the JBL on 2026-12-25 it was not (likeness 0.1
                     to 0.3 from one playing to the next) and this cost 0.01 to
                     0.03 of the match in each of four tests.

The stretch follows from the air, so it serves for any song. The error belongs
to the passage it was measured on.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
from scipy.signal import fftconvolve, hilbert

from .correct import Correction, design_timing_correction
from .match import (
    CORRECTED, MAX_PEAK_DBFS, TAIL_S, MatchReport, MatchSpec, Player, analyze_match, build_match_schedule, clear_of_pilot, compare,
    save_match_capture,
)
from .mic_cal import MicCalibration, mic_title
from .pilot import MAX_LEVEL_SPAN_MUSIC_DB
from .signals import Schedule, db_to_lin
from .sweep import PILOT_GUARD_HZ, SweepSpec, on_playback_clock, sweep_signal
from .sync import sinc_interp
from .waveform import PRE_S, cut_out

PER_MILLE_PER_C = -1.7  # the stretch of all reflections for one degree Celsius: cooler air, later reflections
CHIRPS = 4
CHIRP_S = 2.0
REST_S = 0.6  # silence after a chirp or a section, for the room to die away
CROSS_S = 0.01  # the song's sections fade into one another over this long
PAD_S = 0.1
WIDE, NEAR = 6e-3, 1.2e-3  # how far the stretch is looked for: at first, and around a known value
PIECE_S = 5.0  # the song's recording is read in pieces this long
MAX_AHEAD = 0.6e-3  # the stretch is not expected to move further than this beyond the last reading
RECENT_S = 60.0  # readings older than this, counted from the newest, do not tell how the air is moving
WORK_S = 4.0  # the time allowed for designing the next playing
EDGE_S = 3.0  # markers and silence between the end of the lead-in and the song
# How much of the remaining error is taken off at a time, and how often. More rounds fit the impulse
# response ever closer (0.996 by calculation after three) but not the room, which moves about it: by
# the recordings of 2026-12-25 one round was the best or next to it, and three were worse than none
# in two of four.
STEP, ROUNDS = 0.7, 1


def degrees(stretch: float) -> float:
    """The change of air temperature that would stretch the reflections by this fraction, in degrees Celsius."""
    return 1e3 * stretch / PER_MILLE_PER_C


def stretched(ir: np.ndarray, fs: int, e: float) -> np.ndarray:
    """An impulse response (see waveform.cut_out) with every reflection later by the fraction `e`, counted from the direct sound."""
    if e == 0.0:
        return np.asarray(ir, dtype=np.float64)
    at = int(round(PRE_S * fs))
    n = np.arange(len(ir))
    return sinc_interp(ir, at + (n - at) / (1.0 + e))


def through(p: np.ndarray, ir: np.ndarray, fs: int) -> np.ndarray:
    """What is played as the microphone hears it through an impulse response: as long as `p`, and without the direct sound's delay."""
    at = int(round(PRE_S * fs))
    return fftconvolve(p, ir)[at : at + len(p)]


# ------------------------------------------------------------------ reading the air
@dataclass
class Reading:
    """The state of the air over one stretch of a recording, by how well the stretched impulse response explains it."""

    stretch: float  # against the calibration's impulse response
    likeness: float  # of the recording and the calculation, 1: explained completely
    lag_s: float
    gain: float  # signed; what the calculation is multiplied by to be as loud as the recording
    at_s: float = float("nan")  # the clock time of its middle


def read_air(p: np.ndarray, y: np.ndarray, ir: np.ndarray, fs: int, band: tuple[float, float], windows: list[tuple[int, int]],
             around: float | None = None) -> list[Reading]:
    """How far the reflections are stretched in each window (first sample, length) of a recording.

    `p` is what was played, and `y` its recording on the same clock with
    PAD_S more at either end.
    """
    pad = int(round(PAD_S * fs))
    if len(y) < len(p) + 2 * pad:
        raise ValueError("the recording must reach a little beyond what was played")

    def fit(e: float) -> list:
        m = through(p, stretched(ir, fs, e), fs)
        return [compare(m[a : a + n], y[a : a + n + 2 * pad], fs, band, pad) for a, n in windows]

    seen: dict[float, list] = {}

    def scan(points) -> None:
        new = sorted({round(float(e), 9) for e in points} - set(seen))
        with ThreadPoolExecutor(4) as pool:
            seen.update(zip(new, pool.map(fit, new)))

    if around is None:
        scan(np.arange(-WIDE, WIDE + 1e-9, 1e-3))
        around = max(seen, key=lambda e: sum(q.match.correlation for q in seen[e]))
    scan(around + np.linspace(-NEAR, NEAR, 7))
    best = max(seen, key=lambda e: sum(q.match.correlation for q in seen[e]))
    scan(best + np.array([-1.5e-4, 0.0, 1.5e-4]))
    es = np.array(sorted(seen))
    out = []
    for w in range(len(windows)):
        r = np.array([seen[e][w].match.correlation for e in es])
        k = int(np.clip(np.argmax(r), 1, len(es) - 2))
        a, b, c = np.polyfit(es[k - 1 : k + 2] - es[k], r[k - 1 : k + 2], 2)
        e = float(es[k] + (np.clip(-b / (2 * a), es[k - 1] - es[k], es[k + 1] - es[k]) if a < 0 else 0.0))
        q = seen[float(es[int(np.argmax(r))])][w]
        out.append(Reading(e, float(max(np.max(r), c)), q.match.delay_s, q.gain * (-1.0 if q.match.inverted else 1.0)))
    return out


def expected_stretch(readings: list[Reading], at_s: float) -> float:
    """Where the air should be at a later moment: along the straight line through the last minute's readings."""
    last = max(r.at_s for r in readings)
    recent = [r for r in readings if r.at_s > last - RECENT_S]
    t, e = np.array([r.at_s - last for r in recent]), np.array([r.stretch for r in recent])
    if len(recent) < 3 or np.ptp(t) < 5.0:
        return float(np.mean(e[-1:]))
    slope, now = np.polyfit(t, e, 1)
    return float(now + np.clip(slope * max(at_s - last, 0.0), -MAX_AHEAD, MAX_AHEAD))


# ------------------------------------------------------------------ the calibration pass
@dataclass(frozen=True)
class PassLayout:
    """Where things are in the music part of a calibration pass, in samples."""

    chirps: tuple  # first sample of each chirp
    sections: tuple  # (first sample in the stream, first sample in the song, samples of song)
    delay: int  # each section's sound comes this much after the section starts: the correction's delay


def chirp_spec(spec: MatchSpec, level_dbfs: float, dur: float = CHIRP_S) -> SweepSpec:
    """A sweep over the band and a little beyond, clear of the timing pilot."""
    top = 1.25 * spec.band[1]
    if spec.pilot_hz > 0:
        top = min(top, spec.pilot_hz - PILOT_GUARD_HZ)
    return SweepSpec(f1=0.6 * spec.band[0], f2=top, dur=dur, level_dbfs=level_dbfs)


def lay_out_pass(source: np.ndarray, fs: int, spec: MatchSpec, chirp: SweepSpec, count: int = CHIRPS,
                 correction: Correction | None = None) -> tuple[np.ndarray, PassLayout]:
    """The song in `count` - 1 sections, with a chirp before, between and after them."""
    if count < 2:
        raise ValueError("a calibration pass needs at least two chirps")
    c = sweep_signal(fs, chirp)
    rest = np.zeros(int(REST_S * fs))
    music = clear_of_pilot(source, fs, spec.pilot_hz)
    n, x = len(music), int(CROSS_S * fs)
    edges = np.round(np.linspace(0, n, count)).astype(int)
    fir = correction.fir(fs) if correction is not None else None
    delay = int(round(correction.delay_s * fs)) if correction is not None else 0
    pieces, where = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        lo, hi = (a if a == 0 else a - x), (b if b == n else b + x)
        w = np.ones(hi - lo)
        ramp = 0.5 - 0.5 * np.cos(np.pi * (np.arange(2 * x) + 0.5) / (2 * x))
        if a > 0:
            w[: 2 * x] = ramp
        if b < n:
            w[-2 * x :] = ramp[::-1]
        piece = music[lo:hi] * w
        pieces.append(piece if fir is None else fftconvolve(piece, fir))
        where.append((int(lo), int(hi - lo)))
    # As loud as the test of the passage will be, or quieter: never above the source's own peak.
    peak = max(float(np.max(np.abs(p))) for p in pieces)
    if peak <= 0:
        raise ValueError("the passage is silent")
    limit = min(float(np.max(np.abs(source))), db_to_lin(MAX_PEAK_DBFS) - db_to_lin(spec.pilot_dbfs))
    parts, chirps, sections, at = [], [], [], 0
    for i in range(count):
        chirps.append(at)
        parts += [c, rest]
        at += len(c) + len(rest)
        if i < count - 1:
            sections.append((at, *where[i]))
            parts += [pieces[i] * min(1.0, limit / peak), rest]
            at += len(pieces[i]) + len(rest)
    return np.concatenate(parts), PassLayout(tuple(chirps), tuple(sections), delay)


def _chirp_response(y: np.ndarray, x: np.ndarray, fs: int, chirp: SweepSpec) -> np.ndarray:
    """The impulse response from one chirp's recording (circular: times before zero at the end)."""
    n = next_fast_len(len(x) + len(y))
    f = rfftfreq(n, 1.0 / fs)
    X, Y = rfft(x, n), rfft(y, n)
    eps = (1e-3 * float(np.median(np.abs(X[(f >= chirp.f1) & (f <= chirp.f2)])))) ** 2
    lo = np.clip(np.log(np.maximum(f, 1e-9) / (0.8 * chirp.f1)) / np.log(1.25), 0.0, 1.0)
    hi = np.clip((1.08 * chirp.f2 - f) / (0.08 * chirp.f2), 0.0, 1.0)
    taper = (0.5 - 0.5 * np.cos(np.pi * lo)) * (0.5 - 0.5 * np.cos(np.pi * hi))
    return irfft(taper * Y * np.conj(X) / (np.abs(X) ** 2 + eps), n)


@dataclass
class Heard:
    """One playing of the passage: what was played, and its recording on the same clock."""

    played: np.ndarray
    rec: np.ndarray  # with PAD_S more at either end
    windows: list  # (first sample, length) of the pieces the air is read in
    song_at: list  # for each: which sample of the song its first sample belongs to
    readings: list = field(default_factory=list)

    def read(self, ir: np.ndarray, fs: int, band: tuple[float, float], around: float | None = None) -> None:
        """Read the air against an impulse response. The clock times of earlier readings stay."""
        old, self.readings = self.readings, read_air(self.played, self.rec, ir, fs, band, self.windows, around)
        for a, b in zip(old, self.readings):
            b.at_s = a.at_s


@dataclass
class PassReport:
    """What a calibration pass gave."""

    ir: np.ndarray  # the average of its chirps, in the air of the first
    chirps: list  # a Reading for each chirp, against that average
    song: Heard
    timing: tuple  # the timing pilot's verdict, as MatchReport.timing_text
    info: dict
    first: tuple  # the first chirp as played, and its recording: they tie this pass's air to another's


def _on_clock(played: np.ndarray, fs: int, spec: MatchSpec, rec: np.ndarray, fs_rec: int, info: dict):
    """The recording of the music part on the playback clock, with PAD_S more at either end, and the timing's verdict."""
    rec = np.asarray(rec, dtype=np.float64)
    if rec.ndim == 2:
        rec = rec[:, 0]
    mic = MicCalibration.from_info(info)
    if mic is not None:
        rec = mic.remove_from(rec, fs_rec)
    sched: Schedule = build_match_schedule(played, fs, spec)
    aligned, hits, clock, pilot = on_playback_clock(rec, fs_rec, sched, spec.pilot_hz, (), "song", MAX_LEVEL_SPAN_MUSIC_DB)
    first, pad = next(s for s in sched.segments if s.kind == "music").start, int(round(PAD_S * fs))
    verdict = MatchReport(spec, fs, fs_rec, [], hits, clock, pilot, 0.0).timing_text()
    return aligned[first - pad : first + len(played) + pad], verdict


def analyze_pass(played: np.ndarray, where: PassLayout, chirp: SweepSpec, fs: int, spec: MatchSpec, rec: np.ndarray,
                 fs_rec: int, info: dict, started_s: float = 0.0) -> PassReport:
    """Read a calibration pass. `started_s` is the clock time at which the music part began to play."""
    if not np.any(np.abs(rec) > 1e-6):
        raise ValueError("the recording is silent (digital zero): check that the microphone is not muted")
    y, timing = _on_clock(played, fs, spec, rec, fs_rec, info)
    pad, x = int(round(PAD_S * fs)), sweep_signal(fs, chirp)
    size = len(x) + int(REST_S * fs)
    cuts = [y[a : a + size + 2 * pad] for a in where.chirps]
    raw = [_chirp_response(c[pad : pad + size], x, fs, chirp) for c in cuts]
    near = np.concatenate([np.arange(-int(0.02 * fs), 0), np.arange(0, int(0.05 * fs))])
    i0 = int(near[int(np.argmax(np.abs(hilbert(raw[0][near]))))])
    irs = [cut_out(r, i0, fs) for r in raw]

    # Each chirp against the first: by how much its reflections are stretched, and how it lies in time.
    # Then all of them, put back into the air of the first, averaged; and once more against the average.
    total = irs[0].copy()
    f = rfftfreq(len(irs[0]), 1.0 / fs)
    against_first = read_air(played, y, irs[0], fs, spec.band, [(a, size) for a in where.chirps[1:]], around=0.0)
    for h, r in zip(irs[1:], against_first):
        back = irfft(rfft(h) * np.exp(2j * np.pi * f * (r.lag_s - i0 / fs)), len(h))
        total += stretched(back, fs, 1.0 / (1.0 + r.stretch) - 1.0) / r.gain
    ir = total / len(irs)
    windows = [(a, b - a) for (a, _, _), b in zip(where.sections, where.chirps[1:])]
    everything = read_air(played, y, ir, fs, spec.band, [*((a, size) for a in where.chirps), *windows], around=0.0)
    readings = everything[: len(cuts)]
    for a, r in zip(where.chirps, readings):
        r.at_s = started_s + (a + 0.5 * len(x)) / fs
    song = Heard(played, y, windows, [s - where.delay for _, s, _ in where.sections])
    song.readings = everything[len(cuts) :]
    for (a, n), r in zip(windows, song.readings):
        r.at_s = started_s + (a + 0.5 * n) / fs
    first = where.chirps[0]
    return PassReport(ir, readings, song, timing, info, (played[first : first + size], cuts[0]))


# ------------------------------------------------------------------ the error
def unexplained(heard: Heard, ir: np.ndarray, fs: int, length: int, first: int) -> np.ndarray:
    """What the recording holds that the impulse response does not account for, along the song.

    As a fraction of the calculated sound's loudness (rms). The result has
    `length` samples and begins at sample `first` of the song (usually
    negative: the correction acts ahead).
    """
    pad = int(round(PAD_S * fs))
    gain = float(np.mean([r.gain for r in heard.readings]))
    out, power, count = np.zeros(length), 0.0, 0
    for (a, n), s, r in zip(heard.windows, heard.song_at, heard.readings):
        seg = heard.rec[a : a + n + 2 * pad]
        size = next_fast_len(len(seg) + 4096)
        f = rfftfreq(size, 1.0 / fs)
        moved = irfft(rfft(seg, size) * np.exp(2j * np.pi * f * r.lag_s), size)[pad : pad + n]
        calc = through(heard.played, stretched(ir, fs, r.stretch), fs)[a : a + n]
        d = moved / gain - calc
        power, count = power + float(np.sum(calc**2)), count + n
        i, j = max(0, s - first), min(length, s - first + n)
        if j > i:
            out[i:j] += d[i - (s - first) : j - (s - first)]
    return out / max(np.sqrt(power / count), 1e-12)


@dataclass
class Drive:
    """What to play, and what it should give."""

    samples: np.ndarray  # the corrected passage, the filter's delay ahead of it and a tail behind
    delay: int
    stretch: float  # the air it was made for
    predicted: float  # the match it should reach there
    without_error: float  # and what the correction alone should
    filter_peak_db: float


def make_drive(source: np.ndarray, fs: int, spec: MatchSpec, ir: np.ndarray, stretch: float, heard: list[Heard] = (),
               max_boost_db: float = 6.0, rounds: int = ROUNDS) -> Drive:
    """The passage through a correction for the air as given, altered to cancel the errors heard before."""
    here = stretched(ir, fs, stretch)
    at = int(round(PRE_S * fs))
    corr = design_timing_correction(here, at, fs, spec.periods, spec.band, max_boost_db=max_boost_db)
    fir, delay = corr.fir(fs), int(round(corr.delay_s * fs))
    n, tail, pad = len(source), int(TAIL_S * fs), int(0.3 * fs)
    size = delay + n + tail

    def corrected(z: np.ndarray) -> np.ndarray:
        u = np.zeros(size)
        v = fftconvolve(z, fir)[:size]
        u[: len(v)] = v
        return u

    music = clear_of_pilot(source, fs, spec.pilot_hz)
    u = corrected(np.concatenate([music, np.zeros(tail)]))
    known = np.zeros(size)
    for h in heard:
        known += unexplained(h, ir, fs, size, -delay) / len(heard)
    known *= float(np.sqrt(np.mean(np.square(through(u, here, fs)))))

    def judge(u: np.ndarray):
        z = np.concatenate([np.zeros(pad), through(u, here, fs) + known, np.zeros(pad)])[delay:]
        return compare(source, z, fs, spec.band, pad)

    q = judge(u)
    alone, effect = q.match.correlation, q.match.correlation * q.gain * (-1.0 if q.match.inverted else 1.0)
    best = (alone, u)
    for _ in range(rounds):
        error = (q.y - q.match.correlation * q.x) * q.gain * (-1.0 if q.match.inverted else 1.0)
        u = u - STEP / effect * corrected(np.concatenate([error, np.zeros(tail)]))
        q = judge(u)
        if q.match.correlation <= best[0]:  # it no longer helps: keep what was reached
            break
        best = (q.match.correlation, u)
    u = best[1]
    limit = min(float(np.max(np.abs(source))), db_to_lin(MAX_PEAK_DBFS) - db_to_lin(spec.pilot_dbfs))
    return Drive(u * min(1.0, limit / float(np.max(np.abs(u)))), delay, stretch, best[0], alone, corr.peak_gain_db)


# ------------------------------------------------------------------ the run
@dataclass
class Test:
    label: str
    drive: Drive
    report: MatchReport
    heard: Heard  # with the air during it, read from the song
    at_s: float

    @property
    def match(self) -> float:
        return self.report.main.match.correlation

    @property
    def stretch(self) -> float:
        return float(np.mean([r.stretch for r in self.heard.readings]))


@dataclass
class FollowReport:
    tests: list = field(default_factory=list)
    passes: list = field(default_factory=list)


def save_pass_capture(folder: Path, played, where: PassLayout, chirp: SweepSpec, source, fs: int, spec: MatchSpec, rec,
                      fs_rec: int, info: dict) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"chirps_{datetime.now().strftime('%Y%m%d_%H%M%S')}.npz"
    np.savez_compressed(path, kind="chirps", match_spec=json.dumps(asdict(spec)), chirp_spec=json.dumps(asdict(chirp)),
                        where=json.dumps(asdict(where)), fs=fs, fs_rec=fs_rec, played=np.asarray(played, dtype=np.float32),
                        source=np.asarray(source, dtype=np.float32), rec=np.asarray(rec, dtype=np.float32),
                        info=json.dumps(info, default=str))
    return path


def load_pass_capture(path: Path) -> PassReport:
    with np.load(Path(path), allow_pickle=False) as d:
        raw, w = json.loads(str(d["match_spec"])), json.loads(str(d["where"]))
        raw["band"], raw["layout"] = tuple(raw["band"]), tuple(tuple(v) for v in raw["layout"])
        where = PassLayout(tuple(w["chirps"]), tuple(tuple(v) for v in w["sections"]), int(w["delay"]))
        return analyze_pass(d["played"].astype(np.float64), where, SweepSpec(**json.loads(str(d["chirp_spec"]))), int(d["fs"]),
                            MatchSpec(**raw), d["rec"], int(d["fs_rec"]), json.loads(str(d["info"])))


def run_follow(play: Player, source: np.ndarray, fs: int, spec: MatchSpec, chirp_dbfs: float = -30.0, count: int = CHIRPS,
               passes: int = 2, later_min: float = 5.0, max_boost_db: float = 6.0, cancel: bool = False, folder: Path | None = None,
               about: dict | None = None, say: Callable[[str], None] = lambda _text: None,
               on_test: Callable = lambda _t: None, now: Callable[[], float] = time.monotonic,
               wait: Callable[[float], None] = time.sleep) -> FollowReport:
    """Calibration passes, each followed by a test of the whole passage; then the test again some minutes later.

    The late test is played twice: first with the correction as it was, then
    with it made for the air that the first of the two showed. No chirp is
    played after the last calibration pass. `cancel` also cancels the error
    heard in the playings before.
    """
    if spec.periods is None:
        raise ValueError("this run needs a calibration: choose a timing window")
    chirp, out, extra = chirp_spec(spec, chirp_dbfs), FollowReport(), dict(about or {})
    song_s = len(source) / fs

    def stream(played: np.ndarray, spec: MatchSpec):
        """Play it, and tell when the music part began."""
        sched = build_match_schedule(played, fs, spec)
        rec, fs_rec, info = play(sched.samples)
        first = next(s for s in sched.segments if s.kind == "music").start
        return rec, fs_rec, {**info, **extra}, now() - (len(sched.samples) - first) / fs

    def sure(run: Callable):
        """Do a playing, and once more if its timing cannot be trusted: a lost link, or something that moved."""
        got = run()
        if (got.timing if isinstance(got, PassReport) else got.report.timing_text())[1] == "bad":
            say("   Its timing cannot be trusted: once more ...")
            got = run()
        return got

    def calibrate(k: int, corr_from: Drive | None) -> PassReport:
        corr = None
        if corr_from is not None:
            corr = design_timing_correction(stretched(out.passes[-1].ir, fs, corr_from.stretch), int(round(PRE_S * fs)), fs,
                                            spec.periods, spec.band, max_boost_db=max_boost_db)
        played, where = lay_out_pass(source, fs, spec, chirp, count, corr)
        say(f"Calibration pass {k}: the song in {count - 1} sections, with {count} chirps of {chirp.dur:g} s ...")
        rec, fs_rec, info, t0 = stream(played, spec)
        if folder is not None:
            info["saved_to"] = str(save_pass_capture(folder, played, where, chirp, source, fs, spec, rec, fs_rec, info))
        return analyze_pass(played, where, chirp, fs, spec, rec, fs_rec, info, t0)

    def test(label: str, drive: Drive, ir: np.ndarray, start: float = 0.0) -> Test:
        s = MatchSpec(**{**asdict(spec), "layout": ((CORRECTED, 0, drive.delay),)})
        say(f"Test: {label} ...")
        if start > now():
            wait(start - now())
        rec, fs_rec, info, t0 = stream(drive.samples, s)
        info = {**info, "follow_test": label, "made_for_stretch": drive.stretch, "expected_match": drive.predicted}
        here = stretched(ir, fs, drive.stretch)
        kept = save_match_capture(folder, drive.samples, source, fs, s, rec, fs_rec, info, here) if folder is not None else None
        rep = analyze_match(drive.samples, source, fs, s, rec, fs_rec, info, here)
        if kept is not None:
            rep.info["saved_to"] = str(kept)
        y, _ = _on_clock(drive.samples, fs, s, rec, fs_rec, info)
        k = max(1, int(round(song_s / PIECE_S)))
        edges = np.round(np.linspace(0, len(drive.samples), k + 1)).astype(int)
        h = Heard(drive.samples, y, [(int(a), int(b - a)) for a, b in zip(edges[:-1], edges[1:])], [int(a) - drive.delay for a in edges[:-1]])
        h.read(ir, fs, spec.band, around=drive.stretch)
        if max(abs(r.stretch - drive.stretch) for r in h.readings) > 0.9 * NEAR:
            h.read(ir, fs, spec.band)
        for (a, m), r in zip(h.windows, h.readings):
            r.at_s = t0 + (a + 0.5 * m) / fs
        return Test(label, drive, rep, h, t0)

    def fresh(label: str, readings: list[Reading], ir: np.ndarray, heard: list[Heard]) -> Test:
        """Design for the coming playing and play it. A repeat designs again: by then the air has moved on."""
        drive, start = made_for(readings, ir, heard)
        return test(label, drive, ir, start)

    def keep(t: Test) -> Test:
        out.tests.append(t)
        on_test(t)
        return t

    def made_for(readings: list[Reading], ir: np.ndarray, heard: list[Heard]) -> tuple[Drive, float]:
        """The passage for the air as it should be in the middle of the next playing, and when that is to start.

        The moment is fixed first, a little later than the calculation needs, and the playing waits for it.
        """
        start = now() + WORK_S
        middle = start + spec.lead_in_s + EDGE_S + 0.5 * song_s
        return make_drive(source, fs, spec, ir, expected_stretch(readings, middle), heard if cancel else (), max_boost_db), start

    heard: list[Heard] = []
    drive = None
    for k in range(1, passes + 1):
        cal = sure(lambda: calibrate(k, drive))
        if heard and cancel:  # the test before it, read again with the new impulse response
            r = read_air(*cal.first, out.passes[-1].ir, fs, spec.band, [(0, len(cal.first[0]))])[0]
            heard[-1].read(cal.ir, fs, spec.band, around=out.tests[-1].stretch - r.stretch)
        heard = [*heard[-1:], cal.song]
        out.passes.append(cal)
        say(f"   air during it, per mille: {' '.join(f'{1e3 * r.stretch:+.2f}' for r in cal.chirps)} (chirps), "
            f"{' '.join(f'{1e3 * r.stretch:+.2f}' for r in cal.song.readings)} (song)  | {cal.timing[0]}")
        say(f"   the chirps agree with their average to {min(r.likeness for r in cal.chirps):.3f} (1: nothing in the room moved)")
        t = keep(sure(lambda: fresh(f"after calibration pass {k}", cal.chirps, cal.ir, heard)))
        drive = t.drive
        heard = [t.heard]
    if later_min > 0:
        due = cal.chirps[-1].at_s + 60.0 * later_min - spec.lead_in_s - EDGE_S - 0.5 * song_s
        if due > now():
            say(f"Waiting until {later_min:g} min after the last chirp ...")
            wait(due - now())
        t = keep(sure(lambda: test(f"{later_min:g} min later, correction as it was", drive, cal.ir)))
        keep(sure(lambda: fresh("straight after, made for the air the song showed", t.heard.readings, cal.ir, [t.heard])))
    return out
