"""Song match: does the microphone pick up the same waveform as the file?

A passage of a song is played, recorded, put back on the clock it was played
by, and laid over the source. One number says how alike they are: the
correlation of the two inside the band, after the best single gain and delay.
1 is a perfect copy. The run passes if it reaches the pass mark.

With calibration the run measures the speaker and the room first. A sweep is
played, a correction of level and timing is designed from it, and the passage
is played through that correction straight afterwards, before anything in the
room has had time to change. That matters: the longer the timing window, the
more the correction depends on every reflection staying where it was. (On
2026-12-25 a whole-room correction calculated to match 0.95 measured 0.67
half an hour later.) The same passage without the correction follows in the
same stream, for comparison.

The correction is applied here, to the samples that are played. Equalizer APO
has no part in it, and with calibration the run insists on exclusive mode,
which goes around it: otherwise the sound would be corrected twice.

What the sweep showed also gives a prediction: the passage run through the
measured impulse response by calculation. If the measured match falls short of
it, something changed between the sweep and the song, or the speaker does
something at the song's level that it does not do in the sweep.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
from scipy.signal import fftconvolve

from .correct import Correction, design_timing_correction
from .mic_cal import MicCalibration, mic_title
from .music import build_music_schedule
from .pilot import MAX_LEVEL_SPAN_MUSIC_DB, PilotTrack
from .signals import MarkerSpec, Schedule, db_to_lin, lin_to_db
from .sweep import (
    DEFAULT_PILOT_DBFS, DEFAULT_PILOT_HZ, MARKER_DBFS, MAX_PILOT_DBFS, SweepReport, SweepSpec, analyze_sweep,
    build_sweep_schedule, on_playback_clock, pilot_signal, save_sweep_capture,
)
from .sync import ClockFit, MarkerHits
from .waveform import PRE_S, WHOLE_ROOM, WaveformMatch, cut_out, window_name

PASS_MARK = 0.95  # leaves 31 % of the amplitude
BAND = (50.0, 8000.0)
GAP_S = 1.0  # silence between the markers and the music, and between the two passages
TAIL_S = 0.5  # after each passage, for the room and the filter to die away
MAX_LAG_S = 0.05  # the copy is looked for this far either side of where the markers put it
NOTCH_HZ = 900.0  # the music is taken out this far either side of the timing pilot
MAX_PEAK_DBFS = -1.0
WINDOW_S = 0.5  # the match over time is worked out in pieces this long
# A speaker whose clock is this far off was not playing at its own speed. A Bluetooth speaker does
# this while it makes up for a break in the link: on 2026-12-25 the JBL ran 3000 ppm fast through a
# whole song (50 to 230 is usual for it). The sound is then squeezed against the room's reflections,
# which no correction made at the normal speed can fit.
MAX_RATE_PPM = 1000.0
CORRECTED, PLAIN = "corrected", "uncorrected"


@dataclass(frozen=True)
class MatchSpec:
    band: tuple = BAND
    # How the passages sit in the music part of the stream: name, first sample, and where in it the
    # source begins (a correction's filter delays the sound).
    layout: tuple = ()
    pilot_hz: float = DEFAULT_PILOT_HZ
    pilot_dbfs: float = DEFAULT_PILOT_DBFS
    lead_in_s: float = 0.5  # about 10 for a Bluetooth speaker; see SweepSpec
    periods: float | None = None  # the timing window calibrated with; None: played as it is
    pass_mark: float = PASS_MARK

    def __post_init__(self):
        if not 0 < self.band[0] < self.band[1]:
            raise ValueError("the band's high limit must be above its low limit")
        if self.pilot_hz > 0 and self.pilot_dbfs > MAX_PILOT_DBFS + 1e-9:
            raise ValueError(f"pilot level {self.pilot_dbfs:.0f} dBFS is above the limit of {MAX_PILOT_DBFS:.0f} dBFS")
        if self.pilot_hz > 0 and self.band[1] > self.pilot_hz - 1.5 * NOTCH_HZ:
            raise ValueError(f"the band must stop below {self.pilot_hz - 1.5 * NOTCH_HZ:.0f} Hz, clear of the timing pilot")
        if not 0.2 <= self.lead_in_s <= 30.0:
            raise ValueError("the lead-in must be between 0.2 and 30 seconds")
        if not 0 < self.pass_mark < 1:
            raise ValueError("the pass mark must be between 0 and 1")


# ------------------------------------------------------------------ comparing
def _band_mask(f: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    """1 inside the band, and nothing a twenty-fourth of an octave outside it."""
    lf, w = np.log2(np.maximum(f, 1e-9)), 1.0 / 24.0
    up = np.clip((lf - np.log2(band[0])) / w + 1.0, 0.0, 1.0)
    down = np.clip((np.log2(band[1]) - lf) / w + 1.0, 0.0, 1.0)
    return (0.5 - 0.5 * np.cos(np.pi * up)) * (0.5 - 0.5 * np.cos(np.pi * down))


@dataclass
class Passage:
    """One playing of the passage against the source, both inside the band."""

    name: str
    x: np.ndarray  # the source
    y: np.ndarray  # the microphone, lined up with it, turned the right way up and made equally loud
    match: WaveformMatch
    predicted: float = float("nan")  # what the sweep before it said the match would be
    t: np.ndarray = field(default_factory=lambda: np.zeros(0))  # the match over time
    r: np.ndarray = field(default_factory=lambda: np.zeros(0))
    octaves: list = field(default_factory=list)  # (low Hz, high Hz, match in it, its share of the source's power)
    gain: float = 1.0  # how much louder the recording was than the source, before it was made equally loud

    @property
    def difference(self) -> np.ndarray:
        """The source less the best copy of it in the recording."""
        return self.x - self.match.correlation * self.y


def compare(x: np.ndarray, y: np.ndarray, fs: int, band: tuple[float, float], start: int, name: str = "",
            max_lag_s: float = MAX_LAG_S) -> Passage:
    """Lay the recording `y` over the source `x`. `start` is where in `y` the source should begin."""
    n = len(x)
    size = next_fast_len(len(y) + n)
    f = rfftfreq(size, 1.0 / fs)
    mask = _band_mask(f, band)
    X, Y = rfft(x, size) * mask, rfft(y, size) * mask
    c = irfft(Y * np.conj(X), size)
    reach = int(round(max_lag_s * fs))
    at = np.arange(start - reach, start + reach + 1)
    near = c[at % size]
    k = int(np.argmax(np.abs(near)))
    frac = 0.0
    if 0 < k < len(near) - 1:
        a, b, d = near[k - 1], near[k], near[k + 1]
        frac = 0.0 if a - 2 * b + d == 0 else float(0.5 * (a - d) / (a - 2 * b + d))
    lag = float(at[k]) + frac
    shift = np.exp(2j * np.pi * f * lag / fs)
    xb, yb = irfft(X, size)[:n], irfft(Y * shift, size)[:n]
    px, py = float(np.sum(xb**2)), float(np.sum(yb**2))
    if px <= 0 or py <= 0:
        raise ValueError("there is nothing inside the band to compare")
    r = float(np.sum(xb * yb)) / np.sqrt(px * py)
    sign = -1.0 if r < 0 else 1.0
    yb = yb * sign * np.sqrt(px / py)
    out = Passage(name, xb, yb, WaveformMatch(min(abs(r), 1.0), (lag - start) / fs, r < 0),
                  gain=float(np.sqrt(py / px)))

    w = int(round(WINDOW_S * fs))
    m = n // w
    if m:
        X2, Y2 = xb[: m * w].reshape(m, w), yb[: m * w].reshape(m, w)
        ex, ey = np.sum(X2**2, 1), np.sum(Y2**2, 1)
        heard = ex > 1e-3 * np.max(ex)  # silence has no match
        out.t = (np.arange(m)[heard] + 0.5) * w / fs
        out.r = (np.sum(X2 * Y2, 1)[heard]) / np.sqrt(ex[heard] * np.maximum(ey[heard], 1e-30))
    lo = band[0]
    while lo < 0.8 * band[1]:
        hi = min(2.0 * lo, band[1])
        if band[1] / hi <= 1.25:  # no sliver left over at the top
            hi = band[1]
        sel = (f >= lo) & (f < hi)
        A, B = X[sel], (Y * shift)[sel] * sign
        # Of the whole recording, a little beyond the passage at either end: near enough for a readout.
        ea, eb = float(np.sum(np.abs(A) ** 2)), float(np.sum(np.abs(B) ** 2))
        if ea > 0 and eb > 0:
            out.octaves.append((float(lo), float(hi), float(np.sum((A * np.conj(B)).real) / np.sqrt(ea * eb)), ea))
        lo = hi
    total = sum(o[3] for o in out.octaves)
    out.octaves = [(a, b, r_, e / total) for a, b, r_, e in out.octaves]
    return out


# ------------------------------------------------------------------ playing
def clear_of_pilot(x: np.ndarray, fs: int, hz: float) -> np.ndarray:
    """The music with the frequencies around the timing pilot taken out, so that it does not cover the pilot."""
    if hz <= 0:
        return np.asarray(x, dtype=np.float64)
    size = next_fast_len(2 * len(x))
    f = rfftfreq(size, 1.0 / fs)
    u = np.clip((np.abs(f - hz) - NOTCH_HZ) / (0.4 * NOTCH_HZ), 0.0, 1.0)
    return irfft(rfft(x, size) * (0.5 - 0.5 * np.cos(np.pi * u)), size)[: len(x)]


def build_match_schedule(played: np.ndarray, fs: int, spec: MatchSpec) -> Schedule:
    """Markers, silence, the passages, silence, markers, and the timing pilot through all of it."""
    sched = build_music_schedule(np.asarray(played, dtype=np.float64), fs, gap=GAP_S, lead_in=spec.lead_in_s,
                                 marker_spec=MarkerSpec(level_dbfs=MARKER_DBFS))
    if spec.pilot_hz > 0:
        sched.samples = sched.samples + pilot_signal(len(sched.samples), fs, spec)
    return sched


def lay_out(source: np.ndarray, fs: int, spec: MatchSpec, correction: Correction | None = None,
            plain: bool = True) -> tuple[np.ndarray, MatchSpec]:
    """What is played between the markers, and the spec that says where the passages are in it.

    Both passages are turned down alike, by what keeps the louder one's peak
    within the source's own peak.
    """
    music = clear_of_pilot(source, fs, spec.pilot_hz)
    tail = np.zeros(int(TAIL_S * fs))
    parts, layout, at = [], [], 0
    if correction is not None:
        p = np.concatenate([fftconvolve(music, correction.fir(fs)), tail])
        parts.append(p)
        layout.append((CORRECTED, at, int(round(correction.delay_s * fs))))
        at += len(p)
    if plain or correction is None:
        if parts:
            parts.append(np.zeros(int(GAP_S * fs)))
            at += len(parts[-1])
        parts.append(np.concatenate([music, tail]))
        layout.append((PLAIN, at, 0))
    played = np.concatenate(parts)
    limit = min(float(np.max(np.abs(source))), db_to_lin(MAX_PEAK_DBFS) - db_to_lin(spec.pilot_dbfs))
    peak = float(np.max(np.abs(played)))
    if peak <= 0:
        raise ValueError("the passage is silent")
    return played * min(1.0, limit / peak), MatchSpec(**{**asdict(spec), "layout": tuple(layout)})


# ------------------------------------------------------------------ the result
@dataclass
class MatchReport:
    spec: MatchSpec
    fs: int
    fs_rec: int
    passages: list  # in the order played: the corrected one first, if there is one
    hits: MarkerHits
    clock: ClockFit
    pilot: PilotTrack | None
    rec_peak: float
    info: dict = field(default_factory=dict)

    @property
    def main(self) -> Passage:
        """The passage that is judged: the corrected one if the run calibrated."""
        return self.passages[0]

    @property
    def passed(self) -> bool:
        return self.main.match.correlation >= self.spec.pass_mark

    def passage(self, name: str) -> Passage | None:
        return next((p for p in self.passages if p.name == name), None)

    def timing_text(self) -> tuple[str, str]:
        """One line on the timing of the recording, and how to take it: good, warn, bad or dim."""
        p, off = self.pilot, self.clock.drift_ppm
        if abs(off) > MAX_RATE_PPM:
            return (f"the speaker played {abs(off) / 1e4:.2f} % too {'fast' if off < 0 else 'slow'}, as after a break in a "
                    "Bluetooth link: repeat the run"), "bad"
        if p is None:
            return "not watched (no pilot)", "dim"
        if not p.found:
            return f"pilot not found ({p.snr_db:.0f} dB over noise): lost samples would go unseen", "bad"
        if not p.steady:
            return (f"pilot unsteady, not used ({p.unresolved} odd jumps, scatter {p.scatter_us:.1f} us, level moved {p.level_span_db:.0f} dB): repeat the run "
                    "with nothing moving"), "bad"
        n = len(p.steps)
        text = f"{n} lost or repeated sample{'s' if n != 1 else ''} repaired" if n else "nothing lost"
        if p.unresolved:
            text += f"; {p.unresolved} jump{'s' if p.unresolved != 1 else ''} left alone"
        if p.wander_span_us > 5.0:
            text += f"; clock wander of {p.wander_span_us:.0f} us followed"
        return text, "warn" if n or p.unresolved else "good"

    def summary(self) -> dict:
        def one(p: Passage) -> dict:
            return {"match": p.match.correlation, "left_over_db": p.match.residual_db, "left_over_pct": p.match.residual_pct,
                    "delay_ms": 1e3 * p.match.delay_s, "inverted": p.match.inverted, "predicted": p.predicted,
                    "worst_half_second": float(np.min(p.r)) if len(p.r) else float("nan"),
                    "octaves": [[round(a), round(b), round(r, 3), round(s, 3)] for a, b, r, s in p.octaves]}

        return {
            "passed": self.passed, "pass_mark": self.spec.pass_mark, "band_hz": list(self.spec.band),
            "seconds": len(self.main.x) / self.fs,
            "timing_window": None if self.spec.periods is None else window_name(self.spec.periods),
            **{p.name: one(p) for p in self.passages},
            "markers_found": int(np.sum(self.hits.ok)), "markers_total": int(len(self.hits.ok)),
            "drift_ppm": self.clock.drift_ppm, "timing": self.timing_text()[0],
            "rec_peak_dbfs": float(lin_to_db(self.rec_peak)), "clipped": bool(self.rec_peak >= 0.999),
            "mic_calibration": mic_title(self.info) or "none",
        }


def analyze_match(played: np.ndarray, source: np.ndarray, fs: int, spec: MatchSpec, rec: np.ndarray, fs_rec: int,
                  info: dict | None = None, ir: np.ndarray | None = None) -> MatchReport:
    """Compare a recording with the source. `ir` is the sweep's impulse response (see waveform.cut_out), for the prediction."""
    rec = np.asarray(rec, dtype=np.float64)
    if rec.ndim == 2:
        rec = rec[:, 0]
    rec_peak = float(np.max(np.abs(rec))) if len(rec) else 0.0
    if rec_peak < 1e-6:
        raise ValueError("the recording is silent (digital zero): check that the microphone is not muted")
    mic = MicCalibration.from_info(info)
    if mic is not None:
        rec = mic.remove_from(rec, fs_rec)
    sched = build_match_schedule(played, fs, spec)
    aligned, hits, clock, pilot = on_playback_clock(rec, fs_rec, sched, spec.pilot_hz, (), "music",
                                                    MAX_LEVEL_SPAN_MUSIC_DB)
    first = next(s for s in sched.segments if s.kind == "music").start
    n, pad = len(source), int(0.3 * fs)

    def cut(z: np.ndarray, begin: int) -> np.ndarray:
        """From a little before the source begins to a little after it ends, with silence where there is nothing."""
        z = np.concatenate([np.zeros(pad), z, np.zeros(pad)])
        return z[begin : begin + n + 2 * pad]

    passages = []
    for name, at, delay in spec.layout:
        p = compare(source, cut(aligned, first + at + delay), fs, spec.band, pad, name)
        if ir is not None:
            heard = fftconvolve(played[at : at + delay + n + int(TAIL_S * fs)], ir)[int(round(PRE_S * fs)) :]
            p.predicted = compare(source, cut(heard, delay), fs, spec.band, pad).match.correlation
        passages.append(p)
    return MatchReport(spec, fs, fs_rec, passages, hits, clock, pilot, rec_peak, dict(info or {}))


# ------------------------------------------------------------------ the run
Player = Callable[[np.ndarray], "tuple[np.ndarray, int, dict]"]  # samples in; recording, its rate, and the run's info out


@dataclass
class Calibration:
    """What one sweep gave: the correction designed from it, and the impulse response it was designed on."""

    correction: Correction
    ir: np.ndarray
    ended: float  # time.monotonic() when its recording ended
    about: dict


def calibrate(play: Player, fs: int, spec: MatchSpec, sweep: SweepSpec | None = None, max_boost_db: float = 6.0,
              folder: Path | None = None, say: Callable[[str], None] = lambda _text: None) -> Calibration:
    """Play a sweep and design the correction from it. A sweep the timing slipped in is repeated once."""
    sweep = sweep or SweepSpec(pilot_hz=spec.pilot_hz, pilot_dbfs=spec.pilot_dbfs, lead_in_s=spec.lead_in_s)
    stimulus = build_sweep_schedule(fs, sweep)
    for attempt in (1, 2):
        say(f"Measuring: sweep of {sweep.dur:.0f} s ..." if attempt == 1 else "The sweep could not be used: playing it again ...")
        rec, fs_rec, info = play(stimulus.samples)
        ended = time.monotonic()
        kept = save_sweep_capture(folder, sweep, fs, rec, fs_rec, {}, info) if folder is not None else None
        say("Designing the correction ...")
        try:
            rep: SweepReport = analyze_sweep(stimulus, sweep, rec, fs_rec, info, band=spec.band)
            break
        except ValueError as err:
            if attempt == 2:
                raise ValueError(f"the sweep before the song could not be used: {err}") from err
    corr = design_timing_correction(rep.ir_full, rep.i0, rep.fs, spec.periods, spec.band, max_boost_db=max_boost_db,
                                    source=kept.name if kept else "", label=info.get("channel", ""), mic=mic_title(info))
    return Calibration(corr, cut_out(rep.ir_full, rep.i0, rep.fs), ended, {
        "sweep_match": rep.match.correlation, "sweep_capture": kept.name if kept else "",
        "sweep_timing": rep.timing_text()[0], "filter_peak_db": corr.peak_gain_db})


def play_and_compare(play: Player, source: np.ndarray, fs: int, spec: MatchSpec, cal: Calibration | None = None,
                     plain: bool = True, folder: Path | None = None, about: dict | None = None,
                     say: Callable[[str], None] = lambda _text: None) -> MatchReport:
    """Play the passage, through the calibration's correction if there is one, and compare the recording with it."""
    played, spec = lay_out(source, fs, spec, cal.correction if cal else None, plain)
    sched = build_match_schedule(played, fs, spec)
    extra = dict(about or {})
    if cal is not None:
        extra.update(cal.about, sweep_to_song_s=time.monotonic() - cal.ended + spec.lead_in_s)
    say("Playing the passage" + (" corrected" + (", then as it is" if plain else "") if cal else "") + " ...")
    rec, fs_rec, info = play(sched.samples)
    info, ir = {**info, **extra}, cal.ir if cal else None
    say("Comparing ...")
    kept = save_match_capture(folder, played, source, fs, spec, rec, fs_rec, info, ir) if folder is not None else None
    try:
        out = analyze_match(played, source, fs, spec, rec, fs_rec, info, ir)
    except ValueError as err:
        raise ValueError(f"{err}" + (f". The recording is kept in {kept.name}" if kept else "")) from err
    if kept is not None:
        out.info["saved_to"] = str(kept)
    return out


def run_match(play: Player, source: np.ndarray, fs: int, spec: MatchSpec, sweep: SweepSpec | None = None,
              max_boost_db: float = 6.0, plain: bool = True, folder: Path | None = None, about: dict | None = None,
              say: Callable[[str], None] = lambda _text: None) -> MatchReport:
    """Play the passage and compare. With `spec.periods` set, measure and correct first, in the same run.

    `play` plays samples and returns the recording; `folder` is where the
    recordings are kept.
    """
    cal = calibrate(play, fs, spec, sweep, max_boost_db, folder, say) if spec.periods is not None else None
    return play_and_compare(play, source, fs, spec, cal, plain, folder, about, say)


@dataclass
class HoldReport:
    """One calibration played again and again: how its match held."""

    points: list  # (minutes from the sweep to the passage, MatchReport, or the reason there is none)
    cal: Calibration
    after: Calibration | None = None  # a second sweep, after the last passage
    old_after: float = float("nan")  # by that sweep: the match the old correction should give now
    new_after: float = float("nan")  # and the match a new one should give


def predicted_match(source: np.ndarray, fs: int, spec: MatchSpec, corr: Correction, ir: np.ndarray) -> float:
    """The match the passage should give through a correction and a measured impulse response, by calculation."""
    played, spec = lay_out(source, fs, spec, corr, plain=False)
    heard = fftconvolve(played, ir)[int(round(PRE_S * fs)) :]
    pad = int(0.3 * fs)
    heard = np.concatenate([np.zeros(pad), heard, np.zeros(pad)])[spec.layout[0][2] :][: len(source) + 2 * pad]
    return compare(source, heard, fs, spec.band, pad).match.correlation


def run_hold(play: Player, source: np.ndarray, fs: int, spec: MatchSpec, minutes, sweep: SweepSpec | None = None,
             max_boost_db: float = 6.0, folder: Path | None = None, about: dict | None = None,
             say: Callable[[str], None] = lambda _text: None, on_point: Callable = lambda _age, _rep: None,
             wait: Callable[[float], None] = time.sleep) -> HoldReport:
    """Calibrate once, play the corrected passage straight away and again after each of `minutes`, then sweep again.

    A passage that cannot be read is noted and the run goes on. The sweep at
    the end tells whether it was the room and the speaker that changed.
    """
    if spec.periods is None:
        raise ValueError("a hold test needs a calibration: choose a timing window")
    cal = calibrate(play, fs, spec, sweep, max_boost_db, folder, say)
    out = HoldReport([], cal)
    for m in (0.0, *sorted(minutes)):
        left = cal.ended + 60.0 * m - spec.lead_in_s - time.monotonic()
        if left > 0:
            say(f"Waiting until {m:g} min after the sweep ...")
            wait(left)
        age = (time.monotonic() - cal.ended + spec.lead_in_s) / 60.0
        try:
            rep = play_and_compare(play, source, fs, spec, cal, False, folder, {**(about or {}), "hold_min": m}, say)
        except Exception as err:  # a lost link or a noise costs this one point, not the half hour
            rep = f"{type(err).__name__}: {err}"
        out.points.append((age, rep))
        on_point(age, rep)
    out.after = calibrate(play, fs, spec, sweep, max_boost_db, folder, say)
    out.old_after = predicted_match(source, fs, spec, cal.correction, out.after.ir)
    out.new_after = predicted_match(source, fs, spec, out.after.correction, out.after.ir)
    return out


def save_match_capture(folder: Path, played: np.ndarray, source: np.ndarray, fs: int, spec: MatchSpec, rec: np.ndarray,
                       fs_rec: int, info: dict, ir: np.ndarray | None = None) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"match_{datetime.now().strftime('%Y%m%d_%H%M%S')}.npz"
    np.savez_compressed(
        path, kind="match", match_spec=json.dumps(asdict(spec)), fs=fs, fs_rec=fs_rec,
        played=np.asarray(played, dtype=np.float32), source=np.asarray(source, dtype=np.float32),
        rec=np.asarray(rec, dtype=np.float32), ir=np.asarray(ir if ir is not None else [], dtype=np.float32),
        info=json.dumps(info, default=str),
    )
    return path


def load_match_capture(path: Path) -> MatchReport:
    with np.load(Path(path), allow_pickle=False) as d:
        raw = json.loads(str(d["match_spec"]))
        raw["band"] = tuple(raw["band"])
        raw["layout"] = tuple((str(a), int(b), int(c)) for a, b, c in raw["layout"])
        info = json.loads(str(d["info"]))
        info["loaded_from"] = str(path)
        ir = d["ir"].astype(np.float64)
        return analyze_match(d["played"].astype(np.float64), d["source"].astype(np.float64), int(d["fs"]), MatchSpec(**raw),
                             d["rec"], int(d["fs_rec"]), info, ir if len(ir) else None)
