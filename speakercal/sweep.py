"""Sweep measurement: a logarithmic sine sweep, and what it reveals.

A sine sweeps upward so that every octave takes the same time. Dividing the
recording's spectrum by the sweep's gives the impulse response of the chain,
and three things can be read from it that a music run cannot give:

the speaker without the room   the direct sound arrives first and each
                               reflection at its own delay, so cutting the
                               impulse response off before the first
                               reflection (the gate) leaves the speaker alone
every frequency, on purpose    the sweep puts the same energy into each
                               octave, whatever the music would have held
harmonic distortion            with a logarithmic sweep the n-th harmonic is
                               the same sweep moved earlier by a fixed time,
                               L * ln(n), so each harmonic lands at its own
                               place ahead of the impulse response and can be
                               cut out and measured on its own

Levels are limited in the code, not left to care. A sweep puts all its power
into one frequency at a time and holds the tweeter range for seconds, so:

* the level cannot be set above MAX_SWEEP_DBFS,
* the default is 30 dB below full scale,
* the level is reduced through the treble (treble relief), which costs no
  accuracy because the analysis divides by the sweep that was actually played.

The playback device and the microphone run on separate clocks. The sweep is
framed by the same marker chirps as a music run; the clock fitted to them
puts the recording on the playback timebase before anything is divided.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
from scipy.signal import butter, hilbert, sosfiltfilt

from .correct import flatness_db, log_grid, smooth_fractional_octave, smoothed_response_db
from .mic_cal import MicCalibration, mic_title
from .music import build_music_schedule
from .pilot import MAX_LEVEL_SPAN_DB, PilotTrack, remove_pilot, track_pilot
from .signals import MarkerSpec, Schedule, db_to_lin, lin_to_db
from .sync import ClockFit, MarkerHits, find_markers, fit_clock, retime, sinc_interp
from .waveform import PRE_S, WaveformMatch, cut_out, waveform_match

MAX_SWEEP_DBFS = -20.0  # no sweep is built above this level
DEFAULT_SWEEP_DBFS = -30.0
MARKER_DBFS = -20.0  # the markers framing a sweep are quieter than in the other modes
GAP_S = 1.0  # silence between the markers and the sweep, for the room to die away
HARMONICS = (2, 3, 4, 5)
ROOM_MS = 170.0  # response "with room": as much of the room as a music run's standard model sees
NFFT = 65536

# The timing pilot. A recording device can lose or repeat single samples (a UMIK-1 lost one about
# every 6 s). In a sweep that cannot be seen from the sweep itself: the room's reverberation turns
# the phase of the recording by more than one sample does, everywhere below about 8 kHz. A steady
# tone is different. In a room that is not changing its phase stands still, so a lost sample shows
# as a jump of exactly 360 degrees * f / fs: 90 degrees at 12 kHz and 48 kHz.
MAX_PILOT_DBFS = -30.0  # no pilot is built above this level
# 12 kHz: above the band a correction acts in, and still passed at nearly full level by speakers,
# microphones and Bluetooth codecs. (At 16 kHz the LRS+ with the fifine arrived 23 to 26 dB down,
# at 12 kHz 4 to 5 dB down.) One sample is a quarter of a cycle there.
DEFAULT_PILOT_HZ = 12000.0
DEFAULT_PILOT_DBFS = -40.0  # a hundredth of the power of a sweep at -20 dBFS
PILOT_RATE_TOL_PPM = 1.0  # one sample taken the wrong way across a sweep reads as about 2 ppm
PILOT_FADE_S = 0.05
PILOT_GUARD_HZ = 1500.0  # the sweep hides the pilot while it is this close to it...
PILOT_TAIL_S = 0.15  # ...and for this long after, while the room still rings at that frequency


@dataclass(frozen=True)
class SweepSpec:
    f1: float = 20.0
    f2: float = 20000.0
    dur: float = 8.0
    level_dbfs: float = DEFAULT_SWEEP_DBFS
    treble_relief_db: float = 6.0  # how much quieter the sweep is above relief_to_hz
    relief_from_hz: float = 1500.0
    relief_to_hz: float = 3000.0
    # The timing pilot: a quiet steady tone played from the first marker to the last. 0 Hz: none,
    # which is also what a capture saved before the pilot existed reads as.
    pilot_hz: float = 0.0
    pilot_dbfs: float = -40.0
    # Time before the first marker. Half a second is enough for a wired device. A Bluetooth speaker
    # plays nothing for the first two seconds of a stream and its clock takes ten or more to settle
    # (JBL PartyBox, 2026-12-23): give it that long, with the pilot on to keep the link awake.
    lead_in_s: float = 0.5

    def __post_init__(self):
        if not (0.2 <= self.lead_in_s <= 30.0):
            raise ValueError("the lead-in must be between 0.2 and 30 seconds")
        if self.level_dbfs > MAX_SWEEP_DBFS + 1e-9:
            raise ValueError(f"sweep level {self.level_dbfs:.0f} dBFS is above the limit of {MAX_SWEEP_DBFS:.0f} dBFS")
        if self.pilot_hz < 0:
            raise ValueError("the pilot frequency cannot be negative; 0 switches the pilot off")
        if self.pilot_hz > 0 and self.pilot_dbfs > MAX_PILOT_DBFS + 1e-9:
            raise ValueError(f"pilot level {self.pilot_dbfs:.0f} dBFS is above the limit of {MAX_PILOT_DBFS:.0f} dBFS")
        if not (0 < self.f1 < self.f2):
            raise ValueError("the sweep must run upward between two positive frequencies")
        if self.dur < 1.0:
            raise ValueError("a sweep shorter than one second cannot separate the harmonics")
        if self.treble_relief_db < 0:
            raise ValueError("treble relief cannot be negative: it only ever lowers the level")

    @property
    def rate(self) -> float:
        """L: the time the sweep takes to rise by a factor of e, in seconds."""
        return self.dur / float(np.log(self.f2 / self.f1))

    def advance(self, n: int) -> float:
        """How far ahead of the impulse response the n-th harmonic lands, in seconds."""
        return self.rate * float(np.log(n))

    def amplitude(self, f) -> np.ndarray:
        """Amplitude of the sweep as it passes frequency f (full scale = 1), fades not included."""
        f = np.maximum(np.asarray(f, dtype=np.float64), 1e-9)
        x = np.clip(np.log(f / self.relief_from_hz) / np.log(self.relief_to_hz / self.relief_from_hz), 0.0, 1.0)
        relief = self.treble_relief_db * 0.5 * (1.0 - np.cos(np.pi * x))
        return db_to_lin(self.level_dbfs) * 10.0 ** (-relief / 20.0)


def sweep_signal(fs: int, spec: SweepSpec = SweepSpec()) -> np.ndarray:
    """The sweep itself: f1 to f2, each octave taking the same time."""
    if spec.f2 > 0.46 * fs:
        raise ValueError(f"the sweep's top frequency must stay below {0.46 * fs:.0f} Hz at this sample rate")
    n = int(round(spec.dur * fs))
    t = np.arange(n) / fs
    L = spec.rate
    phase = 2.0 * np.pi * spec.f1 * L * (np.exp(t / L) - 1.0)
    x = spec.amplitude(spec.f1 * np.exp(t / L)) * np.sin(phase)
    fade_in, fade_out = int(0.10 * fs), int(0.02 * fs)
    x[:fade_in] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(fade_in) / fade_in)
    x[-fade_out:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(fade_out) / fade_out)
    return x


def pilot_signal(n: int, fs: int, spec: SweepSpec) -> np.ndarray:
    """The timing pilot over n samples: a steady tone, faded in and out."""
    if spec.pilot_hz > 0.45 * fs:
        raise ValueError(f"the pilot must stay below {0.45 * fs:.0f} Hz at this sample rate")
    x = db_to_lin(spec.pilot_dbfs) * np.sin(2.0 * np.pi * spec.pilot_hz * np.arange(n) / fs)
    fade = int(PILOT_FADE_S * fs)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade) / fade)
    x[:fade] *= ramp
    x[-fade:] *= ramp[::-1]
    return x


def _build(fs: int, spec: SweepSpec) -> tuple[Schedule, np.ndarray]:
    """The schedule, and the sweep alone as it sits in it (what the recording is divided by)."""
    sweep = sweep_signal(fs, spec)
    sched = build_music_schedule(sweep, fs, gap=GAP_S, marker_spec=MarkerSpec(level_dbfs=MARKER_DBFS),
                                 lead_in=spec.lead_in_s)
    if spec.pilot_hz <= 0:
        return sched, sweep
    total = sched.samples + pilot_signal(len(sched.samples), fs, spec)
    # The pilot adds to whatever else is playing. Where the sum would pass the limit that holds
    # for a sweep, everything is turned down together, so the limit holds for the sum as well.
    gain = min(1.0, db_to_lin(MAX_SWEEP_DBFS) / float(np.max(np.abs(total))))
    sched.samples = total * gain
    return sched, sweep * gain


def build_sweep_schedule(fs: int = 48000, spec: SweepSpec = SweepSpec()) -> Schedule:
    """Markers, silence, the sweep, silence, markers; and the timing pilot through all of it, if the spec has one."""
    return _build(fs, spec)[0]


def _window(n: int, pre: int, rise: int, length: int, fall: int) -> np.ndarray:
    """A window over n samples: up over `rise` ending at `pre`, flat, down over the last `fall` of `length`."""
    w = np.zeros(n)
    a, b = pre, min(n, pre + length)
    w[a:b] = 1.0
    r = min(rise, a)
    if r > 0:
        w[a - r : a] = 0.5 - 0.5 * np.cos(np.pi * (np.arange(r) + 0.5) / r)
    f = min(fall, b - a)
    if f > 0:
        w[b - f : b] = 0.5 + 0.5 * np.cos(np.pi * (np.arange(f) + 0.5) / f)
    return w


MIN_SNR_FOR_CONTINUITY_DB = 25.0  # below this the continuity figures are noise, and the fault named is the level
MAX_TILT_US_PER_S = 100.0  # arrival may not slide by more than this through the sweep (100 ppm of rate error)
MAX_STEP_US = 400.0  # nor jump by more than this between the lower and the upper bands


def _band_arrivals(ir_full: np.ndarray, i0: int, fs: int, spec: SweepSpec) -> tuple[np.ndarray, np.ndarray]:
    """When the direct sound arrives in each half-octave band from 500 Hz up, and when the sweep played that band.

    Returns (time into the sweep in s, arrival relative to the overall peak in s).
    """
    pre, post = int(0.005 * fs), int(0.010 * fs)
    seg = np.roll(ir_full, pre - i0)[: pre + post]
    t_in, arrival = [], []
    fc = 500.0
    while fc <= 0.7 * spec.f2:
        sos = butter(4, [fc / 2**0.25, fc * 2**0.25], btype="band", fs=fs, output="sos")
        env = np.abs(hilbert(sosfiltfilt(sos, seg)))
        k = int(np.argmax(env))
        frac = 0.0
        if 0 < k < len(env) - 1:
            den = env[k - 1] - 2.0 * env[k] + env[k + 1]
            frac = 0.0 if den == 0 else 0.5 * (env[k - 1] - env[k + 1]) / den
        t_in.append(spec.rate * np.log(fc / spec.f1))
        arrival.append((k + frac - pre) / fs)
        fc *= 2**0.5
    return np.array(t_in), np.array(arrival)


@dataclass
class SweepReport:
    schedule: Schedule
    spec: SweepSpec
    fs: int
    fs_rec: int
    hits: MarkerHits
    clock: ClockFit
    t_ms: np.ndarray  # time axis of `ir`, milliseconds, 0 at the direct sound
    ir: np.ndarray  # impulse response around the direct sound, peak scaled to 1
    etc_db: np.ndarray  # its envelope in dB (energy-time curve), 0 dB at the peak
    ir_full: np.ndarray  # the whole deconvolved response (circular: negative times at the end)
    i0: int  # index of the direct sound in ir_full
    f: np.ndarray  # linear frequency grid for the complex responses
    h_room: np.ndarray  # response with the room (first ROOM_MS)
    grid: np.ndarray  # log frequency grid for the curves below
    room_db: np.ndarray
    gated_db: np.ndarray  # NaN below valid_from_hz
    gate_ms: float
    valid_from_hz: float
    hd_f: np.ndarray  # fundamental frequencies of the distortion curves
    hd_db: dict  # harmonic number -> level relative to the fundamental, dB
    thd_db: np.ndarray
    hd_noise_db: np.ndarray  # what the noise alone would read as second harmonic
    explained_pct: float
    snr_db: float  # direct sound over the noise ahead of it in the impulse response
    rec_peak: float
    band: tuple = (200.0, 8000.0)
    info: dict = field(default_factory=dict)
    tilt_us_per_s: float = 0.0  # how far the direct sound's arrival slides through the sweep
    step_us: float = 0.0  # largest jump in arrival between the lower and the upper bands
    pilot: PilotTrack | None = None  # the timing pilot as it was found, if the run had one
    match: WaveformMatch | None = None  # the microphone's waveform against the source, with the room
    match_gated: WaveformMatch | None = None  # the same, counting only what arrives inside the gate

    def timing_steps(self) -> list[dict]:
        """The single-sample steps the pilot found, each with the sweep frequency it fell at (None: outside the sweep)."""
        if self.pilot is None or not self.pilot.found:
            return []
        seg = next(s for s in self.schedule.segments if s.kind == "music")
        out = []
        for (t_rec, n), guess in zip(self.pilot.steps, self.pilot.in_hidden):
            t_in = (t_rec - self.clock.offset_s) / self.clock.ratio - seg.start / self.fs
            hz = float(self.spec.f1 * np.exp(t_in / self.spec.rate)) if 0.0 <= t_in <= self.spec.dur else None
            out.append({"t_rec_s": float(t_rec), "samples": int(n), "sweep_hz": hz, "time_uncertain": bool(guess)})
        return out

    def flatness(self) -> float:
        g, db = smoothed_response_db(self.f, self.h_room)
        return flatness_db(g, db, self.band)

    def hd_at(self, n: int, hz: float) -> float:
        i = int(np.argmin(np.abs(self.hd_f - hz)))
        v = self.hd_db[n][i] if n in self.hd_db else float("nan")
        return float(v)

    def summary(self) -> dict:
        c = self.clock
        thd_1k = float(self.thd_db[int(np.argmin(np.abs(self.hd_f - 1000.0)))]) if len(self.hd_f) else float("nan")
        return {
            "fs_play_hz": self.fs, "fs_rec_hz": self.fs_rec,
            "sweep_s": self.spec.dur, "sweep_hz": [self.spec.f1, self.spec.f2],
            "level_dbfs": self.spec.level_dbfs, "treble_relief_db": self.spec.treble_relief_db,
            "markers_found": int(np.sum(self.hits.ok)), "markers_total": int(len(self.hits.ok)),
            "drift_ppm": c.drift_ppm, "discontinuities": int(len(c.bad_intervals)),
            "marker_resid_rms_us": c.resid_rms_s * 1e6,
            "arrival_tilt_us_per_s": self.tilt_us_per_s, "arrival_step_us": self.step_us,
            "explained_pct": self.explained_pct,
            "snr_db": self.snr_db,
            "gate_ms": self.gate_ms, "valid_from_hz": self.valid_from_hz,
            "band_hz": [float(self.band[0]), float(self.band[1])],
            "flatness_db": self.flatness(),
            "waveform_match": self.match.correlation, "waveform_residual_db": self.match.residual_db,
            "waveform_inverted": self.match.inverted, "waveform_match_gated": self.match_gated.correlation,
            "hd2_1k_db": self.hd_at(2, 1000.0), "hd3_1k_db": self.hd_at(3, 1000.0), "thd_1k_db": thd_1k,
            "rec_peak_dbfs": float(lin_to_db(self.rec_peak)),
            "clipped": bool(self.rec_peak >= 0.999),
            "mic_calibration": mic_title(self.info) or "none",
            **self._pilot_summary(),
        }

    def _pilot_summary(self) -> dict:
        p = self.pilot
        if p is None:
            return {"pilot_hz": 0.0, "pilot_found": False, "timing_steps": []}
        steps = self.timing_steps()
        return {
            "pilot_hz": p.hz, "pilot_found": bool(p.found), "pilot_steady": bool(p.steady),
            "pilot_snr_db": p.snr_db, "pilot_level_dbfs": p.level_dbfs,
            "pilot_rate_ppm": p.rate_ppm, "pilot_scatter_us": p.scatter_us,
            "pilot_wander_span_us": p.wander_span_us, "pilot_level_span_db": p.level_span_db,
            # The markers' rate less the pilot's. Near zero when every step was found and undone the right way.
            "pilot_rate_gap_ppm": float(self.clock.drift_ppm - p.rate_ppm) if p.found else float("nan"),
            "timing_steps": steps, "timing_steps_unresolved": int(p.unresolved),
        }

    def timing_text(self) -> tuple[str, str]:
        """One line on single-sample steps for a readout, and how to take it: good, warn or dim."""
        p = self.pilot
        if p is None:
            return "not watched (no pilot)", "dim"
        if not p.found:
            return f"pilot not found ({p.snr_db:.0f} dB over noise)", "warn"
        if not p.steady:
            return (f"pilot unsteady, not used ({p.jumps_seen} jumps, scatter {p.scatter_us:.0f} us, level moved "
                    f"{p.level_span_db:.0f} dB): was the microphone or something near it moving?"), "bad"
        steps = self.timing_steps()
        gap = float(self.clock.drift_ppm - p.rate_ppm)
        doubt = (f"; markers and pilot differ by {gap:+.1f} ppm" if (steps or p.unresolved) and abs(gap) > PILOT_RATE_TOL_PPM
                 else "")
        # Wander worth a mention: more than a quarter of a sample, which a steady wired pair stays well under.
        wander = f"; clock wander of {p.wander_span_us:.0f} us followed" if p.wander_span_us > 5.0 else ""
        if not steps and not p.unresolved:
            return "none" + wander, "good"
        parts = []
        for s in steps:
            where = "outside the sweep" if s["sweep_hz"] is None else (
                f"{s['sweep_hz'] / 1000:.1f} kHz" if s["sweep_hz"] >= 1000 else f"{s['sweep_hz']:.0f} Hz")
            parts.append(f"{s['samples']:+d} at {where}" + (" (about)" if s["time_uncertain"] else ""))
        text = f"{len(steps)} repaired: " + ", ".join(parts) if steps else "none repaired"
        if p.unresolved:
            text += f"; {p.unresolved} jump{'s' if p.unresolved != 1 else ''} not a whole sample, left alone"
        return text + wander + doubt, "bad" if doubt else "warn"


def gated_response_db(report_or_ir, i0: int, fs: int, gate_ms: float) -> tuple[np.ndarray, float]:
    """Response of the speaker alone: the impulse response cut off gate_ms after the direct sound.

    Returns the curve on the log grid (NaN below the lowest frequency a gate
    of that length can resolve) and that frequency.
    """
    ir_full = report_or_ir.ir_full if hasattr(report_or_ir, "ir_full") else report_or_ir
    n = len(ir_full)
    pre = int(0.001 * fs)
    length = max(8, int(round(gate_ms * 1e-3 * fs)))
    seg = np.roll(ir_full, pre - i0)[: pre + length]
    w = _window(len(seg), pre, pre // 2, length, max(2, length // 3))
    spec = rfft(seg * w, NFFT)
    f = rfftfreq(NFFT, 1.0 / fs)
    grid = log_grid()
    db = 10.0 * np.log10(np.maximum(smooth_fractional_octave(f, np.abs(spec) ** 2, grid, 12), 1e-30))
    valid_from = 1500.0 / gate_ms  # 1.5 periods inside the gate
    db = np.where(grid >= valid_from, db, np.nan)
    return db, float(valid_from)


def sweep_match(ir_full: np.ndarray, i0: int, fs: int, band: tuple[float, float], gate_ms: float | None = None) -> WaveformMatch:
    """The waveform match of a sweep's impulse response: with the room, or only what arrives inside a gate."""
    if gate_ms is None:
        x = cut_out(ir_full, i0, fs)
    else:
        pre, length = int(round(PRE_S * fs)), max(8, int(round(gate_ms * 1e-3 * fs)))
        x = np.roll(ir_full, pre - i0)[: pre + length] * _window(pre + length, pre, pre // 2, length, max(2, length // 3))
    return waveform_match(x, fs, band, at=int(round(PRE_S * fs)))


def on_playback_clock(rec: np.ndarray, fs_rec: int, schedule: Schedule, pilot_hz: float = 0.0,
                      hidden: list[tuple[float, float]] = (), what: str = "sweep",
                      max_level_span_db: float = MAX_LEVEL_SPAN_DB,
                      ) -> tuple[np.ndarray, MarkerHits, ClockFit, PilotTrack | None]:
    """A recording put back on the clock it was played by, with the timing pilot taken out.

    `hidden` are the stretches, in playback time, where what is playing covers
    the pilot. Returns the recording, as long as the schedule and lined up
    with it, and what it was done with: markers, clock and pilot.
    """
    fs = schedule.fs
    hits = find_markers(rec, fs_rec, schedule.marker, fs, schedule.marker_starts(), schedule.marker_spec)
    seg_start = next(s for s in schedule.segments if s.kind == "music").start / fs
    if not (np.any(hits.ok & (hits.t_play < seg_start)) and np.any(hits.ok & (hits.t_play > seg_start))):
        raise ValueError(f"the markers before or after the {what} were not found: raise the level or reduce the noise")
    # One straight line through all the markers. They sit in two tight groups with the whole sweep
    # between them, so the line's slope, the clock rate, rests on that long baseline and is good
    # to a few ppm even when individual markers jitter by tens of microseconds.
    #
    # The usual test for dropped samples compares each gap between markers with the rate seen in
    # the others. Here that fails: the rate inside a group, over 0.6 s, is far too rough a
    # yardstick for a 10 s gap (it refused two good sweeps on 2026-12-20). So that test is
    # switched off here, and continuity is checked further down from the sweep itself.
    clock = fit_clock(hits, min_threshold_s=1.0)

    # The timing pilot, if the run was played with one: single samples the recording lost or
    # repeated show as jumps in its phase. Each is undone by giving the stretch after it its own
    # offset, and the clock's rate is fitted again with the steps taken out of the markers' times.
    pilot = None
    if pilot_hz > 0:
        # The pilot is judged from just before the first marker: what a long lead-in is there to
        # let pass (a link waking up, a clock settling) is not part of the measurement.
        first_marker = float(schedule.marker_starts()[0]) / fs
        span = (max(PILOT_FADE_S + 0.02, first_marker - 0.3), len(schedule.samples) / fs - PILOT_FADE_S - 0.02)

        def to_rec(t_play: float) -> float:
            return clock.offset_s + clock.ratio * t_play

        pilot = track_pilot(rec, fs_rec, pilot_hz, (to_rec(span[0]), to_rec(span[1])),
                            [(to_rec(a), to_rec(b)) for a, b in hidden], quiet_until=to_rec(0.0) - 0.05,
                            max_level_span_db=max_level_span_db)
        if pilot.found and pilot.steady:
            clock = _clock_with_steps(hits, pilot, fs_rec)
        if pilot.found and pilot.steady and pilot.steps:
            # The pilot's phase repeats every fs / f samples (4 at 12 kHz and 48 kHz), so a jump read
            # as one sample one way could be three the other. The markers tell: a step undone the
            # wrong way leaves the rate fitted to them off the pilot's own by 2 ppm or more.
            period = fs_rec / pilot_hz
            if abs(clock.drift_ppm - pilot.rate_ppm) > PILOT_RATE_TOL_PPM and abs(period - round(period)) < 0.02:
                for i, (t_step, n) in enumerate(pilot.steps):
                    other = replace(pilot, steps=[(ts, m - int(np.sign(m)) * int(round(period))) if k == i else (ts, m)
                                                  for k, (ts, m) in enumerate(pilot.steps)])
                    trial = _clock_with_steps(hits, other, fs_rec)
                    if abs(trial.drift_ppm - pilot.rate_ppm) < 0.5 * PILOT_RATE_TOL_PPM:
                        pilot, clock = other, trial
                        break

    # The recording on the playback timebase: after this the sweep in it has the length it was played with.
    if pilot is not None and pilot.found and pilot.steady and len(pilot.wander_t):
        # With the pilot's wander: each moment is read where the steady clock puts it, plus how far
        # behind that the recording was running just then.
        t_out = np.arange(len(schedule.samples)) / fs
        which = np.searchsorted(np.asarray(clock.run_starts_play)[1:], t_out, side="right")
        t_rec = np.asarray(clock.run_offsets)[which] + clock.ratio * t_out
        aligned = sinc_interp(rec, (t_rec + pilot.wander_at(t_rec)) * fs_rec,
                              cutoff=min(1.0, fs / (clock.ratio * fs_rec)))
    else:
        aligned = retime(rec, fs_rec, fs, len(schedule.samples), clock.ratio, clock.run_offsets, clock.run_starts_play)
    if pilot is not None and pilot.found:
        aligned = remove_pilot(aligned, fs, pilot_hz, hidden)  # it has done its work; what was played is analysed without it
    return aligned, hits, clock, pilot


def analyze_sweep(schedule: Schedule, spec: SweepSpec, rec: np.ndarray, fs_rec: int, info: dict | None = None,
                  gate_ms: float = 5.0, band: tuple[float, float] = (200.0, 8000.0)) -> SweepReport:
    rec = np.asarray(rec, dtype=np.float64)
    if rec.ndim == 2:
        rec = rec[:, 0]
    rec_peak = float(np.max(np.abs(rec))) if len(rec) else 0.0
    if rec_peak < 1e-6:
        raise ValueError("the recording is silent (digital zero): check that the microphone is not muted")
    # The microphone's own response comes out here, once, so that everything below is in terms of
    # the sound. The run's info carries the calibration; the peak above is the raw recording's,
    # since clipping is a matter of what the converter saw.
    mic = MicCalibration.from_info(info)
    if mic is not None:
        rec = mic.remove_from(rec, fs_rec)
    fs = schedule.fs
    # The stretch of the sweep that passes through the pilot's frequency hides it.
    seg = next(s for s in schedule.segments if s.kind == "music")
    hidden = []
    if spec.pilot_hz > 0:
        lo, hi = spec.pilot_hz - PILOT_GUARD_HZ, min(spec.pilot_hz + PILOT_GUARD_HZ, spec.f2)
        if spec.f1 < lo < spec.f2:
            hidden = [(seg.start / fs + spec.rate * float(np.log(lo / spec.f1)),
                       seg.start / fs + spec.rate * float(np.log(hi / spec.f1)) + PILOT_TAIL_S)]
    aligned, hits, clock, pilot = on_playback_clock(rec, fs_rec, schedule, spec.pilot_hz, hidden, "sweep")
    # The sweep alone, as it was played: with a pilot the schedule holds their sum.
    x = _build(fs, spec)[1] if spec.pilot_hz > 0 else schedule.samples[seg.start : seg.start + seg.length]
    tail = int((GAP_S - 0.1) * fs)  # the room's tail after the sweep, stopping short of the closing markers
    y = aligned[seg.start : seg.start + seg.length + tail]

    # Deconvolution. The division is only meaningful where the sweep has energy, so it is tapered to
    # nothing outside the swept range; a small constant keeps the division finite.
    nfft = next_fast_len(2 * seg.length + tail)
    ff = rfftfreq(nfft, 1.0 / fs)
    X, Y = rfft(x, nfft), rfft(y, nfft)
    inside = (ff >= spec.f1) & (ff <= spec.f2)
    eps = (1e-3 * float(np.median(np.abs(X[inside])))) ** 2
    lo_edge = np.clip(np.log(np.maximum(ff, 1e-9) / (spec.f1 * 0.8)) / np.log(1.25), 0.0, 1.0)
    hi_edge = np.clip((0.5 * fs * 0.98 - ff) / max(0.5 * fs * 0.98 - spec.f2, 1.0), 0.0, 1.0)
    taper = (0.5 - 0.5 * np.cos(np.pi * lo_edge)) * (0.5 - 0.5 * np.cos(np.pi * hi_edge))
    H = taper * Y * np.conj(X) / (np.abs(X) ** 2 + eps)
    ir_full = irfft(H, nfft)

    # The direct sound: the largest peak near zero delay (the markers have already removed the path delay).
    near = np.concatenate([np.arange(nfft - int(0.02 * fs), nfft), np.arange(0, int(0.05 * fs))])
    env_near = np.abs(hilbert(ir_full[near]))
    i0 = int(near[int(np.argmax(env_near))])
    peak = float(np.max(env_near))

    # Continuity, from the sweep itself. Each frequency was played at its own moment, so the
    # direct sound's arrival time in each band is the delay at that moment of the run. With the
    # right clock rate and nothing dropped it is the same in every band, give or take the
    # speaker's own differences. A wrong rate tilts it; a break puts a step in it.
    t_in_sweep, arrival = _band_arrivals(ir_full, i0, fs, spec)
    tilt_us_per_s = float(np.polyfit(t_in_sweep, arrival, 1)[0] * 1e6) if len(arrival) >= 3 else 0.0
    step_us = 0.0
    for k in range(2, len(arrival) - 1):
        step_us = max(step_us, abs(float(np.mean(arrival[k:]) - np.mean(arrival[:k]))) * 1e6)

    # Noise ahead of the direct sound, in a stretch that holds no harmonic: after the second
    # harmonic's own tail has died away and before the direct sound.
    adv2 = spec.advance(2)
    len2 = min(0.3, 0.5 * adv2)  # window given to the second harmonic
    n_len = max(int(0.01 * fs), int(min(0.3, adv2 - len2 - 0.05) * fs))
    noise_at = i0 - int(round((adv2 - len2 - 0.02) * fs))
    noise_seg = np.roll(ir_full, -noise_at)[:n_len]
    snr_db = float(20.0 * np.log10(peak / (np.sqrt(np.mean(noise_seg**2)) + 1e-30)))

    # A pilot that stood still, and whose own rate agrees with the markers', has watched the timing
    # through the whole run far more closely than these band arrivals can: it would have shown a
    # single lost sample. Then the figures above are the speaker's own delay differences (a small
    # speaker's are large near its lower limit) and the run is not refused for them.
    watched = (pilot is not None and pilot.found and pilot.steady
               and abs(clock.drift_ppm - pilot.rate_ppm) <= PILOT_RATE_TOL_PPM)
    if not watched and (abs(tilt_us_per_s) > MAX_TILT_US_PER_S or step_us > MAX_STEP_US):
        moving = (" The timing pilot was unsteady as well: was the microphone, or something near it, moving?"
                  if pilot is not None and pilot.found and not pilot.steady else "")
        if snr_db < MIN_SNR_FOR_CONTINUITY_DB:  # said first: in noise this deep the pilot reads unsteady too
            # Arrival times read from a sweep that barely clears the noise are noise themselves.
            # Blaming lost samples would send the user after the wrong fault (it did, 2026-12-23).
            raise ValueError(
                f"the sweep is too quiet to analyse: the direct sound is only {snr_db:.0f} dB over the noise "
                f"(recording peak {lin_to_db(rec_peak):.0f} dBFS). Raise the level or the volume, move the microphone "
                "closer, or quieten the room, and repeat the run")
        raise ValueError(
            "the sweep does not line up with itself "
            f"(arrival tilts by {tilt_us_per_s:+.0f} us per second, largest step {step_us:.0f} us): "
            + ("the delay changed during the sweep, so it cannot be analysed: repeat the run with nothing moving." + moving
               if moving else
               "samples were probably dropped or inserted during the sweep, so it cannot be analysed: repeat the run"))

    # Display: 5 ms before to 300 ms after the direct sound.
    pre, post = int(0.005 * fs), int(0.300 * fs)
    view = np.roll(ir_full, pre - i0)[: pre + post]
    t_ms = (np.arange(len(view)) - pre) / fs * 1e3
    etc_db = 20.0 * np.log10(np.maximum(np.abs(hilbert(view)), 1e-12) / peak)

    # Response with the room, on the same footing as a music run's standard model.
    f = rfftfreq(NFFT, 1.0 / fs)
    p1 = int(0.002 * fs)
    room_len = int(ROOM_MS * 1e-3 * fs)
    room_seg = np.roll(ir_full, p1 - i0)[: p1 + room_len]
    h_room = rfft(room_seg * _window(len(room_seg), p1, p1 // 2, room_len, room_len // 4), NFFT)
    grid = log_grid()
    room_db = 10.0 * np.log10(np.maximum(smooth_fractional_octave(f, np.abs(h_room) ** 2, grid, 12), 1e-30))
    swept = (grid >= spec.f1 * 1.2) & (grid <= spec.f2 / 1.05)
    room_db = np.where(swept, room_db, np.nan)
    gated_db, valid_from = gated_response_db(ir_full, i0, fs, gate_ms)
    gated_db = np.where(swept, gated_db, np.nan)

    # Harmonics. The n-th lands L*ln(n) ahead of the direct sound. Each is cut out with a window that
    # stops short of the next one down, and compared with the fundamental seen through an equal window.
    def spectrum_power(start: int, length: int) -> np.ndarray:
        s = np.roll(ir_full, p1 - start)[: p1 + length]
        return np.abs(rfft(s * _window(len(s), p1, p1 // 2, length, length // 4), NFFT)) ** 2

    hd_f = grid[(grid >= max(spec.f1 * 2.0, 40.0)) & (grid <= spec.f2 / 2.0)]
    hd_db: dict[int, np.ndarray] = {}
    total = np.zeros(len(hd_f))
    hd_noise_db = np.full(len(hd_f), np.nan)
    amp0 = spec.amplitude(hd_f)
    for n in HARMONICS:
        gap = spec.advance(n) - spec.advance(n - 1)
        length = int((len2 if n == 2 else min(0.3, 0.8 * gap)) * fs)
        if length < int(0.02 * fs):
            continue
        fund = smooth_fractional_octave(f, spectrum_power(i0, length), hd_f, 6) * amp0**2
        fund_noise = smooth_fractional_octave(f, spectrum_power(noise_at, min(length, n_len)), hd_f, 6) * amp0**2
        harm_f = hd_f * n
        # Stop short of the top of the sweep: there the division is tapered off and reads wildly.
        # And only where the fundamental itself stands 10 dB clear of the noise: a ratio to a
        # fundamental the speaker barely produces (deep bass from a small speaker) means nothing.
        ok = (harm_f <= 0.8 * spec.f2) & (fund > 10.0 * fund_noise)
        g_n = smooth_fractional_octave(f, spectrum_power(i0 - int(round(spec.advance(n) * fs)), length), harm_f, 6)
        ratio = g_n * spec.amplitude(harm_f) ** 2 / np.maximum(fund, 1e-30)
        hd_db[n] = np.where(ok, 10.0 * np.log10(np.maximum(ratio, 1e-30)), np.nan)
        total += np.where(ok, ratio, 0.0)
        if n == 2:
            g_noise = smooth_fractional_octave(f, spectrum_power(noise_at, min(length, n_len)), harm_f, 6)
            noise_ratio = g_noise * spec.amplitude(harm_f) ** 2 / np.maximum(fund, 1e-30)
            hd_noise_db = np.where(ok, 10.0 * np.log10(np.maximum(noise_ratio, 1e-30)), np.nan)
    thd_db = np.where(total > 0, 10.0 * np.log10(np.maximum(total, 1e-30)), np.nan)

    # How much of the recording the linear response accounts for, inside the band. A stream that
    # loses audio, or a badly overdriven speaker, shows here.
    lin_len = int(0.8 * fs)
    lin_seg = np.zeros(nfft)
    seg_view = np.roll(ir_full, p1 - i0)[: p1 + lin_len] * _window(p1 + lin_len, p1, p1 // 2, lin_len, lin_len // 8)
    lin_seg[: p1 + lin_len] = seg_view
    # The cut-out response goes back where it was found, at i0, not at zero delay. The markers put
    # the direct sound within a sample or two of zero, and for a while this line assumed exactly
    # zero: one sample off cost 6 points of Explained and two cost 24, all of it at high
    # frequencies, with nothing wrong in the recording (LRS+ sweeps of 2026-12-20 read 93 %, a
    # Bluetooth speaker 76 %).
    y_lin = irfft(X * rfft(np.roll(lin_seg, i0 - p1), nfft), nfft)[: len(y)]
    sos = butter(4, [band[0], band[1]], btype="band", fs=fs, output="sos")
    yb, eb = sosfiltfilt(sos, y), sosfiltfilt(sos, y - y_lin)
    explained = 100.0 * (1.0 - float(np.sum(eb**2)) / max(float(np.sum(yb**2)), 1e-30))

    return SweepReport(
        schedule=schedule, spec=spec, fs=fs, fs_rec=fs_rec, hits=hits, clock=clock,
        t_ms=t_ms, ir=view / peak, etc_db=etc_db, ir_full=ir_full, i0=i0,
        f=f, h_room=h_room, grid=grid, room_db=room_db, gated_db=gated_db,
        gate_ms=float(gate_ms), valid_from_hz=valid_from,
        hd_f=hd_f, hd_db=hd_db, thd_db=thd_db, hd_noise_db=hd_noise_db,
        explained_pct=explained, snr_db=snr_db, rec_peak=rec_peak, band=band, info=dict(info or {}),
        tilt_us_per_s=tilt_us_per_s, step_us=step_us, pilot=pilot,
        match=sweep_match(ir_full, i0, fs, band), match_gated=sweep_match(ir_full, i0, fs, band, gate_ms),
    )


def _clock_with_steps(hits: MarkerHits, pilot: PilotTrack, fs_rec: int) -> ClockFit:
    """The clock once the pilot's steps are known: one rate, and an offset for each stretch between steps.

    The markers' times are first put back to where they would be had nothing
    been lost, and the line is fitted through those. A step left in would
    have gone into the rate: one sample across a 10 s sweep reads as 2 ppm.
    """
    # The pilot's wander comes off as well: the line is then the steady clock the wander is about.
    whole = replace(hits, t_rec=hits.t_rec + pilot.lost_before(hits.t_rec) / fs_rec - pilot.wander_at(hits.t_rec))
    c = fit_clock(whole, min_threshold_s=1.0)
    a, b = c.offset_s, c.ratio
    offsets, starts, lost = [a], [-np.inf], 0.0
    for t_step, n in pilot.steps:
        starts.append((t_step + lost / fs_rec - a) / b)  # where the step falls on the playback timebase
        lost -= n
        offsets.append(a - lost / fs_rec)
    return replace(c, run_offsets=np.asarray(offsets), run_starts_play=np.asarray(starts))


def regate(report: SweepReport, gate_ms: float) -> None:
    """Change the gate of a report in place, without analysing the recording again."""
    db, valid_from = gated_response_db(report.ir_full, report.i0, report.fs, gate_ms)
    swept = (report.grid >= report.spec.f1 * 1.2) & (report.grid <= report.spec.f2 / 1.05)
    report.gated_db = np.where(swept, db, np.nan)
    report.gate_ms, report.valid_from_hz = float(gate_ms), valid_from
    report.match_gated = sweep_match(report.ir_full, report.i0, report.fs, report.band, gate_ms)


def save_sweep_capture(folder: Path, spec: SweepSpec, fs: int, rec: np.ndarray, fs_rec: int,
                       summary: dict, info: dict) -> Path:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"sweep_{datetime.now().strftime('%Y%m%d_%H%M%S')}.npz"
    np.savez_compressed(
        path, kind="sweep", sweep_spec=json.dumps(asdict(spec)), fs=fs,
        rec=np.asarray(rec, dtype=np.float32), fs_rec=fs_rec,
        summary=json.dumps(summary), info=json.dumps(info, default=str),
    )
    return path


def load_sweep_capture(path: Path, gate_ms: float = 5.0, band: tuple[float, float] = (200.0, 8000.0)) -> SweepReport:
    d = np.load(Path(path), allow_pickle=False)
    spec = SweepSpec(**json.loads(str(d["sweep_spec"])))
    fs = int(d["fs"])
    info = json.loads(str(d["info"]))
    info["loaded_from"] = str(path)
    return analyze_sweep(build_sweep_schedule(fs, spec), spec, d["rec"], int(d["fs_rec"]), info, gate_ms, band)
