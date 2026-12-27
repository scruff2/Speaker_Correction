"""Distortion correction: measure what a speaker adds of its own, and take it out of the signal beforehand.

The linear correction (correct.py) evens out how loud each frequency is. It
cannot touch distortion: tones that were not in the music, made by the speaker
because its panel or cone does not move in proportion to the signal.

The model
---------
The speaker is taken to be linear except for an unwanted signal e, which acts
as if it had been added to what was played:

    sound = H1 applied to (x + e),   e = Q2 applied to u2  +  Q3 applied to u3
    d  = D applied to x              how far the panel moves: below its resonance in step with
                                     the signal, above it less and less
    u2 = d * (mix * d + (1 - mix) * x),   u3 = d * d * (mix3 * d + (1 - mix3) * x)

Distortion of a panel or a cone comes from how far it has moved: the force of
the magnets and the stiffness of the suspension change along the way. Force
that depends on position gives d * x, stiffness gives d * d, and `mix` says how
much of each (below 0 or above 1 where the two work against each other). Q2 and
Q3 are measured, not assumed. Below the lowest harmonic of the sweep they are
held at their lowest measured value: a force acts alike at every frequency, and
that is where the third order squashes the bass notes themselves.

If e is known, it can be subtracted from x before it is played. What is
subtracted makes a little distortion of its own, so the subtraction is repeated
until it holds.

What this rests on
------------------
* The harmonic is compared with the fundamental *at the same frequency*: the
  second harmonic of 60 Hz with the response at 120 Hz. The room and the
  microphone's response act alike on both, and drop out. What does not drop
  out is distortion the microphone makes itself.
* A sweep alone cannot tell D: any D fits the harmonics of single tones.
  Pairs of tones (the probe) do: how strong their sum and difference tones are
  depends on how far each of the two moves the panel.
* Distortion depends on the level at the speaker. A model holds for the volume
  setting it was measured at. `volume_db` moves it to another one, by the rule
  that a second-order product rises 2 dB per dB. Beyond the largest movement
  measured the correction levels off, at REACH times that movement.
* Undoing the squashing of loud bass moves the panel further. That is allowed
  up to the movement the test itself made. Beyond it the corrected signal may
  not move the panel more than MORE_DB further than the plain one would.
* A model that does not explain the pairs of tones is not used. That is also
  how a distorting microphone gives itself away: its distortion follows the
  sound, not the panel's movement.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
from scipy.optimize import minimize
from scipy.signal import resample_poly

from .correct import smooth_fractional_octave
from .mic_cal import MicCalibration
from .music import build_music_schedule
from .signals import MarkerSpec, Schedule, db_to_lin, lin_to_db
from .spl import SplScale
from .sweep import (DEFAULT_PILOT_DBFS, DEFAULT_PILOT_HZ, MARKER_DBFS, MAX_SWEEP_DBFS, SweepSpec, _window, on_playback_clock,
                    pilot_signal, sweep_signal)

F_LO, F_HI = 30.0, 2400.0  # the sweep; what is above F_HI is left alone
BASE_HZ = 1100.0  # what is above this takes no part in making distortion here
PAIRS = ((53.0, 83.0), (61.0, 271.0), (71.0, 613.0), (97.0, 181.0))  # Hz; no sum or difference falls on another
PROBE_S, PROBE_GAP_S, TAIL_S = 2.5, 0.3, 1.6
WINDOW_S = 0.55  # of each harmonic's impulse response
REACH = 1.6  # movement is corrected up to this many times the largest that was measured
ROUNDS = 5  # of subtracting; each leaves about the distortion's own share of what was left
MIX_LIMITS = (-3.0, 4.0)
MORE_DB = 2.0  # worked out as if nothing were squashed, so the real figure is smaller
MAX_PROBE_ERROR = 0.3  # a model that leaves more of the sum and difference tones unexplained is not used
MAX_E = 0.5  # what is subtracted may not pass this share of the signal's own peak
BANDS = ((40.0, 60.0), (60.0, 100.0), (100.0, 200.0), (200.0, 500.0))


@dataclass(frozen=True)
class TestSpec:
    __test__ = False  # not a pytest class
    level_dbfs: float = -26.0
    dur: float = 10.0
    lead_in_s: float = 0.5
    pilot_dbfs: float = DEFAULT_PILOT_DBFS

    def __post_init__(self):
        if self.level_dbfs > MAX_SWEEP_DBFS + 1e-9:
            raise ValueError(f"level {self.level_dbfs:.0f} dBFS is above the limit of {MAX_SWEEP_DBFS:.0f} dBFS")
        if not 6.0 <= self.dur <= 30.0:
            raise ValueError("the sweep must last between 6 and 30 seconds: shorter ones let the harmonics run together")

    @property
    def sweep(self) -> SweepSpec:
        return SweepSpec(f1=F_LO, f2=F_HI, dur=self.dur, level_dbfs=self.level_dbfs, treble_relief_db=0.0,
                         pilot_hz=DEFAULT_PILOT_HZ, pilot_dbfs=self.pilot_dbfs, lead_in_s=self.lead_in_s)


def test_signal(fs: int, spec: TestSpec = TestSpec()) -> np.ndarray:
    """The sweep, a pause for the room to die away, and the pairs of tones, each pair as loud at its peak as the sweep."""
    parts = [sweep_signal(fs, spec.sweep), np.zeros(int(round(TAIL_S * fs)))]
    n = int(round(PROBE_S * fs))
    t = np.arange(n) / fs
    r = int(0.1 * fs)
    ramp = np.ones(n)
    ramp[:r] = 0.5 - 0.5 * np.cos(np.pi * np.arange(r) / r)
    ramp[-r:] = ramp[:r][::-1]
    for a, b in PAIRS:
        parts += [0.5 * db_to_lin(spec.level_dbfs) * (np.sin(2 * np.pi * a * t) + np.sin(2 * np.pi * b * t)) * ramp,
                  np.zeros(int(round(PROBE_GAP_S * fs)))]
    return np.concatenate(parts)


test_signal.__test__ = False


def _probe_spans(spec: TestSpec) -> list[tuple[float, float]]:
    """The steady part of each pair, in seconds from the start of the test signal."""
    t0 = spec.dur + TAIL_S
    return [(t0 + k * (PROBE_S + PROBE_GAP_S) + 0.5, t0 + k * (PROBE_S + PROBE_GAP_S) + PROBE_S - 0.15) for k in range(len(PAIRS))]


def _products(a: float, b: float) -> list[float]:
    """Sum and difference tones of a pair, second and third order, inside what is measured."""
    return [f for f in (b - a, b + a, b - 2 * a, b + 2 * a, 2 * b - a, 2 * b + a) if 40.0 <= f <= 0.9 * F_HI
            and min(abs(f - g) for g in (a, b, 2 * a, 2 * b, 3 * a, 3 * b)) > 4.0]


def build_schedule(fs: int, spec: TestSpec = TestSpec(), model: "DistortionModel | None" = None) -> Schedule:
    """The test signal between markers, with the timing pilot; through `model` first, if one is given."""
    x = test_signal(fs, spec)
    if model is not None:
        y, _ = model.apply(x, fs)
        if np.max(np.abs(y)) > db_to_lin(MAX_SWEEP_DBFS + 3.0):
            raise ValueError("this model would raise the test signal above the level limit: measure again at a lower volume")
        x = y
    sched = build_music_schedule(x, fs, gap=1.0, marker_spec=MarkerSpec(level_dbfs=MARKER_DBFS), lead_in=spec.lead_in_s)
    sched.samples = sched.samples + pilot_signal(len(sched.samples), fs, spec.sweep)
    return sched


def _low_rate(x: np.ndarray, fs: int) -> tuple[np.ndarray, float]:
    """The signal at about 6 kHz, where all of this takes place."""
    k = max(1, int(round(fs / 6000)))
    return resample_poly(x, 1, k), fs / k


def _filter(x: np.ndarray, fs: float, response) -> np.ndarray:
    """x through a response given as a function of frequency; what rings on past the end is cut off."""
    n = next_fast_len(len(x) + int(1.0 * fs), real=True)
    return irfft(rfft(x, n) * response(rfftfreq(n, 1.0 / fs)), n)[: len(x)]


def _below(f: np.ndarray, hz: float) -> np.ndarray:
    """1 below hz, falling to 0 a third of an octave higher."""
    u = np.clip(3.0 * np.log2(np.maximum(f, 1e-6) / hz), 0.0, 1.0)
    return 0.5 + 0.5 * np.cos(np.pi * u)


def movement(f: np.ndarray, f0: float, q: float) -> np.ndarray:
    """D: how far the panel moves for a unit signal, 1 far below its resonance f0."""
    r = f / f0
    return 1.0 / (1.0 - r * r + 1j * r / q)


def sources(x: np.ndarray, fs: float, f0: float, q: float, mix: float, mix3: float, d_max: float = np.inf):
    """u2, u3 and the movement d of a signal at the low rate. Movement
    beyond `d_max` counts for less and less, up to REACH times as much."""
    d = _filter(x, fs, lambda f: movement(f, f0, q) * _below(f, BASE_HZ))
    base = _filter(x, fs, lambda f: _below(f, BASE_HZ)) if (mix, mix3) != (1.0, 1.0) else 0.0
    dl = d
    if np.isfinite(d_max):
        room, over = (REACH - 1.0) * d_max, np.maximum(np.abs(d) - d_max, 0.0)
        dl = np.sign(d) * (np.minimum(np.abs(d), d_max) + room * np.tanh(over / room))
    return dl * (mix * dl + (1.0 - mix) * base), dl * dl * (mix3 * dl + (1.0 - mix3) * base), d


@dataclass
class DistortionModel:
    f0: float  # resonance of the movement filter, Hz
    q: float
    mix: float  # 1: from the movement alone (stiffness); 0: movement times signal (force)
    mix3: float  # the same for the third order
    grid: np.ndarray  # frequencies of Q2 and Q3, Hz
    q2: np.ndarray  # complex
    q3: np.ndarray
    d_max: float  # largest movement in the measurement
    level_dbfs: float  # of the test it was measured with
    probe_error: float  # share of the sum and difference tones the model leaves unexplained (power, 0 to 1)
    label: str = ""
    created: str = ""
    info: dict = field(default_factory=dict)
    path: str = ""

    def _q(self, values: np.ndarray, f: np.ndarray) -> np.ndarray:
        lf = np.log(np.maximum(f, 1e-6))
        g = np.log(self.grid)
        return np.interp(lf, g, values.real, 0.0, 0.0) + 1j * np.interp(lf, g, values.imag, 0.0, 0.0)

    def added(self, x: np.ndarray, fs: float, gain: float = 1.0, d_max: float = np.inf) -> np.ndarray:
        """e: what the speaker adds to a signal at the low rate, referred to its input."""
        u2, u3, _ = sources(gain * x, fs, self.f0, self.q, self.mix, self.mix3, d_max)
        return (_filter(u2, fs, lambda f: self._q(self.q2, f)) + _filter(u3, fs, lambda f: self._q(self.q3, f))) / gain

    def apply(self, x: np.ndarray, fs: int, volume_db: float = 0.0) -> tuple[np.ndarray, dict]:
        """The signal with the speaker's distortion taken out beforehand, and how far it went.

        `volume_db` is how much louder (+) or quieter (-) the volume control
        will be than it was when the model was measured.
        """
        x = np.asarray(x, dtype=np.float64)
        gain = db_to_lin(volume_db)
        low, fl = _low_rate(x, fs)
        cap = MAX_E * float(np.max(np.abs(low))) if len(low) else 0.0

        def moves(v):
            return np.abs(sources(gain * v, fl, self.f0, self.q, self.mix, self.mix3)[2])

        e = np.zeros_like(low)
        for _ in range(ROUNDS):
            e = np.clip(self.added(low - e, fl, gain, self.d_max), -cap, cap)
        before = float(np.max(moves(low))) if len(low) else 0.0
        allowed = max(self.d_max, before * db_to_lin(MORE_DB))
        share, d = 1.0, moves(low - e)
        while len(d) and np.max(d) > allowed and share > 0:
            share = round(share - 0.1, 1)
            d = moves(low - share * e)
        e = share * e
        up = resample_poly(e, int(round(fs / fl)), 1)[: len(x)]
        power = float(np.sum(low**2))
        return x - np.pad(up, (0, len(x) - len(up))), {
            "share": share,  # of the correction that was applied
            "beyond_measured_pct": 100.0 * float(np.mean(d > self.d_max)) if len(d) else 0.0,
            "movement_db": 20 * np.log10(max(before, 1e-12) / self.d_max),  # largest, against the largest measured
            "correction_db": 10.0 * np.log10(float(np.sum(e**2)) / power) if power > 0 and np.any(e) else -np.inf,
        }

    @property
    def title(self) -> str:
        return f"{self.label or 'no label'}  ({self.created[:16]}, {self.level_dbfs:.0f} dBFS)"

    @property
    def trusted(self) -> bool:
        return self.probe_error <= MAX_PROBE_ERROR

    def save(self, folder: Path) -> Path:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"distortion_{datetime.now().strftime('%Y%m%d_%H%M%S')}.npz"
        meta = {k: getattr(self, k) for k in ("f0", "q", "mix", "mix3", "d_max", "level_dbfs", "probe_error", "label", "created", "info")}
        np.savez_compressed(path, kind="distortion", grid=self.grid, q2=self.q2, q3=self.q3, meta=json.dumps(meta, default=str))
        self.path = str(path)
        return path

    @staticmethod
    def load(path: Path) -> "DistortionModel":
        with np.load(Path(path), allow_pickle=False) as d:
            if "kind" not in d.files or str(d["kind"]) != "distortion":
                raise ValueError(f"{Path(path).name} does not hold a distortion model")
            return DistortionModel(grid=d["grid"], q2=d["q2"], q3=d["q3"], path=str(path), **json.loads(str(d["meta"])))


@dataclass
class Distortion:
    """What one playing of the test showed."""

    spec: TestSpec
    fs: float  # the low rate
    y: np.ndarray  # the recording on the playback clock, from the start of the test signal
    f: np.ndarray  # fundamental, Hz
    hd_db: dict  # harmonic number -> level relative to the fundamental, both as they arrive at the microphone
    own_db: dict  # the same with the harmonic and the fundamental compared at the harmonic's frequency: room and mic drop out
    noise_db: np.ndarray  # what noise alone would read as 2nd harmonic
    products_db: list  # for each pair: (f1, f2, level of its sum and difference tones relative to the two tones)
    drift_ppm: float
    rec_peak: float
    tone_dbfs: np.ndarray | None = None  # the fundamental's rms level at the microphone, on f
    scale: SplScale | None = None  # what that is in dB SPL

    def tone_spl(self, lo: float, hi: float) -> float:
        if self.scale is None or self.tone_dbfs is None:
            return float("nan")
        return float(np.median(self.tone_dbfs[(self.f >= lo) & (self.f < hi)])) + self.scale.offset_db

    def band(self, lo: float, hi: float, n: int, own: bool = False) -> float:
        v = (self.own_db if own else self.hd_db)[n][(self.f >= lo) & (self.f < hi)]
        v = v[np.isfinite(v)]
        return float(np.median(v)) if len(v) else float("nan")


class _Lab:
    """The impulse responses one test gives, for the recording and for signals worked out from what was played."""

    def __init__(self, spec: TestSpec, fs_play: int):
        self.spec = spec
        self.x, self.fs = _low_rate(test_signal(fs_play, spec), fs_play)
        self.n = int(round((spec.dur + TAIL_S) * self.fs))
        self.nfft = next_fast_len(2 * self.n, real=True)
        ff = rfftfreq(self.nfft, 1.0 / self.fs)
        X = rfft(self.x[: self.n], self.nfft)
        inside = (ff >= F_LO) & (ff <= F_HI)
        eps = (1e-3 * float(np.median(np.abs(X[inside])))) ** 2
        edge = np.clip(np.log(np.maximum(ff, 1e-9) / (0.8 * F_LO)) / np.log(1.25), 0.0, 1.0)
        self.divide = (0.5 - 0.5 * np.cos(np.pi * edge)) * _below(ff, F_HI) * np.conj(X) / (np.abs(X) ** 2 + eps)
        self.nspec = 1 << 15
        self.f = rfftfreq(self.nspec, 1.0 / self.fs)
        self.grid = 2.0 ** np.arange(np.log2(F_LO * 1.1), np.log2(F_HI * 0.9), 1.0 / 24)

    def ir(self, y: np.ndarray) -> np.ndarray:
        return irfft(rfft(y[: self.n], self.nfft) * self.divide, self.nfft)

    def advance(self, n: float) -> int:
        return int(round(self.spec.sweep.advance(n) * self.fs))

    def part(self, ir: np.ndarray, start: int) -> np.ndarray:
        """The spectrum of a WINDOW_S stretch of an impulse response from `start`, its phase counted from there."""
        pre, length = int(0.02 * self.fs), int(WINDOW_S * self.fs)
        s = np.roll(ir, pre - start)[: pre + length] * _window(pre + length, pre, pre, length, length // 4)
        S = rfft(s, self.nspec)
        return S * np.exp(2j * np.pi * self.f * pre / self.fs)

    def smooth(self, v: np.ndarray, at: np.ndarray, fraction: int) -> np.ndarray:
        out = smooth_fractional_octave(self.f, v.real, at, fraction)
        return out + 1j * smooth_fractional_octave(self.f, v.imag, at, fraction) if np.iscomplexobj(v) else out

    def tone(self, y: np.ndarray, span: tuple[float, float], hz: float) -> complex:
        a, b = (int(round(t * self.fs)) for t in span)
        w = np.hanning(b - a)
        return complex(2.0 * np.sum(y[a:b] * w * np.exp(-2j * np.pi * hz * np.arange(a, b) / self.fs)) / np.sum(w))


def analyze(schedule: Schedule, spec: TestSpec, rec: np.ndarray, fs_rec: int, info: dict | None = None) -> Distortion:
    """Distortion as measured by one playing of the test, plain or corrected."""
    rec = np.asarray(rec, dtype=np.float64)
    rec = rec[:, 0] if rec.ndim == 2 else rec
    peak = float(np.max(np.abs(rec))) if len(rec) else 0.0
    if peak < 1e-6:
        raise ValueError("the recording is silent (digital zero): check that the microphone is not muted")
    if peak >= 0.999:
        raise ValueError("the recording is clipped, and clipping is distortion: lower the volume or the microphone's gain")
    mic = MicCalibration.from_info(info)
    if mic is not None:
        rec = mic.remove_from(rec, fs_rec)
    aligned, _, clock, pilot = on_playback_clock(rec, fs_rec, schedule, DEFAULT_PILOT_HZ, (), "test")
    if pilot is not None and pilot.found and not pilot.steady:
        raise ValueError("the timing pilot was unsteady: something moved, or the microphone or the speaker distorts heavily. "
                         "Repeat the run with nothing moving; if it stays, lower the volume")
    seg = next(s for s in schedule.segments if s.kind == "music")
    lab = _Lab(spec, schedule.fs)
    y, _ = _low_rate(aligned[seg.start : seg.start + seg.length], schedule.fs)
    ir = lab.ir(y)
    g = lab.grid
    i0 = 0  # the markers have put the direct sound at zero delay
    p1 = np.abs(lab.part(ir, i0)) ** 2
    noise = np.abs(lab.part(ir, i0 - int(0.75 * lab.fs))) ** 2
    fund, fund_noise = lab.smooth(p1, g, 6), lab.smooth(noise, g, 6)
    hd, own, noise_db = {}, {}, None
    for n in (2, 3):
        pn = np.abs(lab.part(ir, i0 - lab.advance(n))) ** 2
        ok = (n * g <= 0.95 * F_HI) & (fund > 10.0 * fund_noise)
        level = lab.smooth(pn, np.minimum(n * g, F_HI), 6)
        hd[n] = np.where(ok, 10 * np.log10(np.maximum(level / fund, 1e-30)), np.nan)
        own[n] = np.where(ok, 10 * np.log10(np.maximum(level / np.maximum(lab.smooth(p1, np.minimum(n * g, F_HI), 6), 1e-30), 1e-30)), np.nan)
        if n == 2:
            noise_db = np.where(ok, 10 * np.log10(np.maximum(lab.smooth(noise, np.minimum(2 * g, F_HI), 6) / fund, 1e-30)), np.nan)
    prods = []
    for span, (a, b) in zip(_probe_spans(spec), PAIRS):
        tones = sum(abs(lab.tone(y, span, f)) ** 2 for f in (a, b))
        extra = sum(abs(lab.tone(y, span, f)) ** 2 for f in _products(a, b))
        prods.append((a, b, float(10 * np.log10(max(extra, 1e-30) / max(tones, 1e-30)))))
    return Distortion(spec=spec, fs=lab.fs, y=y, f=g, hd_db=hd, own_db=own, noise_db=noise_db, products_db=prods,
                      drift_ppm=clock.drift_ppm, rec_peak=peak, scale=SplScale.from_info(info),
                      tone_dbfs=10 * np.log10(np.maximum(fund, 1e-30)) + spec.level_dbfs - 10 * np.log10(2.0))


def fit_model(rep: Distortion, fs_play: int, label: str = "", info: dict | None = None) -> DistortionModel:
    """The model that explains a plain playing of the test."""
    lab = _Lab(rep.spec, fs_play)
    ir = lab.ir(rep.y)
    adv = {n: lab.advance(n) for n in (2, 3)}
    Y1, Y2, Y3 = lab.part(ir, 0), lab.part(ir, -adv[2]), lab.part(ir, -adv[3])
    noise = lab.smooth(np.abs(lab.part(ir, -int(0.75 * lab.fs))) ** 2, lab.grid, 3)
    X1 = lab.part(lab.ir(lab.x), 0)
    spans = _probe_spans(rep.spec)
    lines = [(span, f) for span, (a, b) in zip(spans, PAIRS) for f in _products(a, b)]
    heard = np.array([lab.tone(rep.y, s, f) for s, f in lines])
    usable = np.abs(X1) > 0.3 * np.median(np.abs(X1[(lab.f > 2 * F_LO) & (lab.f < F_HI / 2)]))

    def ratio(Y, P, top_order):
        """Y / P, each frequency counting by how strongly it was heard, and less where it does not clear the noise."""
        num, den = lab.smooth(Y * np.conj(P), lab.grid, 3), lab.smooth(np.abs(P) ** 2, lab.grid, 3)
        clear = np.clip(1.0 - 2.0 * noise / np.maximum(lab.smooth(np.abs(Y) ** 2, lab.grid, 3), 1e-30), 0.0, 1.0)
        out = num / np.maximum(den, 1e-30) * clear
        # No fundamental was played low enough to have its harmonic below this: the value there is held.
        first = 1.15 * top_order * F_LO
        near = (lab.grid >= first) & (lab.grid <= 1.4 * first)
        out[lab.grid < first] = np.mean(out[near])
        return out

    def solve(p):
        f0, q = float(np.exp(p[0])), float(np.exp(p[1]))
        mix, mix3 = (float(np.clip(v, *MIX_LIMITS)) for v in p[2:])
        u2, u3, d = sources(lab.x, lab.fs, f0, q, mix, mix3)
        i2, i3 = lab.ir(u2), lab.ir(u3)
        U2, U3, U31 = lab.part(i2, -adv[2]), lab.part(i3, -adv[3]), lab.part(i3, 0)
        H1 = np.where(usable, Y1 / np.where(usable, X1, 1.0), 0.0)
        for _ in range(2):
            q2, q3 = ratio(Y2, U2 * H1, 2), ratio(Y3, U3 * H1, 3)
            m = DistortionModel(f0, q, mix, mix3, lab.grid, q2, q3, float(np.max(np.abs(d))), rep.spec.level_dbfs, 1.0, label,
                                datetime.now().strftime("%Y-%m-%d %H:%M:%S"), dict(info or {}))
            # The third order also changes the fundamental itself (a speaker that runs out of travel
            # compresses). That share is in Y1 and does not belong in the linear response.
            H1 = np.where(usable, Y1 / np.where(usable, X1 + m._q(q3, lab.f) * U31, 1.0), 0.0)
        e = m.added(lab.x, lab.fs)
        said = np.array([lab.tone(e, s, f) for s, f in lines])
        said = said * np.interp([f for _, f in lines], lab.f, H1.real) + 1j * said * np.interp([f for _, f in lines], lab.f, H1.imag)
        m.probe_error = float(np.sum(np.abs(heard - said) ** 2) / max(float(np.sum(np.abs(heard) ** 2)), 1e-30))
        return m

    starts = [(np.log(f0), np.log(1.0), mix, mix) for f0 in (35.0, 50.0, 75.0, 120.0) for mix in (-0.7, 0.2, 0.9, 1.7)]
    best = np.array(min(starts, key=lambda p: solve(p).probe_error))
    steps = np.diag([0.25, 0.4, *(2 * [0.6 if best[2] < 1.0 else -0.6])])
    r = minimize(lambda p: solve(p).probe_error, best, method="Nelder-Mead",
                 bounds=[(np.log(20.0), np.log(300.0)), (np.log(0.3), np.log(6.0)), MIX_LIMITS, MIX_LIMITS],
                 options={"maxfev": 160, "xatol": 0.01, "fatol": 1e-4, "initial_simplex": np.vstack([best, best + steps])})
    return solve(r.x)


@dataclass
class Result:
    model: DistortionModel
    plain: Distortion
    corrected: Distortion | None = None

    def rows(self) -> list[dict]:
        """Before and after, band by band and pair by pair. Levels in dB relative to what was asked for."""
        out = []
        for lo, hi in BANDS:
            for n, name in ((2, "2nd harmonic"), (3, "3rd harmonic")):
                out.append({"what": f"{lo:.0f} to {hi:.0f} Hz, {name}", "before": self.plain.band(lo, hi, n),
                            "after": self.corrected.band(lo, hi, n) if self.corrected else float("nan")})
        for k, (a, b, db) in enumerate(self.plain.products_db):
            out.append({"what": f"{a:.0f} + {b:.0f} Hz, sum and difference tones", "before": db,
                        "after": self.corrected.products_db[k][2] if self.corrected else float("nan")})
        return out


STOP_DB = -10.0  # a harmonic this strong, about a third of the tone: no louder level is played
STEP_ROOM = 0.9  # nor one that would bring the recording's peak past this share of full scale


@dataclass
class LevelRun:
    """The test at several levels, quietest first, and the correction fitted at the loudest."""

    plain: list  # of Distortion
    result: Result | None
    stopped: str = ""  # why the louder levels were not played, if they were not


def run_levels(play, fs: int, specs: list[TestSpec], label: str = "", say=lambda text: None,
               keep=lambda name, rec, fs_rec, info: None, should_stop=lambda: False) -> LevelRun:
    """Play the test at each level, quietest first, stopping before a level that would be too much; then fit the
    model to the loudest and play that level again corrected. `play` and `keep` are as in run_distortion."""
    specs = sorted(specs, key=lambda s: s.level_dbfs)
    plain, stopped, info = [], "", {}
    for k, spec in enumerate(specs):
        if should_stop():
            stopped = "stopped by hand"
            break
        say(f"Playing at {spec.level_dbfs:.0f} dBFS, {k + 1} of {len(specs)} ...")
        sched = build_schedule(fs, spec)
        rec, fs_rec, info = play(sched.samples)
        keep("plain", rec, fs_rec, info)
        try:
            rep = analyze(sched, spec, rec, fs_rec, info)
        except ValueError as err:
            if not plain:
                raise
            stopped = f"at {spec.level_dbfs:.0f} dBFS {err}"
            break
        plain.append(rep)
        if k + 1 < len(specs):
            worst = max((v for lo, hi in BANDS for n in (2, 3) if np.isfinite(v := rep.band(lo, hi, n))), default=-np.inf)
            step = db_to_lin(specs[k + 1].level_dbfs - spec.level_dbfs)
            if worst > STOP_DB:
                stopped = f"a harmonic reached {worst:.0f} dB at {spec.level_dbfs:.0f} dBFS, so nothing louder was played"
            elif rep.rec_peak * step > STEP_ROOM:
                stopped = "the next level would have overloaded the microphone's input"
            if stopped:
                break
    if not plain or should_stop():
        return LevelRun(plain, None, stopped or "stopped by hand")
    say("Fitting the model ...")
    spec = plain[-1].spec
    model = fit_model(plain[-1], fs, label, info)
    if not model.trusted or should_stop():
        return LevelRun(plain, Result(model, plain[-1]), stopped)
    say(f"Playing at {spec.level_dbfs:.0f} dBFS, corrected ...")
    sched = build_schedule(fs, spec, model)
    rec, fs_rec, info = play(sched.samples)
    keep("corrected", rec, fs_rec, info)
    return LevelRun(plain, Result(model, plain[-1], analyze(sched, spec, rec, fs_rec, info)), stopped)


def hardware_player(out_dev, in_dev, fs: int, channel: int, exclusive: bool = True, extra: dict | None = None):
    """A `play` for run_distortion and run_levels that uses the real devices. `extra` is added to the info."""
    from .audio_io import ExclusiveModeError, SilentInputError, play_record

    fs_rec = int(in_dev.default_fs)

    def play(x):
        try:
            cap = play_record(out_dev, in_dev, x, fs, fs_rec, out_channel=channel, prefer_exclusive=exclusive)
        except (SilentInputError, ExclusiveModeError) as err:
            raise ValueError(err) from err
        return cap.rec, fs_rec, {"source": "hardware", "out_device": cap.out_device, "in_device": cap.in_device,
                                 "out_mode": cap.out_mode, "in_mode": cap.in_mode, "stream_flags": cap.flags(),
                                 "channel": ("Left", "Right")[channel] if channel in (0, 1) else f"Channel {channel}", **(extra or {})}

    return play


def simulated_player(fs: int, ppm: float = 60.0, channel: str = "Left"):
    """A `play` that uses a simulated panel. No sound."""
    from .sim import panel_speaker, simulate_chain

    def play(x):
        rec, _ = simulate_chain(panel_speaker(x, fs), fs, fs, ppm=ppm, channel=False, nonlinearity=0.0, noise_dbfs=-70.0)
        return rec, fs, {"source": f"simulated panel, {ppm:+.1f} ppm", "channel": channel}

    return play


def list_models(folder: Path) -> list[DistortionModel]:
    """Every saved model that explains what was heard, newest first."""
    out = []
    for p in sorted(Path(folder).glob("distortion_*.npz"), reverse=True):
        try:
            m = DistortionModel.load(p)
        except Exception:
            continue
        if m.trusted:
            out.append(m)
    return out


def save_recording(folder: Path, kind: str, spec: TestSpec, fs: int, rec: np.ndarray, fs_rec: int, info: dict) -> Path:
    """One playing of the test, `kind` plain or corrected, as it was recorded."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"distortion_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{kind}.npz"
    np.savez_compressed(path, kind="distortion test", distortion_spec=json.dumps(asdict(spec)), fs=fs,
                        rec=np.asarray(rec, dtype=np.float32), fs_rec=fs_rec, info=json.dumps(info, default=str))
    return path


def load_recording(path: Path) -> Distortion:
    """A saved playing, analysed again. (The markers and the pilot are the same with and without a model.)"""
    with np.load(Path(path), allow_pickle=False) as d:
        spec, fs = TestSpec(**json.loads(str(d["distortion_spec"]))), int(d["fs"])
        return analyze(build_schedule(fs, spec), spec, d["rec"], int(d["fs_rec"]), json.loads(str(d["info"])))


def run_distortion(play, fs: int, spec: TestSpec = TestSpec(), model: DistortionModel | None = None, label: str = "",
                   say=lambda text: None, keep=lambda name, rec, fs_rec, info: None) -> Result:
    """Play the test plain, fit the model (or take the one given), play the test corrected, and compare.

    `play(samples)` returns (recording, its rate, info). `keep` is handed each
    recording before it is analysed, so that none is lost to a refusal.
    """
    say("Playing the test as it is ...")
    sched = build_schedule(fs, spec)
    rec, fs_rec, info = play(sched.samples)
    keep("plain", rec, fs_rec, info)
    plain = analyze(sched, spec, rec, fs_rec, info)
    if model is None:
        say("Fitting the model ...")
        model = fit_model(plain, fs, label, info)
    if not model.trusted:
        return Result(model, plain)  # nothing to gain from playing it
    say("Playing the test corrected ...")
    sched2 = build_schedule(fs, spec, model)
    rec, fs_rec, info = play(sched2.samples)
    keep("corrected", rec, fs_rec, info)
    return Result(model, plain, analyze(sched2, spec, rec, fs_rec, info))
