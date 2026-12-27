"""Music test run: play an excerpt, record it, align it, compare with the original.

The excerpt is framed by marker chirps (three before, three after) so the
clocks can be fitted without putting anything inside the music. After
re-timing, the recording y is compared with the played signal x:

* H(f)      linear transfer function of the whole chain (H1 estimate, Welch)
* coherence fraction of y's power at each frequency that is linearly related to x
* residual  y minus the linear prediction H*x: distortion, noise and anything
            time-varying in the chain
* tracking  timing of each one-second window of the song against the linear
            prediction, using the music itself as the timing reference
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft, rfftfreq
from scipy.io import wavfile
from scipy.signal import csd, resample_poly, welch

from .correct import Correction, flatness_db, smoothed_response_db
from .mic_cal import MicCalibration, mic_title
from .separate import RepeatSplit, align_pass, nonrepeatable_psd, sweep_model_length
from .signals import MarkerSpec, Schedule, Segment, db_to_lin, lin_to_db, marker_chirp
from .sync import ClockFit, MarkerHits, find_markers, fit_clock, sinc_interp

NPERSEG = 8192
# A delay window whose correlation peak is less sharp than this has too little
# music in it to give a delay (silence, a fade). The fit and the plot both skip it.
LAG_Q_MIN = 0.15


def load_excerpt(path: Path, fs: int = 48000, start_s: float = 30.0, dur_s: float = 30.0,
                 peak_dbfs: float = -6.0) -> np.ndarray:
    """Mono excerpt of a WAV file at sample rate fs, peak-normalised, with short fades."""
    sr, data = wavfile.read(str(path))
    if np.issubdtype(data.dtype, np.integer):
        scale = 255.0 if data.dtype == np.uint8 else float(np.iinfo(data.dtype).max)
        x = data.astype(np.float64)
        if data.dtype == np.uint8:
            x = x - 128.0
            scale = 127.0
        x = x / scale
    else:
        x = data.astype(np.float64)
    if x.ndim == 2:
        x = x.mean(axis=1)
    a = int(round(start_s * sr))
    b = min(len(x), a + int(round(dur_s * sr)))
    if b - a < sr:
        raise ValueError("excerpt is shorter than one second; check --start and --dur")
    x = x[a:b]
    if sr != fs:
        fr = Fraction(fs, sr)
        x = resample_poly(x, fr.numerator, fr.denominator)
    fade = int(0.05 * fs)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade) / fade)
    x[:fade] *= ramp
    x[-fade:] *= ramp[::-1]
    peak = float(np.max(np.abs(x)))
    if peak <= 0:
        raise ValueError("the excerpt is silent")
    return x * (db_to_lin(peak_dbfs) / peak)


def build_music_schedule(music: np.ndarray, fs: int = 48000, n_edge: int = 3, edge_spacing: float = 0.6,
                         lead_in: float = 0.5, gap: float = 0.4, tail: float = 0.5,
                         marker_spec: MarkerSpec = MarkerSpec()) -> Schedule:
    """Markers, gap, music, gap, markers. Nothing is added inside the music."""
    marker = marker_chirp(fs, marker_spec)
    m_len = len(marker)
    sp, g = int(round(edge_spacing * fs)), int(round(gap * fs))
    first = int(round(lead_in * fs))
    head = [first + k * sp for k in range(n_edge)]
    music_start = head[-1] + m_len + g
    music_end = music_start + len(music)
    foot = [music_end + g + k * sp for k in range(n_edge)]
    total = foot[-1] + m_len + int(round(tail * fs))
    x = np.zeros(total)
    segs: list[Segment] = []
    for s in head:
        x[s : s + m_len] += marker
        segs.append(Segment("marker", s, m_len))
    x[music_start:music_end] = music
    segs.append(Segment("music", music_start, len(music)))
    for s in foot:
        x[s : s + m_len] += marker
        segs.append(Segment("marker", s, m_len))
    return Schedule(fs=fs, samples=x, marker=marker, marker_spec=marker_spec, segments=segs)


@dataclass
class MusicReport:
    schedule: Schedule
    fs_rec: int
    hits: MarkerHits
    clock: ClockFit
    t: np.ndarray  # time axis of the music excerpt, s
    x: np.ndarray  # played
    y: np.ndarray  # recorded, re-timed
    y_lin: np.ndarray  # linear prediction H*x
    resid: np.ndarray  # y - y_lin
    f: np.ndarray
    h: np.ndarray  # complex transfer function
    coh: np.ndarray
    band_f: np.ndarray  # third-octave centres
    band_sig_db: np.ndarray  # recorded level per band, dBFS
    band_res_db: np.ndarray  # residual level per band, dBFS
    band_noise_db: np.ndarray  # background noise per band, dBFS
    track_t: np.ndarray
    track_us: np.ndarray
    track_coh: np.ndarray
    rec_peak: float
    lag_t: np.ndarray = field(default_factory=lambda: np.zeros(0))  # song-based lag track, before correction
    lag_samples: np.ndarray = field(default_factory=lambda: np.zeros(0))
    lag_quality: np.ndarray = field(default_factory=lambda: np.zeros(0))
    steps: list = field(default_factory=list)  # {"t_s", "samples", "zone_s"} per detected break
    drift_song_ppm: float = 0.0
    masked_s: float = 0.0
    band: tuple = (200.0, 8000.0)  # band used for the headline figures
    inband_rec_power: float = 0.0
    inband_resid_power: float = 0.0
    info: dict = field(default_factory=dict)
    mask: np.ndarray = field(default_factory=lambda: np.zeros(0))  # 0 inside break zones, 1 elsewhere
    # The fine delay track (0.5 s windows), with the drift line taken out, in microseconds.
    fine_t: np.ndarray = field(default_factory=lambda: np.zeros(0))
    fine_us: np.ndarray = field(default_factory=lambda: np.zeros(0))  # measured: steps and wander remain
    fine_q: np.ndarray = field(default_factory=lambda: np.zeros(0))
    fine_ok: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=bool))  # windows the curve was fitted to
    fine_model_us: np.ndarray = field(default_factory=lambda: np.zeros(0))  # what was removed: steps plus wander
    wander_us: np.ndarray = field(default_factory=lambda: np.zeros(0))  # the smooth curve found, applied or not
    wander_applied: bool = False
    track_scatter_us: float = float("nan")  # scatter of the fine track about that curve
    # Residual against model length (see separate.py). The last entry is the long model.
    sweep_len_s: np.ndarray = field(default_factory=lambda: np.zeros(0))
    sweep_resid_power: np.ndarray = field(default_factory=lambda: np.zeros(0))
    resid_long: np.ndarray = field(default_factory=lambda: np.zeros(0))  # residual of the long model
    band_res_long_db: np.ndarray = field(default_factory=lambda: np.zeros(0))
    split: RepeatSplit | None = None  # present when the excerpt was played more than once
    correction: Correction | None = None  # the correction the played excerpt had applied, if any
    correction_trim_db: float = 0.0  # level change that went with it, to keep peaks in range
    # In a corrected run: the response measured directly from the original (uncorrected)
    # excerpt to the recording. It does not rely on the correction's design in any way.
    h_original: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def measured_from_original(self) -> bool:
        return self.correction is not None and len(self.h_original) == len(self.f)

    def response_db(self) -> tuple[np.ndarray, np.ndarray]:
        """Smoothed response from the original music to the recording, on the correction grid.

        In a corrected run this includes the correction: it is what the listener
        gets. It is measured directly against the original excerpt when that
        is available, and otherwise computed from the chain's response and the
        correction's gain.
        """
        fraction = self.correction.fraction if self.correction else 6
        if self.measured_from_original:
            return smoothed_response_db(self.f, self.h_original, fraction)
        return smoothed_response_db(self.f, self.h, fraction, self.correction, self.correction_trim_db)

    def flatness(self) -> float:
        grid, db = self.response_db()
        c = self.correction
        return c.unevenness(db, self.band) if c is not None else flatness_db(grid, db, self.band)

    @property
    def model_s(self) -> float:
        return NPERSEG / self.schedule.fs

    @property
    def long_model_s(self) -> float:
        return float(self.sweep_len_s[-1]) if len(self.sweep_len_s) else self.model_s

    @property
    def inband_resid_long_power(self) -> float:
        return float(self.sweep_resid_power[-1]) if len(self.sweep_resid_power) else self.inband_resid_power

    @property
    def sweep_resid_db(self) -> np.ndarray:
        return 10.0 * np.log10(np.maximum(self.sweep_resid_power, 1e-30) / max(self.inband_rec_power, 1e-30))

    def _rel_db(self, p: float) -> float:
        ref = self.inband_rec_power
        return float(10 * np.log10(p / ref)) if p > 0 and ref > 0 else float("nan")

    def summary(self) -> dict:
        c = self.clock
        used = np.isfinite(c.resid_s)
        mid = (self.f >= 300) & (self.f <= 6000)
        py, pe = float(np.mean(self.y**2)), float(np.mean(self.resid**2))
        good = self.track_coh > 0.5
        return {
            "fs_play_hz": self.schedule.fs,
            "fs_rec_hz": self.fs_rec,
            "music_s": len(self.x) / self.schedule.fs,
            "markers_found": int(np.sum(self.hits.ok)),
            "markers_total": int(len(self.hits.ok)),
            "drift_ppm": self.drift_song_ppm,
            "drift_markers_ppm": c.drift_ppm,
            "start_offset_ms": c.offset_s * 1e3,
            "marker_resid_rms_us": c.resid_rms_s * 1e6,
            "marker_resid_peak_us": float(np.max(np.abs(c.resid_s[used])) * 1e6),
            "discontinuities": len(self.steps),
            "step_samples": [round(s["samples"], 2) for s in self.steps],
            "step_times_s": [round(s["t_s"], 2) for s in self.steps],
            "masked_s": self.masked_s,
            "band_hz": [float(self.band[0]), float(self.band[1])],
            "linear_power_pct": 100.0 * (1.0 - self.inband_resid_power / self.inband_rec_power)
            if self.inband_rec_power > 0 else float("nan"),
            "residual_db": float(10 * np.log10(self.inband_resid_power / self.inband_rec_power))
            if self.inband_rec_power > 0 and self.inband_resid_power > 0 else float("nan"),
            "linear_power_fullband_pct": 100.0 * (1.0 - pe / py) if py > 0 else float("nan"),
            "residual_fullband_db": float(10 * np.log10(pe / py)) if py > 0 and pe > 0 else float("nan"),
            "coherence_median_300_6k": float(np.median(self.coh[mid])),
            "song_track_rms_us": float(np.sqrt(np.mean(self.track_us[good] ** 2))) if np.any(good) else float("nan"),
            "song_track_peak_us": float(np.max(np.abs(self.track_us[good]))) if np.any(good) else float("nan"),
            "play_rms_dbfs": float(lin_to_db(np.sqrt(np.mean(self.x**2)))),
            "rec_rms_dbfs": float(lin_to_db(np.sqrt(py))),
            "rec_peak_dbfs": float(lin_to_db(self.rec_peak)),
            "clipped": bool(self.rec_peak >= 0.999),
            "model_s": self.model_s,
            "long_model_s": self.long_model_s,
            "residual_long_db": self._rel_db(self.inband_resid_long_power),
            "late_reverberation_db": self._rel_db(self.inband_resid_power - self.inband_resid_long_power),
            "sweep_model_s": [round(float(v), 4) for v in self.sweep_len_s],
            "sweep_residual_db": [round(float(v), 2) for v in self.sweep_resid_db],
            "passes": self.split.passes if self.split else 1,
            **({"split": self.split.summary()} if self.split else {}),
            "flatness_db": self.flatness(),
            "wander_tracked": bool(self.wander_applied),
            "wander_rms_us": float(np.std(self.wander_us[self.fine_ok])) if np.any(self.fine_ok) else float("nan"),
            "wander_peak_us": float(np.max(np.abs(self.wander_us[self.fine_ok] - np.mean(self.wander_us[self.fine_ok]))))
            if np.any(self.fine_ok) else float("nan"),
            "track_scatter_us": float(self.track_scatter_us),
            "mic_calibration": mic_title(self.info) or "none",
            **({"correction": {
                "name": self.correction.name,
                "trim_db": self.correction_trim_db,
                "flatness_before_db": self.correction.unevenness(self.correction.before_db, self.band),
                "flatness_after_db": self.flatness(),
                "measured_from_original": bool(self.measured_from_original),
                "max_boost_db": self.correction.max_boost_db,
                "max_cut_db": self.correction.max_cut_db,
            }} if self.correction else {}),
        }


def _third_octave_bands(f_lo: float = 100.0, f_hi: float = 16000.0):
    centres = []
    fc = 1000.0 * 2 ** (np.round(3 * np.log2(f_lo / 1000.0)) / 3)
    while fc <= f_hi * 1.001:
        centres.append(fc)
        fc *= 2 ** (1 / 3)
    c = np.array(centres)
    return c, c / 2 ** (1 / 6), c * 2 ** (1 / 6)


def _band_levels(x: np.ndarray, fs: int, lo: np.ndarray, hi: np.ndarray, nperseg: int = NPERSEG) -> np.ndarray:
    if len(x) < nperseg:
        nperseg = max(256, 2 ** int(np.log2(max(len(x), 256))))
    f, p = welch(x, fs, nperseg=nperseg)
    df = f[1] - f[0]
    out = np.zeros(len(lo))
    for i, (a, b) in enumerate(zip(lo, hi)):
        m = (f >= a) & (f < b)
        out[i] = np.sum(p[m]) * df if np.any(m) else np.nan
    return 10.0 * np.log10(np.maximum(out, 1e-30))


def lag_track(x: np.ndarray, y: np.ndarray, fs: int, win_s: float = 1.0, hop_s: float = 0.25,
              band: tuple[float, float] = (500.0, 8000.0), max_lag_s: float = 0.01, up: int = 16):
    """Delay of y against x in sliding windows, by GCC-PHAT, using the music as the reference.

    Returns window centre times (s), lag (s, positive = y later) and a sharpness
    figure between 0 and 1. PHAT weighting whitens the cross-spectrum, so the
    peak stays narrow whatever the speaker's frequency response.
    """
    win, hop = int(win_s * fs), int(hop_s * fs)
    nfft = 2 * win
    f = rfftfreq(nfft, 1.0 / fs)
    sel = (f >= band[0]) & (f <= band[1])
    w = np.hanning(win)
    m = int(max_lag_s * fs) * up
    norm = 2.0 * np.sum(sel) / (nfft * up)
    tt, lag, q = [], [], []
    idx = np.arange(win)
    for a in range(0, len(x) - win + 1, hop):
        # Music is not stationary, so the estimate belongs to where the energy
        # of the window is, not to its middle. With drift present, using the
        # middle would make the track wobble with the music's envelope.
        e = (x[a : a + win] * w) ** 2
        e_sum = float(np.sum(e))
        centre = float(np.sum(idx * e) / e_sum) if e_sum > 0 else win / 2
        c = rfft(y[a : a + win] * w, nfft) * np.conj(rfft(x[a : a + win] * w, nfft))
        c = np.where(sel, c / (np.abs(c) + 1e-20), 0.0)
        cu = np.zeros(nfft * up // 2 + 1, dtype=np.complex128)
        cu[: len(c)] = c
        g = irfft(cu, nfft * up)
        g = np.concatenate([g[-m:], g[: m + 1]])
        k = int(np.argmax(g))
        frac = 0.0
        if 0 < k < len(g) - 1:
            den = g[k - 1] - 2.0 * g[k] + g[k + 1]
            frac = 0.0 if den == 0 else 0.5 * (g[k - 1] - g[k + 1]) / den
        tt.append((a + centre) / fs)
        lag.append((k - m + frac) / (fs * up))
        q.append(g[k] / norm)
    return np.array(tt), np.array(lag), np.array(q)


def steady_lag_points(lag_samples: np.ndarray, k: int = 9, tol: float = 0.5) -> np.ndarray:
    """True for delay points that agree with their neighbours to within tol samples.

    Each point is compared with the median of the k points around it. A drift
    ramp or a lasting step passes; an isolated stray window does not. Used to
    scale the delay plot, not by the analysis.
    """
    lag_samples = np.asarray(lag_samples, dtype=np.float64)
    if len(lag_samples) < k:
        return np.ones(len(lag_samples), dtype=bool)
    padded = np.pad(lag_samples, k // 2, mode="edge")
    med = np.median(np.lib.stride_tricks.sliding_window_view(padded, k), axis=1)
    return np.abs(lag_samples - med) <= tol


def median_slope(t: np.ndarray, lag: np.ndarray, q: np.ndarray, q_min: float = LAG_Q_MIN) -> float:
    """Drift rate from the median of adjacent increments; a few steps do not disturb it."""
    good = np.flatnonzero(q >= q_min)
    if len(good) < 3:
        return 0.0
    dt, dl = np.diff(t[good]), np.diff(lag[good])
    keep = dt > 1e-3
    return float(np.median(dl[keep] / dt[keep])) if np.any(keep) else 0.0


def fit_lag_steps(t: np.ndarray, lag: np.ndarray, q: np.ndarray, fs_rec: int, win_s: float = 1.0,
                  q_min: float = LAG_Q_MIN, step_samples: float = 0.5):
    """Model the lag track as one drift rate plus steps where samples were dropped or inserted.

    Returns (slope, zones, offsets): the drift (s per s), the transition zones
    as (t_start, t_end) pairs, and the lag offset (s) of each stable stretch.
    A window that straddles a step gives an unreliable lag, so each zone is
    widened by half a window on both sides and its windows are not used.
    """
    good = np.flatnonzero(q >= q_min)
    if len(good) < 4:
        return 0.0, [], np.array([float(np.median(lag)) if len(lag) else 0.0])
    tg, lg = t[good], lag[good]
    dt, dl = np.diff(tg), np.diff(lg)
    slope0 = median_slope(t, lag, q, q_min)
    jump = np.abs(dl - slope0 * dt) > step_samples / fs_rec

    zones: list[list[float]] = []
    for j in np.flatnonzero(jump):
        a, b = tg[j] - win_s / 2, tg[j + 1] + win_s / 2
        if zones and a <= zones[-1][1]:
            zones[-1][1] = b
        else:
            zones.append([a, b])

    def fit(zs):
        run = np.zeros(len(tg), dtype=int)
        usable = np.ones(len(tg), dtype=bool)
        for i, (a, b) in enumerate(zs):
            run[tg >= 0.5 * (a + b)] = i + 1
            usable &= ~((tg > a) & (tg < b))
        n_runs = len(zs) + 1
        if np.sum(usable) < n_runs + 1:
            usable[:] = True
        a_mat = np.zeros((int(np.sum(usable)), n_runs + 1))
        a_mat[:, 0] = tg[usable]
        a_mat[np.arange(a_mat.shape[0]), run[usable] + 1] = 1.0
        coef, *_ = np.linalg.lstsq(a_mat, lg[usable], rcond=None)
        return float(coef[0]), np.asarray(coef[1:], dtype=np.float64)

    # A single stray window can look like a jump. A real break leaves the lag
    # at a different level afterwards; if the levels on either side of a zone
    # agree to within the step threshold, it was an outlier and is dropped.
    while True:
        slope, offsets = fit(zones)
        stray = [i for i in range(len(zones)) if abs(offsets[i + 1] - offsets[i]) * fs_rec < step_samples]
        if not stray:
            break
        zones = [z for i, z in enumerate(zones) if i not in stray]
    return slope, [(float(a), float(b)) for a, b in zones], offsets


def _edge_value(t: np.ndarray, v: np.ndarray, w: np.ndarray, edge: float, at: float, before: bool,
                reach_s: float = 1.5, sigma_s: float = 0.5):
    """The delay track on one side of a gap, extended along its local straight line to time `at`.

    Uses the points within reach_s of the gap's edge on that side, weighted
    towards the edge. Returns None if there are too few to fit a line.
    """
    sel = (t <= edge) & (t >= edge - reach_s) if before else (t >= edge) & (t <= edge + reach_s)
    if np.sum(sel) < 3:
        return None
    wt = w[sel] * np.exp(-0.5 * ((t[sel] - edge) / sigma_s) ** 2)
    slope, level = np.polyfit(t[sel] - at, v[sel], 1, w=np.sqrt(wt))
    return float(level)


WANDER_WIN_S, WANDER_HOP_S = 0.5, 0.25  # windows of the delay track the wander is read from
WANDER_SIGMA_S = 0.35  # smoothing: follows changes slower than about a second
WANDER_MIN_RATIO = 1.5  # the curve must stand this far clear of the track's scatter to be applied


def smooth_track(t: np.ndarray, r: np.ndarray, w: np.ndarray, sigma_s: float = WANDER_SIGMA_S):
    """A smooth curve through a delay track, and the scatter of the track about it.

    Local straight-line fits with a Gaussian weight of width sigma_s, evaluated
    at the track's own times. Two further rounds down-weight points that sit
    far from the curve, so a stray window does not bend it. Returns the curve
    and a robust standard deviation of the residuals.
    """
    t, r, w = np.asarray(t, float), np.asarray(r, float), np.asarray(w, float)
    if len(t) < 5:
        return np.zeros(len(t)), float("nan")
    dt = t[None, :] - t[:, None]
    kern = np.exp(-0.5 * (dt / sigma_s) ** 2)
    robust = np.ones(len(t))
    curve = np.zeros(len(t))
    for _ in range(3):
        wt = kern * (w * robust)[None, :]
        s0 = wt.sum(axis=1)
        s1 = (wt * dt).sum(axis=1)
        s2 = (wt * dt * dt).sum(axis=1)
        b0 = (wt * r[None, :]).sum(axis=1)
        b1 = (wt * dt * r[None, :]).sum(axis=1)
        den = s0 * s2 - s1 * s1
        flat = b0 / np.maximum(s0, 1e-30)  # where one point dominates, a line is not defined
        curve = np.where(np.abs(den) > 1e-12 * np.maximum(s0 * s2, 1e-30), (s2 * b0 - s1 * b1) / np.where(den == 0, 1, den), flat)
        resid = r - curve
        scale = 1.4826 * float(np.median(np.abs(resid - np.median(resid))))
        u = resid / max(6.0 * scale, 1e-9)
        robust = np.where(np.abs(u) < 1.0, (1.0 - u * u) ** 2, 0.0)
    scatter = 1.4826 * float(np.median(np.abs(resid - np.median(resid))))
    return curve, scatter


def analyze_music(schedule: Schedule, rec: np.ndarray, fs_rec: int, info: dict | None = None,
                  band: tuple[float, float] = (200.0, 8000.0), track_wander: bool = True,
                  mic: MicCalibration | None = None) -> MusicReport:
    rec = np.asarray(rec, dtype=np.float64)
    if rec.ndim == 2:
        rec = rec[:, 0]
    rec_peak = float(np.max(np.abs(rec))) if len(rec) else 0.0
    if rec_peak < 1e-6:
        raise ValueError("the recording is silent (digital zero): check that the microphone is not muted")
    # The microphone's own response comes out here, once: the response, the residual and the band
    # levels below are then in terms of the sound. The calibration travels in the run's info; a
    # later pass of the same run is given it directly. The peak above is the raw recording's.
    mic = mic or MicCalibration.from_info(info)
    if mic is not None:
        rec = mic.remove_from(rec, fs_rec)
    fs = schedule.fs
    hits = find_markers(rec, fs_rec, schedule.marker, fs, schedule.marker_starts(), schedule.marker_spec)
    clock = fit_clock(hits)

    seg = next(s for s in schedule.segments if s.kind == "music")
    x = schedule.samples[seg.start : seg.start + seg.length]
    n = len(x)
    t_abs = (seg.start + np.arange(n)) / fs

    # Stage 1: line the recording up on the markers that precede the music, at
    # the nominal rate, and let the music itself show how the delay evolves.
    head = hits.ok & (hits.t_play < seg.start / fs)
    if not np.any(head):
        raise ValueError("no usable marker before the music")
    a0 = float(np.mean(hits.t_rec[head] - hits.t_play[head]))
    t_rel = np.arange(n) / fs
    y0 = sinc_interp(rec, (a0 + t_abs) * fs_rec)
    slope0 = median_slope(*lag_track(x, y0, fs))
    # Remove that first drift estimate and track again: with the ramp gone, a
    # step stands out cleanly and the remaining slope can be fitted precisely.
    y1 = sinc_interp(rec, (a0 + t_abs + slope0 * t_rel) * fs_rec)
    lt, lg, lq = lag_track(x, y1, fs)
    slope1, zones, offsets = fit_lag_steps(lt, lg, lq, fs_rec)
    slope = slope0 + slope1
    lg = lg + slope0 * lt  # the track as it was before any correction

    # Stage 2: what is left once one drift rate and the steps are taken out. A
    # device's rate control can let the delay wander slowly by a fraction of a
    # sample (seen: a triangle wave of +-10 us with an 8 s period, coming and
    # going between passes). The delay track resolves that far below a
    # microsecond, so it is followed with a smooth curve and removed as well.
    zone_mid = np.array([0.5 * (a + b) for a, b in zones])
    ft, fl, fq = lag_track(x, y1, fs, win_s=WANDER_WIN_S, hop_s=WANDER_HOP_S)
    f_which = np.searchsorted(zone_mid, ft, side="right") if zones else np.zeros(len(ft), dtype=int)
    f_resid = fl - (slope1 * ft + offsets[f_which])  # seconds, about the drift-and-steps model
    usable = fq >= LAG_Q_MIN
    for a, b in zones:
        usable &= ~((ft > a) & (ft < b))
    wander_found = np.zeros(len(ft))  # the curve, whether or not it is applied
    track_scatter = float("nan")
    wander_applied = False
    if np.sum(usable) >= 8:
        # With breaks present, a wander biases the first fit: its drift rate and
        # the size of each break can trade against each other. What settles them
        # is that the wander is continuous through a break. So each break is
        # re-measured as the jump between the track just before it and just after
        # it (each side extended to the middle of the gap along its own local
        # line), and the drift rate is then refitted to the track with those
        # jumps taken out. A few rounds are enough.
        off = np.array(offsets, dtype=np.float64, copy=True)
        rate = slope1
        tu, qu = ft[usable], fq[usable]
        for _ in range(4 if zones else 0):
            base = fl - rate * ft - off[f_which]
            for k, (a, b) in enumerate(zones):
                left = _edge_value(tu, base[usable], qu, a, 0.5 * (a + b), before=True)
                right = _edge_value(tu, base[usable], qu, b, 0.5 * (a + b), before=False)
                if left is not None and right is not None:
                    off[k + 1 :] += right - left
                    base = fl - rate * ft - off[f_which]
            line = np.polyfit(tu, base[usable], 1, w=np.sqrt(qu))
            rate += float(line[0])
            off += float(line[1])
        base = fl - rate * ft - off[f_which]
        curve, track_scatter = smooth_track(tu, base[usable], qu)
        wander_found = np.interp(ft, tu, curve)
        # Follow the curve only if it stands clear of the track's own scatter: on a
        # noisy track a curve would add timing errors instead of removing them.
        wander_applied = bool(track_wander and float(np.std(curve)) > WANDER_MIN_RATIO * track_scatter / 1.4)
        if wander_applied:
            offsets, slope1 = off, rate
            slope = slope0 + slope1
            f_resid = base
    wander_knots = wander_found if wander_applied else np.zeros(len(ft))
    wander = np.interp(t_rel, ft, wander_knots) if len(ft) else np.zeros(n)

    # Stage 3: re-time with the drift, the steps and the wander removed.
    which = np.searchsorted(zone_mid, t_rel, side="right") if zones else 0
    lag_model = slope * t_rel + offsets[which] + wander
    y = sinc_interp(rec, (a0 + t_abs + lag_model) * fs_rec)

    # Samples inside a transition zone are not trusted: fade them out of the statistics.
    mask = np.ones(n)
    fade = int(0.01 * fs)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade) / fade)
    for a, b in zones:
        i0, i1 = max(0, int(a * fs)), min(n, int(b * fs))
        mask[i0:i1] = 0.0
        if i0 - fade >= 0:
            mask[i0 - fade : i0] = np.minimum(mask[i0 - fade : i0], ramp[::-1])
        if i1 + fade <= n:
            mask[i1 : i1 + fade] = np.minimum(mask[i1 : i1 + fade], ramp)
    steps = [
        {"t_s": 0.5 * (a + b), "samples": float((offsets[i + 1] - offsets[i]) * fs_rec), "zone_s": [a, b]}
        for i, (a, b) in enumerate(zones)
    ]

    xm, ym = x * mask, y * mask
    f, pxy = csd(xm, ym, fs, nperseg=NPERSEG)
    _, pxx = welch(xm, fs, nperseg=NPERSEG)
    _, pyy = welch(ym, fs, nperseg=NPERSEG)
    h = pxy / np.maximum(pxx, 1e-30)
    coh = np.abs(pxy) ** 2 / np.maximum(pxx * pyy, 1e-60)

    # Linear prediction over the whole excerpt, with H interpolated onto a long FFT grid.
    nfft = next_fast_len(n + 2 * NPERSEG)
    ff = rfftfreq(nfft, 1.0 / fs)
    hi = np.interp(ff, f, h.real) + 1j * np.interp(ff, f, h.imag)
    y_lin = irfft(rfft(x, nfft) * hi, nfft)[:n] * mask
    y = ym
    resid = y - y_lin

    # Headline figures are taken inside the band the speaker actually reproduces,
    # so rumble and hum outside it do not dominate them.
    fw_, p_y = welch(y, fs, nperseg=NPERSEG)
    _, p_e = welch(resid, fs, nperseg=NPERSEG)
    sel = (fw_ >= band[0]) & (fw_ <= band[1])
    inband_y, inband_e = float(np.sum(p_y[sel])), float(np.sum(p_e[sel]))

    bc, lo, hi_b = _third_octave_bands()
    first = int(np.flatnonzero(hits.ok)[0])
    quiet = rec[: max(1, int((hits.t_rec[first] - 0.05) * fs_rec))]
    noise_db = _band_levels(quiet, fs_rec, lo, hi_b) if len(quiet) > 2048 else np.full(len(bc), np.nan)

    # Song-based timing: phase slope of each window against the linear prediction.
    win_n, hop = fs, fs // 2
    w = np.hanning(win_n)
    fw = rfftfreq(win_n, 1.0 / fs)
    tsel = (fw >= 300.0) & (fw <= 4000.0)
    fb = fw[tsel]
    tt, tau, tc = [], [], []
    for a in range(0, n - win_n + 1, hop):
        if np.min(mask[a : a + win_n]) < 0.5:
            continue  # window touches a transition zone
        yw = rfft(y[a : a + win_n] * w)[tsel]
        lw = rfft(y_lin[a : a + win_n] * w)[tsel]
        cross = yw * np.conj(lw)
        wgt = np.abs(cross)
        den = np.sum(wgt * fb * fb)
        if den <= 0:
            continue
        ph = np.angle(cross)
        tau.append(-np.sum(wgt * fb * ph) / (2.0 * np.pi * den))
        num = np.abs(np.sum(cross)) ** 2
        tc.append(num / max(np.sum(np.abs(yw) ** 2) * np.sum(np.abs(lw) ** 2), 1e-60))
        tt.append((a + win_n / 2) / fs)

    # The same fit at a ladder of model lengths: what a longer model absorbs is late reverberation.
    sweep = sweep_model_length(x, xm, ym, mask, fs, band, NPERSEG)

    return MusicReport(
        schedule=schedule, fs_rec=fs_rec, hits=hits, clock=clock,
        t=np.arange(n) / fs, x=x, y=y, y_lin=y_lin, resid=resid,
        f=f, h=h, coh=coh,
        band_f=bc,
        band_sig_db=_band_levels(y, fs, lo, hi_b),
        band_res_db=_band_levels(resid, fs, lo, hi_b),
        band_noise_db=noise_db,
        track_t=np.array(tt), track_us=np.array(tau) * 1e6, track_coh=np.array(tc),
        rec_peak=rec_peak,
        lag_t=lt, lag_samples=lg * fs_rec, lag_quality=lq, steps=steps,
        drift_song_ppm=slope * 1e6, masked_s=float(np.sum(mask < 0.5) / fs),
        band=band, inband_rec_power=inband_y, inband_resid_power=inband_e,
        info=dict(info or {}),
        fine_t=ft, fine_q=fq, fine_ok=usable,
        fine_us=(f_resid + offsets[f_which] - offsets[0]) * 1e6,
        fine_model_us=(offsets[f_which] - offsets[0] + wander_knots) * 1e6,
        wander_us=wander_found * 1e6, wander_applied=wander_applied, track_scatter_us=track_scatter * 1e6,
        mask=mask, sweep_len_s=sweep.length_s, sweep_resid_power=sweep.resid_power,
        resid_long=sweep.resid_long, band_res_long_db=_band_levels(sweep.resid_long, fs, lo, hi_b),
    )


def analyze_passes(schedule: Schedule, recs: list, fs_rec: int, info: dict | None = None,
                   band: tuple[float, float] = (200.0, 8000.0), correction: Correction | None = None,
                   trim_db: float = 0.0, original: np.ndarray | None = None) -> MusicReport:
    """Analyse one or more recordings of the same excerpt.

    Returns the report of the first pass. With two or more passes it carries a
    `split`: the part of the recording that does not repeat (noise), and with
    it how the residual divides into late reverberation, noise and a
    repeatable remainder. If the excerpt in the schedule had a correction
    applied before it was played, pass it (and its level trim) so the report
    can show the response from the original music. With `original`, the
    excerpt before correction, that response is measured directly.
    """
    if not recs:
        raise ValueError("no recording to analyse")
    first = analyze_music(schedule, recs[0], fs_rec, info, band)
    first.correction, first.correction_trim_db = correction, float(trim_db)
    if correction is not None and original is not None and len(original) == len(first.x):
        xo = np.asarray(original, dtype=np.float64) * first.mask
        _, pxy = csd(xo, first.y, schedule.fs, nperseg=NPERSEG)
        _, pxx = welch(xo, schedule.fs, nperseg=NPERSEG)
        first.h_original = pxy / np.maximum(pxx, 1e-30)
    if len(recs) == 1:
        return first
    fs = schedule.fs
    mask = first.mask.copy()
    ys = [first.y]
    rec_p, res_p, long_p = [first.inband_rec_power], [first.inband_resid_power], [first.inband_resid_long_power]
    delays, drifts = [], []
    for k, rec in enumerate(recs[1:], start=2):
        try:
            rep = analyze_music(schedule, rec, fs_rec, None, band, mic=MicCalibration.from_info(info))
        except ValueError as err:
            raise ValueError(f"pass {k}: {err}") from err
        mask = np.minimum(mask, rep.mask)
        y, delay, drift = align_pass(first.y, rep.y, fs, np.minimum(first.mask, rep.mask))
        ys.append(y)
        delays.append(delay * 1e6)
        drifts.append(drift)
        rec_p.append(rep.inband_rec_power)
        res_p.append(rep.inband_resid_power)
        long_p.append(rep.inband_resid_long_power)
        del rep

    f, p_non = nonrepeatable_psd(ys, mask, fs, NPERSEG)
    sel = (f >= band[0]) & (f <= band[1])
    df = f[1] - f[0]
    _, lo, hi_b = _third_octave_bands()
    band_non = np.array([np.sum(p_non[(f >= a) & (f < b)]) * df for a, b in zip(lo, hi_b)])
    first.split = RepeatSplit(
        passes=len(recs),
        rec_power=float(np.mean(rec_p)), resid_power=float(np.mean(res_p)),
        resid_long_power=float(np.mean(long_p)), nonrep_power=float(np.sum(p_non[sel])),
        band_nonrep_db=10.0 * np.log10(np.maximum(band_non, 1e-30)),
        pass_delay_us=delays, pass_drift_ppm=drifts,
        pass_residual_db=[float(10 * np.log10(e / r)) for e, r in zip(res_p, rec_p)],
    )
    return first


def save_music_capture(folder: Path, music: np.ndarray, fs: int, rec, fs_rec: int,
                       summary: dict, info: dict, correction: Correction | None = None,
                       trim_db: float = 0.0, original: np.ndarray | None = None) -> Path:
    """Save one capture. `rec` is one recording or a list of them (repeat passes of the same excerpt).

    `music` is the excerpt as it was played. If it had a correction applied,
    the correction is stored with the capture, and so is `original`, the
    excerpt before correction.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"music_{datetime.now().strftime('%Y%m%d_%H%M%S')}.npz"
    recs = list(rec) if isinstance(rec, (list, tuple)) else [rec]
    extra = {f"rec_{k}": np.asarray(r, dtype=np.float32) for k, r in enumerate(recs[1:], start=2)}
    if correction is not None:
        extra.update(correction.arrays())
        extra["corr_trim_db"] = float(trim_db)
        if original is not None:
            extra["music_original"] = np.asarray(original, dtype=np.float32)
    np.savez_compressed(
        path, kind="music", music=np.asarray(music, dtype=np.float32), fs=fs,
        rec=np.asarray(recs[0], dtype=np.float32), fs_rec=fs_rec, passes=len(recs),
        summary=json.dumps(summary), info=json.dumps(info, default=str), **extra,
    )
    return path


def load_music_capture(path: Path, band: tuple[float, float] = (200.0, 8000.0)) -> MusicReport:
    d = np.load(Path(path), allow_pickle=False)
    sched = build_music_schedule(d["music"].astype(np.float64), int(d["fs"]))
    info = json.loads(str(d["info"]))
    info["loaded_from"] = str(path)
    passes = int(d["passes"]) if "passes" in d.files else 1
    recs = [d["rec"]] + [d[f"rec_{k}"] for k in range(2, passes + 1)]
    correction = Correction.from_arrays(d) if "corr_f" in d.files else None
    trim_db = float(d["corr_trim_db"]) if "corr_trim_db" in d.files else 0.0
    original = d["music_original"].astype(np.float64) if "music_original" in d.files else None
    return analyze_passes(sched, recs, int(d["fs_rec"]), info, band, correction, trim_db, original)


def apply_correction(music: np.ndarray, fs: int, correction: Correction) -> tuple[np.ndarray, float]:
    """Apply a correction to an excerpt, keeping its peak where it was.

    Returns the corrected excerpt and the level trim in dB (0 or negative)
    that was needed to stop the equalised peaks from exceeding the original
    peak level.
    """
    return correction.apply_within(music, fs, ceiling=float(np.max(np.abs(music))))
