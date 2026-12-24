"""One synchronization run: analysis, summary numbers, and save/load."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from .integrity import Integrity, assess
from .signals import MarkerSpec, Schedule, build_sync_schedule, lin_to_db
from .sync import (
    ClockFit,
    MarkerHits,
    find_markers,
    fit_clock,
    relative_phase_deg,
    retime,
    retime_piecewise,
    tone_phasors,
)


@dataclass
class SyncReport:
    schedule: Schedule
    rec: np.ndarray
    fs_rec: int
    hits: MarkerHits
    clock: ClockFit
    aligned: np.ndarray  # recording on the playback timebase, one fitted rate
    aligned_pw: np.ndarray  # same, with a piecewise-linear map through the markers
    naive: np.ndarray  # recording with only the start offset removed
    tone_t: np.ndarray  # centre time of each tone segment, playback seconds
    phase_before_deg: np.ndarray
    phase_after_deg: np.ndarray
    phase_after_pw_deg: np.ndarray
    tone_level_dbfs: np.ndarray
    peak_dbfs: float
    noise_dbfs: float
    clipped: bool
    info: dict = field(default_factory=dict)  # device names, stream flags, truth
    integrity: Integrity | None = None  # did the audio arrive intact (see integrity.py)

    def summary(self) -> dict:
        c = self.clock
        used = np.isfinite(c.resid_s)
        return {
            "fs_play_hz": self.schedule.fs,
            "fs_rec_hz": self.fs_rec,
            "markers_found": int(np.sum(self.hits.ok)),
            "markers_total": int(len(self.hits.ok)),
            "start_offset_ms": c.offset_s * 1e3,
            "drift_ppm": c.drift_ppm,
            "resid_rms_us": c.resid_rms_s * 1e6,
            "resid_peak_us": float(np.max(np.abs(c.resid_s[used])) * 1e6),
            "discontinuities": int(len(c.bad_intervals)),
            "interval_threshold_us": c.threshold_s * 1e6,
            # Size of each break in recording samples: negative, the recording lost samples there.
            "discontinuity_samples": [round(float(c.interval_dev_s[k]) * self.fs_rec, 2) for k in c.bad_intervals],
            "marker_snr_db_min": float(np.min(self.hits.snr_db)),
            "marker_snr_db_median": float(np.median(self.hits.snr_db)),
            "phase_span_before_deg": float(np.ptp(self.phase_before_deg)),
            "phase_span_after_deg": float(np.ptp(self.phase_after_deg)),
            "phase_span_after_piecewise_deg": float(np.ptp(self.phase_after_pw_deg)),
            "rec_peak_dbfs": self.peak_dbfs,
            "rec_noise_dbfs": self.noise_dbfs,
            "clipped": bool(self.clipped),
            **(self.integrity.summary() if self.integrity is not None else {}),
        }


STEP_FLOOR_SAMPLES = 0.6  # the smallest jump between markers that counts as a break, in recording samples


def _mono(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x[:, 0] if x.ndim == 2 else x


def analyze(schedule: Schedule, rec: np.ndarray, fs_rec: int, info: dict | None = None) -> SyncReport:
    rec = _mono(rec)
    peak_in = float(np.max(np.abs(rec))) if len(rec) else 0.0
    if peak_in < 1e-6:  # below -120 dBFS: no real microphone is this quiet
        raise ValueError(
            "the recording is silent (digital zero): check that the microphone is not muted "
            "and that the correct input is selected"
        )
    hits = find_markers(rec, fs_rec, schedule.marker, schedule.fs, schedule.marker_starts(), schedule.marker_spec)
    # A break is flagged from 0.6 of a sample: one dropped or doubled sample is the smallest there
    # can be, and a device that slips one sample at a time must not read as clean (a UMIK-1 did,
    # every 6 s, under the earlier limit of 30 us). A jittery clock raises the limit by itself,
    # since it is never below six times the scatter of the intervals.
    clock = fit_clock(hits, min_threshold_s=STEP_FLOOR_SAMPLES / fs_rec)
    n_out = len(schedule.samples)

    aligned = retime(rec, fs_rec, schedule.fs, n_out, clock.ratio, clock.run_offsets, clock.run_starts_play)

    # What you would get by lining up the first marker and trusting the nominal rate.
    first = int(np.flatnonzero(hits.ok)[0])
    a_naive = hits.t_rec[first] - hits.t_play[first]
    naive = retime(rec, fs_rec, schedule.fs, n_out, 1.0, np.array([a_naive]))

    ok = hits.ok
    aligned_pw = retime_piecewise(rec, fs_rec, schedule.fs, n_out, hits.t_play[ok], hits.t_rec[ok], clock.ratio)

    tones = schedule.tone_segments()
    tone_t = np.array([(s.start + 0.5 * s.length) / schedule.fs for s in tones])
    ph_after = tone_phasors(aligned, schedule.fs, tones)
    ph_after_pw = tone_phasors(aligned_pw, schedule.fs, tones)
    ph_before = tone_phasors(naive, schedule.fs, tones)

    peak = float(np.max(np.abs(rec))) if len(rec) else 0.0
    lead = rec[: max(1, int((hits.t_rec[first] - 0.05) * fs_rec))]
    noise = float(np.sqrt(np.mean(lead**2))) if len(lead) > 100 else float("nan")

    return SyncReport(
        schedule=schedule,
        rec=rec,
        fs_rec=fs_rec,
        hits=hits,
        clock=clock,
        aligned=aligned,
        aligned_pw=aligned_pw,
        naive=naive,
        tone_t=tone_t,
        phase_before_deg=relative_phase_deg(ph_before),
        phase_after_deg=relative_phase_deg(ph_after),
        phase_after_pw_deg=relative_phase_deg(ph_after_pw),
        tone_level_dbfs=lin_to_db(np.abs(ph_after)),
        peak_dbfs=float(lin_to_db(peak)),
        noise_dbfs=float(lin_to_db(noise)) if np.isfinite(noise) else float("nan"),
        clipped=peak >= 0.999,
        info=dict(info or {}),
        integrity=assess(aligned, schedule, hits.ok),
    )


def save_capture(folder: Path, schedule_params: dict, rec: np.ndarray, fs_rec: int, summary: dict, info: dict) -> Path:
    """Save the raw recording and the parameters needed to rebuild the schedule."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = folder / f"sync_{stamp}.npz"
    np.savez_compressed(
        path,
        rec=np.asarray(rec, dtype=np.float32),
        fs_rec=fs_rec,
        schedule_params=json.dumps(schedule_params),
        summary=json.dumps(summary),
        info=json.dumps(info, default=str),
    )
    return path


def load_capture(path: Path) -> SyncReport:
    d = np.load(Path(path), allow_pickle=False)
    params = json.loads(str(d["schedule_params"]))
    spec = MarkerSpec(**params.pop("marker_spec", {}))
    # Captures made before the markers were staggered have no such entry: rebuild them as they were played.
    params.setdefault("stagger", False)
    schedule = build_sync_schedule(marker_spec=spec, **params)
    info = json.loads(str(d["info"]))
    info["loaded_from"] = str(path)
    return analyze(schedule, d["rec"], int(d["fs_rec"]), info)


def schedule_params(fs: int, n_markers: int, interval: float, tone_hz: float, tone_level_dbfs: float, spec: MarkerSpec,
                    stagger: bool = True) -> dict:
    return {
        "fs": fs,
        "n_markers": n_markers,
        "interval": interval,
        "tone_hz": tone_hz,
        "tone_level_dbfs": tone_level_dbfs,
        "marker_spec": asdict(spec),
        "stagger": bool(stagger),
    }
