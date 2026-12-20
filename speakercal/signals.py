"""Test signals and calibration schedules.

A schedule is one playback buffer made of marker chirps, test segments and
silent gaps. Markers and test segments never overlap, so the (nonlinear)
speaker never plays two signals at once.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal.windows import tukey


def db_to_lin(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def lin_to_db(x, floor: float = 1e-12):
    return 20.0 * np.log10(np.maximum(np.abs(x), floor))


@dataclass(frozen=True)
class MarkerSpec:
    """Linear chirp used as a timing marker."""

    f0: float = 1000.0
    f1: float = 8000.0
    dur: float = 0.030
    level_dbfs: float = -12.0


def marker_chirp(fs: int, spec: MarkerSpec = MarkerSpec()) -> np.ndarray:
    n = int(round(spec.dur * fs))
    t = np.arange(n) / fs
    k = (spec.f1 - spec.f0) / spec.dur
    x = np.sin(2.0 * np.pi * (spec.f0 * t + 0.5 * k * t * t))
    return db_to_lin(spec.level_dbfs) * x * tukey(n, 0.3)


@dataclass
class Segment:
    kind: str  # "marker" or "tone"
    start: int  # first sample in the playback buffer
    length: int
    freq: float = 0.0


@dataclass
class Schedule:
    fs: int
    samples: np.ndarray
    marker: np.ndarray
    marker_spec: MarkerSpec
    segments: list[Segment] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return len(self.samples) / self.fs

    def marker_starts(self) -> np.ndarray:
        return np.array([s.start for s in self.segments if s.kind == "marker"], dtype=np.int64)

    def tone_segments(self) -> list[Segment]:
        return [s for s in self.segments if s.kind == "tone"]


# Marker k is moved later by (k * STAGGER_STEP) mod STAGGER_SPAN samples at 48 kHz
# (scaled for other rates): up to 40 ms, and a different amount for each marker.
STAGGER_STEP, STAGGER_SPAN = 577, 1921
DEFAULT_TONE_HZ = 997.0


def marker_stagger(n_markers: int, fs: int, stagger: bool = True) -> list[int]:
    """Offset of each marker from its regular position, in samples.

    Audio reaches a device in buffers of 10, 20 or 40 ms. If every marker sat at
    the same point of that rhythm, a stream that loses or repeats buffers would
    damage every marker in exactly the same way, and the timing would still
    look perfect. Staggering puts each marker at a different point, so such a
    fault damages each marker differently and shows up.
    """
    if not stagger:
        return [0] * n_markers
    return [int(round(((k * STAGGER_STEP) % STAGGER_SPAN) * fs / 48000.0)) for k in range(n_markers)]


def build_sync_schedule(
    fs: int = 48000,
    n_markers: int = 12,
    interval: float = 1.0,
    lead_in: float = 0.5,
    tail: float = 0.5,
    gap: float = 0.2,
    tone_hz: float = DEFAULT_TONE_HZ,
    tone_level_dbfs: float = -20.0,
    marker_spec: MarkerSpec = MarkerSpec(),
    stagger: bool = True,
) -> Schedule:
    """Markers about every `interval` seconds with a steady tone between them.

    The tone is phase-continuous across segments (its phase is a function of
    the absolute sample index), so the phase measured in each segment shows
    clock drift directly: an uncorrected drift of d ppm turns the phase by
    360 * tone_hz * d * 1e-6 degrees per second.

    Two choices make a stream that loses audio visible (see marker_stagger):
    the markers are staggered, and the default tone is 997 Hz, which does not
    repeat in step with any audio buffer the way 1 kHz does.
    """
    if n_markers < 3:
        raise ValueError("need at least 3 markers")
    marker = marker_chirp(fs, marker_spec)
    m_len = len(marker)
    gap_n = int(round(gap * fs))
    offsets = marker_stagger(n_markers, fs, stagger)
    if interval * fs < m_len + 2 * gap_n + int(0.1 * fs) + max(offsets):
        raise ValueError("interval too short for marker, gaps and a tone segment")

    total = int(round((lead_in + (n_markers - 1) * interval + tail) * fs)) + m_len + max(offsets)
    x = np.zeros(total)
    segments: list[Segment] = []
    starts = [int(round((lead_in + k * interval) * fs)) + offsets[k] for k in range(n_markers)]
    tone_amp = db_to_lin(tone_level_dbfs)
    fade = int(0.010 * fs)
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade) / fade)

    for k, s in enumerate(starts):
        x[s : s + m_len] += marker
        segments.append(Segment("marker", s, m_len))
        if k + 1 < n_markers:
            t0 = s + m_len + gap_n
            t1 = starts[k + 1] - gap_n
            n = np.arange(t0, t1)
            tone = tone_amp * np.sin(2.0 * np.pi * tone_hz * n / fs)
            tone[:fade] *= ramp
            tone[-fade:] *= ramp[::-1]
            x[t0:t1] += tone
            segments.append(Segment("tone", t0, t1 - t0, tone_hz))

    return Schedule(fs=fs, samples=x, marker=marker, marker_spec=marker_spec, segments=segments)
