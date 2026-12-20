"""Stream integrity: did the audio that was sent arrive intact?

Timing alone cannot answer that. A playback stream that loses every second
buffer still delivers the surviving part of each marker at the right moment,
so the clock fit looks perfect while music played through the same stream is
unlistenable. (Seen on 2026-12-19 with a USB receiver in event-driven
exclusive mode: three clock checks read 0.1 to 0.3 us while half the audio was
missing.)

Two measurements on the re-timed recording close that gap:

marker match   Every marker passes through the same speaker and room, so
               every recorded marker should have the same waveform. Each one
               is compared with the others; the score is 1 for identical
               waveforms. Because the markers are staggered against the
               buffer rhythm, a stream that loses buffers damages each marker
               differently and the scores fall.

tone jumps     Within one tone segment, after the room has settled, the tone's
               amplitude and phase are followed in 10 ms steps. A sound stream
               that is intact changes smoothly from one step to the next;
               missing, repeated or misplaced buffers make it jump. The figure
               is the rms change between steps 10 ms apart, as a percentage of
               the tone. The 997 Hz default matters: a 1 kHz tone repeats
               exactly every 10 ms, so a repeated buffer would be invisible.

A third figure, tone wobble, is the total variation of the tone within a
segment, slow changes included. It is not a stream fault: a person or object
moving in the room changes the reflected sound and makes a steady tone drift
in level and phase over tenths of a second. It is reported as an indication
of how still the room was.

The verdict uses medians over the markers and over the tone segments, so one
marker or one segment disturbed by a noise in the room does not fail a run.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.signal import hilbert
from scipy.signal.windows import tukey

MATCH_MIN = 0.90  # markers scoring below this do not look like one another
JUMP_MAX_PCT = 10.0  # a tone changing by more than this in 10 ms is not arriving intact
WOBBLE_NOTE_PCT = 10.0  # above this the room was probably not still
SETTLE_S = 0.25  # start of each tone segment left out while the room builds up
MIN_TONE_S = 0.10  # shortest stretch of settled tone worth measuring


def _stat(values: np.ndarray, fn) -> float:
    return float(fn(values)) if np.any(np.isfinite(values)) else float("nan")


@dataclass
class Integrity:
    marker_match: np.ndarray  # per marker; NaN where the marker was not found
    tone_jump_pct: np.ndarray  # per tone segment; NaN where the segment is too short
    tone_wobble_pct: np.ndarray  # per tone segment; NaN where the segment is too short
    staggered: bool  # markers sit at different points of the buffer rhythm

    @property
    def match_min(self) -> float:
        return _stat(self.marker_match, np.nanmin)

    @property
    def match_median(self) -> float:
        return _stat(self.marker_match, np.nanmedian)

    @property
    def jump_median(self) -> float:
        return _stat(self.tone_jump_pct, np.nanmedian)

    @property
    def jump_max(self) -> float:
        return _stat(self.tone_jump_pct, np.nanmax)

    @property
    def wobble_max(self) -> float:
        return _stat(self.tone_wobble_pct, np.nanmax)

    @property
    def match_ok(self) -> bool | None:
        return None if not np.isfinite(self.match_median) else bool(self.match_median >= MATCH_MIN)

    @property
    def jump_ok(self) -> bool | None:
        return None if not np.isfinite(self.jump_median) else bool(self.jump_median <= JUMP_MAX_PCT)

    @property
    def ok(self) -> bool | None:
        """True or False when at least one measurement could be made, None when neither could."""
        results = [r for r in (self.match_ok, self.jump_ok) if r is not None]
        return None if not results else all(results)

    @property
    def room_still(self) -> bool | None:
        return None if not np.isfinite(self.wobble_max) else bool(self.wobble_max <= WOBBLE_NOTE_PCT)

    def summary(self) -> dict:
        return {
            "integrity_ok": self.ok,
            "marker_match_min": self.match_min,
            "marker_match_median": self.match_median,
            "tone_jump_median_pct": self.jump_median,
            "tone_jump_max_pct": self.jump_max,
            "tone_wobble_max_pct": self.wobble_max,
            "markers_staggered": bool(self.staggered),
        }


def _similarity(a: np.ndarray, b: np.ndarray, fs: int, up: int = 8, max_lag_s: float = 0.001) -> float:
    """Peak of the normalised cross-correlation envelope of two segments, 0 to 1.

    The envelope is used so that a small delay between the two (a fraction of
    a sample is normal after re-timing) does not lower the score.
    """
    n = len(a)
    nfft = next_fast_len(2 * n)
    c = irfft(rfft(a, nfft) * np.conj(rfft(b, nfft)), nfft * up) * up
    env = np.abs(hilbert(c))
    m = int(max_lag_s * fs) * up
    peak = max(float(np.max(env[: m + 1])), float(np.max(env[-m:])))
    den = float(np.sqrt(np.sum(a * a) * np.sum(b * b)))
    return peak / den if den > 0 else 0.0


def marker_match(aligned: np.ndarray, fs: int, starts: np.ndarray, m_len: int, ok: np.ndarray) -> np.ndarray:
    """How closely each recorded marker resembles the others: its median similarity to them."""
    pad, post = int(0.002 * fs), int(0.005 * fs)
    n = pad + m_len + post
    win = tukey(n, 0.1)
    segs = {}
    for k, s in enumerate(starts):
        a = int(s) - pad
        if ok[k] and a >= 0 and a + n <= len(aligned):
            segs[k] = aligned[a : a + n] * win
    out = np.full(len(starts), np.nan)
    keys = list(segs)
    if len(keys) < 3:
        return out
    sim = np.ones((len(keys), len(keys)))
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            sim[i, j] = sim[j, i] = _similarity(segs[keys[i]], segs[keys[j]], fs)
    for i, k in enumerate(keys):
        out[k] = float(np.median(np.delete(sim[i], i)))
    return out


def tone_steadiness(aligned: np.ndarray, fs: int, segments, settle_s: float = SETTLE_S, trim_s: float = 0.02,
                    win_s: float = 0.010, hop_s: float = 0.005) -> tuple[np.ndarray, np.ndarray]:
    """Jumps and wobble of each tone segment, both in percent of the tone.

    The tone is brought down to zero frequency and averaged in overlapping
    10 ms windows. `jump` is the rms change between windows 10 ms apart (which
    share no samples); `wobble` is the rms distance of all windows from their
    middle value.
    """
    win, hop = int(win_s * fs), int(hop_s * fs)
    apart = max(1, int(round(win / hop)))
    w = np.hanning(win)
    jump = np.full(len(segments), np.nan)
    wobble = np.full(len(segments), np.nan)
    for i, seg in enumerate(segments):
        n0 = seg.start + int(settle_s * fs)
        n1 = min(seg.start + seg.length - int(trim_s * fs), len(aligned))
        if n1 - n0 < int(MIN_TONE_S * fs) or seg.freq <= 0:
            continue
        idx = np.arange(n0, n1)
        z = aligned[idx] * np.exp(-2j * np.pi * seg.freq * idx / fs)
        ph = np.array([2.0 * np.sum(z[a : a + win] * w) / np.sum(w) for a in range(0, len(z) - win + 1, hop)])
        level = float(np.median(np.abs(ph)))
        if level <= 0 or len(ph) <= apart:
            continue
        ref = np.median(ph.real) + 1j * np.median(ph.imag)
        jump[i] = 100.0 * float(np.sqrt(np.mean(np.abs(ph[apart:] - ph[:-apart]) ** 2))) / level
        wobble[i] = 100.0 * float(np.sqrt(np.mean(np.abs(ph - ref) ** 2))) / level
    return jump, wobble


def assess(aligned: np.ndarray, schedule, marker_ok: np.ndarray) -> Integrity:
    """All measurements for one clock-check run. `aligned` is the recording on the playback timebase."""
    fs = schedule.fs
    starts = schedule.marker_starts()
    gaps = np.diff(starts)
    jump, wobble = tone_steadiness(aligned, fs, schedule.tone_segments())
    return Integrity(
        marker_match=marker_match(aligned, fs, starts, len(schedule.marker), np.asarray(marker_ok, dtype=bool)),
        tone_jump_pct=jump,
        tone_wobble_pct=wobble,
        staggered=bool(len(gaps) > 1 and np.ptp(gaps) > 1),
    )
