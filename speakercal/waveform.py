"""How close the microphone's waveform is to the source, and the filter that brings it closer.

A flat response is not yet the same waveform: the frequencies must also arrive
together, and the reflections of the room must not be there. Two things here
deal with the waveform as a whole:

`waveform_match`  one number for the likeness of the two waveforms, worked out
                  from a measured impulse response. It is the correlation
                  between the source and what reaches the microphone, for a
                  source with equal energy in every octave of the band, after
                  the best single gain and delay. 1 is a perfect copy.

`design_timing`   a filter that corrects level and timing together. How much
                  of the room it takes on is set by its window, counted in
                  periods of each frequency: a few periods hold the speaker
                  and what arrives almost with it, the longest window holds
                  the whole room.

The longer the window, the closer the match at the microphone, and the less it
holds anywhere else: a reflection reaches a point a few centimetres away at
another time, and there the filter adds an echo instead of removing one. Part
of such an echo comes before the sound it belongs to, where nothing hides it.

A filter that moves some frequencies earlier than others has to wait for the
late ones, so it delays everything by a fixed time, `Timing.delay_s`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import irfft, rfft, rfftfreq

WHOLE_ROOM = 0.0  # the window setting that takes in everything measured
PERIODS = (4, 8, 16, 32, 64)  # the other settings offered
PRE_S = 0.1  # of the impulse response, how much ahead of the direct sound is used...
POST_S = 0.5  # ...and how much after it
FILTER_HZ = 20000.0  # a filter's response is kept up to here; above, it is 0 dB with the phase held
# The filter's delay is a whole number of these. A hundredth of a second is a whole number of
# samples at 44.1, 48, 88.2 and 96 kHz, so two filters can be lined up exactly at any of them.
DELAY_STEP_S = 0.01
MAX_DELAY_S = 0.25
ARRIVAL_HZ = (1000.0, 4000.0)  # the direct sound's arrival time is taken from this range


# ------------------------------------------------------------------ the number
@dataclass(frozen=True)
class WaveformMatch:
    correlation: float  # 0: nothing in common, 1: the same waveform
    delay_s: float  # the delay it was found at, from the direct sound
    upside_down: bool  # the best copy was the source turned upside down

    @property
    def inverted(self) -> bool:
        """The waveform is upside down, beyond doubt: with a poor match the better sign is chance."""
        return self.upside_down and self.correlation >= 0.5

    @property
    def residual_db(self) -> float:
        """What is left when the best copy of the source is subtracted, relative to the recording, in dB."""
        return float(10.0 * np.log10(max(1.0 - self.correlation**2, 1e-12)))

    @property
    def residual_pct(self) -> float:
        return float(100.0 * np.sqrt(max(1.0 - self.correlation**2, 0.0)))


def cut_out(ir_full: np.ndarray, i0: int, fs: int, pre_s: float = PRE_S, post_s: float = POST_S) -> np.ndarray:
    """The impulse response from pre_s before the direct sound to post_s after it, faded at both ends."""
    pre, post = int(round(pre_s * fs)), int(round(post_s * fs))
    x = np.roll(np.asarray(ir_full, dtype=np.float64), pre - i0)[: pre + post].copy()
    a, b = max(1, pre // 2), max(1, post // 10)
    x[:a] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(a) / a)
    x[-b:] *= 0.5 + 0.5 * np.cos(np.pi * (np.arange(b) + 1) / b)
    return x


def waveform_match(ir: np.ndarray, fs: int, band: tuple[float, float], at: int = 0) -> WaveformMatch:
    """Likeness of a source and its copy through the impulse response `ir`, inside `band`.

    `at` is the index of the direct sound, which the delay is counted from.
    """
    n = 1 << int(np.ceil(np.log2(max(len(ir), fs // 2))))
    f = rfftfreq(n, 1.0 / fs)
    sel = (f >= band[0]) & (f <= band[1])
    if not np.any(sel):
        raise ValueError("the band holds no measured frequencies")
    w = np.zeros(len(f))
    w[sel] = 1.0 / f[sel]  # equal energy in every octave
    X = rfft(ir, n)
    total = float(np.sum(w * np.abs(X) ** 2))
    if total <= 0:
        return WaveformMatch(0.0, 0.0, False)
    # The copy that fits best is found by sliding it along: the largest value of the correlation,
    # computed on a time grid 16 times finer than the samples.
    fine = 16
    full = np.zeros(n * fine // 2 + 1, dtype=complex)
    full[: len(f)] = w * X
    c = irfft(full, n * fine) * (n * fine / 2.0)
    k = int(np.argmax(np.abs(c)))
    lag = (k - n * fine if k > n * fine // 2 else k) / fine
    if lag < 0:
        lag += n  # the index is counted from the start of `ir`
    return WaveformMatch(float(min(abs(c[k]) / np.sqrt(np.sum(w) * total), 1.0)), (lag - at) / fs, bool(c[k] < 0))


# ------------------------------------------------------------------ the filter
def window_name(periods: float) -> str:
    return "whole room" if periods == WHOLE_ROOM else f"{periods:g} periods"


@dataclass
class Timing:
    """A filter that corrects level and timing, kept in a form that gives the same filter at any sample rate.

    The response is stored at every whole hertz from 0 to FILTER_HZ, without
    its delay. A whole hertz is one bin of a transform one second long, at
    whatever sample rate, and the filter is shorter than a second.
    """

    response: np.ndarray  # complex, one value per hertz
    periods: float  # the window: periods of each frequency, or WHOLE_ROOM
    delay_s: float  # everything comes out this much later
    length_s: float  # length of the filter, the delay included

    @property
    def name(self) -> str:
        return window_name(self.periods)

    def fir(self, fs: int) -> np.ndarray:
        fs = int(fs)
        k = np.arange(fs // 2 + 1)
        r = np.empty(len(k), dtype=complex)
        m = min(len(k), len(self.response))
        r[:m] = self.response[:m]
        r[m:] = np.exp(1j * np.angle(self.response[-1]))  # above the stored range: 0 dB, the phase held
        r = r * np.exp(-2j * np.pi * k * self.delay_s)
        h = irfft(r, fs)[: int(round(self.length_s * fs))]
        a, b = int(0.25 * self.delay_s * fs), len(h) // 8
        h[:a] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(a) / a)
        h[-b:] *= 0.5 + 0.5 * np.cos(np.pi * (np.arange(b) + 1) / b)
        return h

    def response_at(self, freqs: np.ndarray, fs: int = 48000) -> np.ndarray:
        """Complex response of the filter as it is built, without its delay."""
        n = 8 * fs
        f = rfftfreq(n, 1.0 / fs)
        # Read with the delay taken out: the phase then turns slowly enough to interpolate.
        r = rfft(self.fir(fs), n) * np.exp(2j * np.pi * f * self.delay_s)
        freqs = np.asarray(freqs, dtype=np.float64)
        return np.interp(freqs, f, r.real) + 1j * np.interp(freqs, f, r.imag)


def windowed_response(x: np.ndarray, at: int, fs: int, periods: float) -> np.ndarray:
    """Response at every whole hertz of an impulse response seen through a window `periods` long at each frequency.

    `at` is the index of the direct sound in `x`. WHOLE_ROOM uses all of `x`.
    The window is flat over its first half: one that falls from the start
    weakens whatever part of the band arrives a little late, and the filter
    then boosts what was never weak (2 dB, on a speaker with a late tweeter).
    """
    f = np.arange(fs // 2 + 1, dtype=np.float64)
    if periods == WHOLE_ROOM:
        return rfft(x, fs)
    t = (np.arange(len(x)) - at) / fs
    # One transform for each twelfth of an octave, and in between a blend of the two nearest.
    centres = 2.0 ** np.arange(np.log2(10.0), np.log2(fs / 2.0) + 1.0 / 12.0, 1.0 / 12.0)
    slices = np.empty((len(centres), len(f)), dtype=np.complex64)
    for i, fc in enumerate(centres):
        after = periods / fc
        before = min(after, 2.0 / fc)  # nothing but the ringing of the band limits comes ahead of the direct sound
        u = np.where(t >= 0, t / after, -t / before)
        slices[i] = rfft(x * (0.5 + 0.5 * np.cos(np.pi * np.clip(2.0 * u - 1.0, 0.0, 1.0))), fs)
    pos = np.interp(np.log(np.maximum(f, 1.0)), np.log(centres), np.arange(len(centres)))
    i = np.minimum(pos.astype(int), len(centres) - 2)
    a, k = pos - i, np.arange(len(f))
    return slices[i, k] * (1.0 - a) + slices[i + 1, k] * a


def arrival_s(x: np.ndarray, at: int, fs: int, band: tuple[float, float]) -> float:
    """When the direct sound arrives, counted from index `at`: its mean delay between 1 and 4 kHz.

    The filter moves the rest of the band to this moment. Every speaker keeps
    its own arrival time that way, so the balance of a pair in time, which
    places the sounds between them, is not changed.
    """
    lo, hi = max(band[0], ARRIVAL_HZ[0]), min(band[1], ARRIVAL_HZ[1])
    if hi < 1.5 * lo:
        lo, hi = band
    h = windowed_response(x, at, fs, 4.0)
    k = np.arange(int(lo), int(hi))
    turn = np.angle(h[k + 1] * np.conj(h[k]) * np.exp(2j * np.pi * at / fs))
    weight = np.abs(h[k]) ** 2 / k
    return float(np.sum(-turn / (2.0 * np.pi) * weight) / np.sum(weight))


def design_timing(ir_full: np.ndarray, i0: int, fs: int, band: tuple[float, float], weight: np.ndarray, periods: float,
                  max_boost_db: float, max_cut_db: float) -> Timing:
    """The filter that turns the windowed response into a single arrival at 0 dB, inside `band`.

    `weight` is how much of the level correction applies at each whole hertz
    from 0 to FILTER_HZ: 1 in the band, falling to 0 beyond it. Boost and cut
    are limited; where the limit is reached the timing is still corrected.
    """
    if periods != WHOLE_ROOM and periods < 1:
        raise ValueError("the timing window must be at least one period")
    x = cut_out(ir_full, i0, fs)
    at = int(round(PRE_S * fs))
    f = np.arange(int(min(FILTER_HZ, fs // 2 - 1)) + 1, dtype=np.float64)
    weight = np.asarray(weight, dtype=np.float64)[: len(f)]
    h = windowed_response(x, at, fs, periods)[: len(f)]
    h = h * np.exp(2j * np.pi * f * (at / fs + arrival_s(x, at, fs, band)))
    level = 20.0 * np.log10(np.maximum(np.abs(h), 1e-15))
    inb = (f >= band[0]) & (f <= band[1])
    target = float(np.sum(level[inb] / f[inb]) / np.sum(1.0 / f[inb]))
    gain = np.clip(target - level, -abs(max_cut_db), abs(max_boost_db)) * weight

    # Beyond the band the level correction fades out. The phase is corrected as far as that fade
    # reaches and then held. Fading it as well would pass through settings where the filter
    # cancels part of itself.
    phase = -np.angle(h)
    acts = np.flatnonzero(weight > 0)
    k_lo, k_hi = max(int(acts[0]), 1), int(acts[-1])
    phase[:k_lo] = phase[k_lo]
    phase[k_hi:] = phase[k_hi]
    ramp = min(20, k_lo)  # a real filter has no phase at 0 Hz: let go of it below 20 Hz
    phase[:ramp] *= np.arange(ramp) / ramp

    longest = POST_S if periods == WHOLE_ROOM else min(periods / band[0], POST_S)
    delay = float(np.clip(np.ceil(longest / DELAY_STEP_S - 1e-9) * DELAY_STEP_S, 2 * DELAY_STEP_S, MAX_DELAY_S))
    after = float(np.clip(3.0 * longest, 0.1, 0.65))
    return Timing((10.0 ** (gain / 20.0) * np.exp(1j * phase)).astype(np.complex64), float(periods),
                  round(delay, 6), round(delay + after, 6))
