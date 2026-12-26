"""Follow a steady pilot tone through a recording: the clock between the markers.

Two things can happen to a recording's timing between one marker chirp and
the next, and a sweep has no markers inside it.

Steps. A recording device can drop or double single samples (a UMIK-1 lost
one about every 6 s). The sweep itself cannot show it: in a room,
reverberation turns the phase of the recorded sweep by far more than one
sample does.

Wander. A playback device's clock need not hold one rate. A Bluetooth speaker
adjusts its own to the stream as it arrives: a JBL PartyBox slid from -50 to
-140 ppm over its first ten seconds and then wandered by tens of microseconds
over a few seconds more.

A steady tone shows both. In a room that is not changing, the phase of a
steady tone at the microphone stands still; whatever it does is the clock.
A lost sample moves everything after it one sample earlier, and the phase
jumps by exactly 360 degrees * f / fs within a few milliseconds: 90 degrees
for a 12 kHz pilot recorded at 48 kHz. Nothing else in a room makes a jump of
just that size that fast. What is left, slow and smooth, is the wander.

What the pilot cannot tell apart is a clock that wanders and a microphone
that is being moved: both change the delay. The second also changes the
level of the pilot a great deal, as the paths to the microphone change, and
makes jumps of every size; a pilot like that is not used.

At 12 kHz the pilot cannot tell a step of three samples from one the other
way. The rate it measures is reported so that it can be compared with the
rate the markers give; a step that was taken the wrong way shows there.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import butter, sosfiltfilt

BW_HZ = 150.0  # the pilot is followed in a band this wide either side of it
LAG_S = 0.006  # a jump is looked for between points this far either side of each moment
MIN_SNR_DB = 15.0  # below this over the noise at its frequency the pilot is not used
RATE_HZ = 2000.0  # the demodulated pilot is kept at about this many points per second
NOISE_BESIDE_HZ = 700.0  # where the noise is read when there is no quiet stretch to read it in
SMOOTH_S = 0.25  # what changes more slowly than this is wander, and is followed
MAX_ODD_JUMPS = 2  # more jumps than this that are not a whole sample: the pilot is not standing still
MAX_SCATTER_CYCLES = 0.1  # nor if what is left after steps and wander scatters by more than this (8 us at 12 kHz)
MAX_LEVEL_SPAN_DB = 6.0  # nor if its level moves by more than this: the paths to the microphone are changing
# While a song plays the level moves with nothing moving in the room: the speaker turns itself down in loud
# passages, and the pilot with it. (JBL PartyBox, 2026-12-25: 6.2 dB in both runs, with no odd jump and 0.4 us
# of scatter.) A microphone being moved still shows in the jumps and the scatter.
MAX_LEVEL_SPAN_MUSIC_DB = 12.0


@dataclass
class PilotTrack:
    hz: float
    found: bool = False
    snr_db: float = float("nan")  # the pilot over the noise at its frequency before playback began (or beside it)
    level_dbfs: float = float("nan")  # the pilot in the recording
    # Each step: (time in the recording in seconds, samples). Samples are negative where the
    # recording lost samples and positive where it repeated them, as in the clock check.
    steps: list = field(default_factory=list)
    in_hidden: list = field(default_factory=list)  # for each step: was it placed inside a hidden stretch
    unresolved: int = 0  # jumps that were not a whole sample: left alone, and counted
    rate_ppm: float = float("nan")  # recording clock against playback, from the pilot, steps taken out
    scatter_us: float = float("nan")  # what is left of the pilot's timing after rate, steps and wander
    steady: bool = True  # False: it was not standing still (something moved), so nothing is taken from it
    jumps_seen: int = 0  # every jump seen, whole samples or not, before that judgment
    level_span_db: float = 0.0  # how far the pilot's level moved through the run
    # The wander: how much later (positive) than its own steady rate the recording ran, at these
    # recording times. Empty if the pilot was not found or not steady.
    wander_t: np.ndarray = field(default_factory=lambda: np.zeros(0))
    wander_s: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def lost_before(self, t_rec) -> np.ndarray:
        """How many samples the recording had lost (net) before each recording time."""
        t_rec = np.atleast_1d(np.asarray(t_rec, dtype=np.float64))
        out = np.zeros(len(t_rec))
        for ts, n in self.steps:
            out += np.where(t_rec > ts, -n, 0.0)
        return out

    def wander_at(self, t_rec) -> np.ndarray:
        """The wander at any recording times, in seconds; held at its end values outside the pilot's span."""
        t_rec = np.atleast_1d(np.asarray(t_rec, dtype=np.float64))
        if len(self.wander_t) == 0:
            return np.zeros(len(t_rec))
        return np.interp(t_rec, self.wander_t, self.wander_s)

    @property
    def wander_span_us(self) -> float:
        return float(np.ptp(self.wander_s) * 1e6) if len(self.wander_s) else 0.0


def demodulate(x: np.ndarray, fs: int, hz: float) -> tuple[np.ndarray, np.ndarray]:
    """The complex amplitude of the tone at `hz` through the signal: (times, amplitude), at about RATE_HZ."""
    t = np.arange(len(x)) / fs
    z = np.asarray(x, dtype=np.float64) * np.exp(-2j * np.pi * hz * t)
    sos = butter(4, BW_HZ, fs=fs, output="sos")
    z = sosfiltfilt(sos, z.real) + 1j * sosfiltfilt(sos, z.imag)
    dec = max(1, int(round(fs / RATE_HZ)))
    return t[::dec], 2.0 * z[::dec]


def _wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def track_pilot(rec: np.ndarray, fs_rec: int, hz: float, span: tuple[float, float],
                hidden: list[tuple[float, float]] = (), quiet_until: float | None = None,
                max_level_span_db: float = MAX_LEVEL_SPAN_DB) -> PilotTrack:
    """Read the steps and the wander of a recording's timing from the pilot in it.

    `span` is where the pilot is to be followed, in recording time, and
    `hidden` the stretches inside it where something louder sits at the
    pilot's frequency (the sweep passing through it) and it cannot be seen.
    `quiet_until` is the recording time before which nothing is playing, for
    the noise the pilot is judged against; if the pilot starts well before
    `span` it has to be given, or the pilot would be compared with itself.
    `max_level_span_db` is how far the pilot's level may move before it is refused.
    """
    out = PilotTrack(hz=float(hz))
    t, z = demodulate(rec, fs_rec, hz)
    dt = float(t[1] - t[0])
    inside = (t >= span[0]) & (t <= span[1])
    clear = inside.copy()
    for a, b in hidden:
        clear &= ~((t >= a) & (t <= b))
    if np.sum(clear) < 200:
        return out
    mag = np.abs(z)
    level = float(np.median(mag[clear]))
    # The recording starts before the playback does: that stretch gives the noise at the pilot's
    # frequency. Its first tenth of a second is left out, and the median is used, not the mean
    # square: a click as the stream opens is not the noise the pilot has to stand clear of. (For
    # noise the rms of the magnitude is 1.2 times its median.)
    before = (t > 0.1) & (t < (span[0] - 0.15 if quiet_until is None else quiet_until))
    if np.sum(before) > 50:
        noise = 1.2011 * float(np.median(mag[before]))
    else:
        # No such stretch: a Bluetooth link can skip ahead as it wakes, and the playback then seems
        # to begin before the recording does. The noise beside the pilot, at frequencies nothing is
        # playing on while the pilot is clear of the sweep, stands in for it.
        beside = [np.abs(demodulate(rec, fs_rec, hz + df)[1])[clear] for df in (-NOISE_BESIDE_HZ, NOISE_BESIDE_HZ)]
        noise = 1.2011 * float(np.median(np.concatenate(beside)))
    out.level_dbfs = float(20 * np.log10(max(level, 1e-12)))
    out.snr_db = float(20 * np.log10(level / noise)) if noise == noise and noise > 0 else float("inf")
    if out.snr_db < MIN_SNR_DB or level < 1e-7:
        return out
    out.found = True

    # The phase is followed continuously (unwrapped at the full point rate), so that a turn of half
    # a cycle or more is known for what it is. The band the pilot is kept in makes every change a
    # smooth one a few milliseconds long, which is what lets it be followed.
    #
    # Phase advance across 2 * LAG_S, centred on each moment. Between steps it is small and nearly
    # constant (the two clocks' difference in rate); across a step it is that plus the jump.
    g = max(2, int(round(LAG_S / dt)))
    unit = 2.0 * np.pi * hz / fs_rec  # the jump one lost sample makes
    phase = np.unwrap(np.angle(z))
    k = np.arange(g, len(t) - g)
    ok = clear[k - g] & clear[k + g]
    adv = phase[k + g] - phase[k - g]
    # The rate may wander, so the baseline is the local one: the median over a quarter second.
    base_k = median_filter(np.where(ok, adv, np.median(adv[ok])), size=max(3, int(round(SMOOTH_S / dt)) | 1), mode="nearest")
    s = np.where(ok, (adv - base_k) / unit, 0.0)  # in samples lost

    # An event keeps this above half a sample for as long as it lies between the two points. Each
    # such stretch is one event, and its size is the net turn from just before it to just after.
    # That counts two samples lost a millisecond apart as two (a UMIK-1 did this; read off the
    # height of the stretch it had been counted as one).
    hot = np.abs(s) > 0.5
    steps, flags = [], []
    i = 0
    while i < len(s):
        if not hot[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(s) and hot[j + 1]:
            j += 1
        a, b = k[i] - g, k[j] + g  # the points either side of the whole event
        local = float(base_k[(i + j) // 2])
        net = (phase[b] - phase[a] - local * (b - a) / (2 * g)) / unit
        size = int(np.round(net))
        # If the pilot all but vanished on the way, its phasor went through zero: an instant turn of
        # half a cycle, and which way round it went is then anyone's guess.
        through_zero = float(np.min(mag[a : b + 1])) < 0.35 * level
        whole = size != 0 and abs(net - size) < 0.3 and (j - i + 1) >= g and not through_zero
        if whole:
            steps.append((float(t[k[(i + j) // 2]]), -size))
            flags.append(False)
        else:
            out.unresolved += 1
        i = j + 1

    # The phase with the steps taken off it: what is left is rate and wander, and is smooth.
    lost = np.zeros(len(t))
    for ts, n in steps:
        lost += np.where(t > ts, -n, 0.0)
    cont = phase - unit * lost

    # Across a hidden stretch the phase was not followed. Lines through the quarter second either
    # side say where it left and where it came back; what they differ by beyond the rate between
    # them is whole turns the following lost (taken out), and perhaps one sample's worth: a step
    # that fell inside, which is counted and placed at the middle of the stretch.
    for a, b in sorted(hidden):
        pre = clear & (t >= a - 0.27) & (t < a - 0.02)
        post = clear & (t > b + 0.02) & (t <= b + 0.27)
        if np.sum(pre) < 20 or np.sum(post) < 20:
            continue
        pa, pb = np.polyfit(t[pre] - a, cont[pre], 1), np.polyfit(t[post] - b, cont[post], 1)
        jump = pb[1] - pa[1] - 0.5 * (pa[0] + pb[0]) * (b - a)  # phase gained across the stretch, rate aside
        best = min((-1, 0, 1), key=lambda m: abs(_wrap(jump - m * unit)))
        rest = float(_wrap(jump - best * unit))
        if abs(rest) / unit > 0.35:  # not a whole sample either way: leave it, and say so
            best, rest = 0, float(_wrap(jump))
            out.unresolved += 1
        if best != 0:
            steps.append((0.5 * (a + b), -best))
            flags.append(True)
        cont = cont - np.where(t > 0.5 * (a + b), jump - rest, 0.0)  # the step and the lost turns, off what follows

    order = np.argsort([s_[0] for s_ in steps]) if steps else []
    out.steps = [steps[i] for i in order]
    out.in_hidden = [flags[i] for i in order]

    # Rate: a straight line through what is left. Wander: what moves slowly about that line.
    tc = t[clear]
    slope, icpt = np.polyfit(tc, cont[clear], 1)
    # r(t_rec) = p((t_rec - a) / b): against a reference at the nominal frequency the phase falls
    # at 2 * pi * hz * (b - 1) radians per second.
    out.rate_ppm = float(-slope / (2.0 * np.pi * hz) * 1e6)
    resid = cont[clear] - (slope * tc + icpt)
    w = max(3, int(round(SMOOTH_S / dt)) | 1)
    slow = uniform_filter1d(median_filter(resid, size=w, mode="nearest"), size=w, mode="nearest")
    out.scatter_us = float(np.std(resid - slow) / (2.0 * np.pi * hz) * 1e6)

    # All of this rests on the pilot's phase being the clock and nothing else. If the microphone,
    # or anything near it, moves during the run it is not: 7 mm of travel turns a 12 kHz pilot by
    # a quarter cycle, the same as one sample. Then jumps of every size appear, the pilot's level
    # swings as the paths to the microphone change, and what is left is far from smooth. In that
    # case nothing is taken from it. (Seen on 2026-12-23: a microphone carried 30 cm during a
    # sweep gave 18 false steps, 126 other jumps and a level that moved by 20 dB; held still it
    # gave one step, and a level steady to 1 dB.)
    lv = 20.0 * np.log10(np.maximum(uniform_filter1d(mag[clear], size=max(3, int(round(0.05 / dt)))), 1e-12))
    out.level_span_db = float(np.percentile(lv, 97.5) - np.percentile(lv, 2.5))
    out.jumps_seen = len(out.steps) + out.unresolved
    out.steady = (out.unresolved <= MAX_ODD_JUMPS and out.scatter_us <= MAX_SCATTER_CYCLES / hz * 1e6
                  and out.level_span_db <= max_level_span_db)
    if not out.steady:
        out.steps, out.in_hidden = [], []
        return out
    # Later than the steady rate is a phase that has fallen behind: the sign turns over.
    keep = slice(None, None, max(1, int(round(0.02 / dt))))
    out.wander_t = tc[keep]
    out.wander_s = (-slow / (2.0 * np.pi * hz))[keep]
    return out


def remove_pilot(y: np.ndarray, fs: int, hz: float, hidden: list[tuple[float, float]] = ()) -> np.ndarray:
    """Take the pilot out of a signal in which it has a steady frequency (the recording once it is retimed).

    Its amplitude and phase are followed slowly, a third of a second at a
    time, and carried straight across the hidden stretches, so that what is
    taken out there is the pilot and nothing of the sweep passing through.
    """
    t, z = demodulate(y, fs, hz)
    dt = float(t[1] - t[0])
    clear = np.ones(len(t), dtype=bool)
    for a, b in hidden:
        clear &= ~((t >= a) & (t <= b))
    if np.sum(clear) < 50:
        return y
    w = max(3, int(round(0.3 / dt)) | 1)
    idx = np.flatnonzero(clear)
    # A running median over the clear points only.
    sm = median_filter(z.real[idx], size=w, mode="nearest") + 1j * median_filter(z.imag[idx], size=w, mode="nearest")
    tt = np.arange(len(y)) / fs
    c = np.interp(tt, t[idx], sm.real) + 1j * np.interp(tt, t[idx], sm.imag)
    return y - (c * np.exp(2j * np.pi * hz * tt)).real
