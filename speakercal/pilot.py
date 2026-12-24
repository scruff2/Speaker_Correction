"""Follow a steady pilot tone through a recording, to find samples the recording lost or repeated.

A recording device can drop or double single samples (a UMIK-1 lost one about
every 6 s). Between two marker chirps that shows as a jump in their spacing,
but inside a sweep there are no markers, and the sweep itself cannot show it:
in a room, reverberation turns the phase of the recorded sweep by far more
than one sample does.

A steady tone can. In a room that is not changing, the phase of a steady tone
at the microphone stands still. A lost sample moves everything after it one
sample earlier, and the tone's phase jumps by exactly 360 degrees * f / fs:
120 degrees for a 16 kHz pilot recorded at 48 kHz. Nothing else in a room
makes a jump of just that size within a few milliseconds.

What the pilot does not do: it does not follow slow wander of the clock (that
is not a jump), and at 16 kHz it cannot tell a step of two samples from a step
of one the other way. The rate it measures is reported so that it can be
compared with the rate the markers give; a step that was taken the wrong way
shows there.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfiltfilt

BW_HZ = 150.0  # the pilot is followed in a band this wide either side of it
LAG_S = 0.006  # a jump is looked for between points this far either side of each moment
MIN_SNR_DB = 15.0  # below this over the noise at its frequency the pilot is not used
RATE_HZ = 2000.0  # the demodulated pilot is kept at about this many points per second
MAX_ODD_JUMPS = 2  # more jumps than this that are not a whole sample: the pilot is not standing still
MAX_SCATTER_CYCLES = 0.1  # nor if what is left after rate and steps scatters by more than this (8 us at 12 kHz)


@dataclass
class PilotTrack:
    hz: float
    found: bool = False
    snr_db: float = float("nan")  # the pilot over the noise at its frequency before playback began
    level_dbfs: float = float("nan")  # the pilot in the recording
    # Each step: (time in the recording in seconds, samples). Samples are negative where the
    # recording lost samples and positive where it repeated them, as in the clock check.
    steps: list = field(default_factory=list)
    in_hidden: list = field(default_factory=list)  # for each step: was it placed inside a hidden stretch
    unresolved: int = 0  # jumps that were not a whole sample: left alone, and counted
    rate_ppm: float = float("nan")  # recording clock against playback, from the pilot, steps taken out
    scatter_us: float = float("nan")  # what is left of the pilot's timing after rate and steps
    steady: bool = True  # False: its phase was not standing still (something moved), so no step is taken from it
    jumps_seen: int = 0  # every jump seen, whole samples or not, before that judgment

    def lost_before(self, t_rec) -> np.ndarray:
        """How many samples the recording had lost (net) before each recording time."""
        t_rec = np.atleast_1d(np.asarray(t_rec, dtype=np.float64))
        out = np.zeros(len(t_rec))
        for ts, n in self.steps:
            out += np.where(t_rec > ts, -n, 0.0)
        return out


def demodulate(x: np.ndarray, fs: int, hz: float) -> tuple[np.ndarray, np.ndarray]:
    """The complex amplitude of the tone at `hz` through the signal: (times, amplitude), at about RATE_HZ."""
    t = np.arange(len(x)) / fs
    z = np.asarray(x, dtype=np.float64) * np.exp(-2j * np.pi * hz * t)
    sos = butter(4, BW_HZ, fs=fs, output="sos")
    z = sosfiltfilt(sos, z.real) + 1j * sosfiltfilt(sos, z.imag)
    dec = max(1, int(round(fs / RATE_HZ)))
    return t[::dec], 2.0 * z[::dec]


def track_pilot(rec: np.ndarray, fs_rec: int, hz: float, span: tuple[float, float],
                hidden: list[tuple[float, float]] = ()) -> PilotTrack:
    """Find the steps in a recording from the pilot in it.

    `span` is where the pilot plays at full level, in recording time, and
    `hidden` the stretches inside it where something louder sits at the
    pilot's frequency (the sweep passing through it) and it cannot be seen.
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
    level = float(np.median(np.abs(z[clear])))
    # The recording starts before the playback does: that stretch gives the noise at the pilot's
    # frequency. Its first tenth of a second is left out, and the median is used, not the mean
    # square: a click as the stream opens is not the noise the pilot has to stand clear of. (For
    # noise the rms of the magnitude is 1.2 times its median.)
    before = (t > 0.1) & (t < span[0] - 0.15)
    noise = 1.2011 * float(np.median(np.abs(z[before]))) if np.sum(before) > 50 else float("nan")
    out.level_dbfs = float(20 * np.log10(max(level, 1e-12)))
    out.snr_db = float(20 * np.log10(level / noise)) if noise == noise and noise > 0 else float("inf")
    if out.snr_db < MIN_SNR_DB or level < 1e-7:
        return out
    out.found = True

    # The phase is followed continuously (unwrapped at the full point rate), so that a turn of half
    # a cycle or more is known for what it is. The band the pilot is kept in makes every change a
    # smooth one a few milliseconds long, which is what lets it be followed.
    #
    # Phase advance across 2 * LAG_S, centred on each moment. Between steps it is small and
    # constant (the two clocks' difference in rate); across a step it is that plus the jump.
    g = max(2, int(round(LAG_S / dt)))
    unit = 2.0 * np.pi * hz / fs_rec  # the jump one lost sample makes
    phase = np.unwrap(np.angle(z))
    mag = np.abs(z)
    k = np.arange(g, len(t) - g)
    ok = clear[k - g] & clear[k + g]
    adv = phase[k + g] - phase[k - g]
    base = float(np.median(adv[ok]))
    s = np.where(ok, (adv - base) / unit, 0.0)  # in samples lost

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
        net = (phase[b] - phase[a] - base * (b - a) / (2 * g)) / unit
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

    def compensated() -> np.ndarray:
        lost = np.zeros(len(t))
        for ts, n in steps:
            lost += np.where(t > ts, -n, 0.0)
        return z * np.exp(-1j * unit * lost)

    # A step inside a hidden stretch cannot be seen as it happens, but the pilot's phase after the
    # stretch then differs from its phase before by one sample's worth, the rate's share aside.
    rate_rad_s = base / (2 * g * dt)
    for a, b in hidden:
        zc = compensated()
        pre = clear & (t >= a - 0.12) & (t < a - 0.01)
        post = clear & (t > b + 0.01) & (t <= b + 0.12)
        if np.sum(pre) < 20 or np.sum(post) < 20:
            continue
        gap = float(np.mean(t[post]) - np.mean(t[pre]))
        jump = np.angle(np.mean(zc[post]) * np.conj(np.mean(zc[pre])) * np.exp(-1j * rate_rad_s * gap)) / unit
        size = int(np.round(jump))
        if abs(size) == 1 and abs(jump - size) < 0.3:
            steps.append((0.5 * (a + b), -size))
            flags.append(True)
        elif abs(jump) > 0.5:
            out.unresolved += 1
    order = np.argsort([s_[0] for s_ in steps]) if steps else []
    out.steps = [steps[i] for i in order]
    out.in_hidden = [flags[i] for i in order]

    # Rate and what is left: a straight line through the phase once the steps are out. The steps
    # are taken off the phase as it was followed, not off the pilot before following it again: a
    # step of half a cycle taken out in one go would leave a jump no one could follow either way.
    lost = np.zeros(len(t))
    for ts, n in out.steps:
        lost += np.where(t > ts, -n, 0.0)
    left = phase - unit * lost - rate_rad_s * t
    # Across a hidden stretch the phase was not followed and may have gained whole turns.
    edges = np.flatnonzero(np.diff(clear.astype(int)) == 1) + 1  # first clear point after each hidden stretch
    for e in edges:
        prev = np.flatnonzero(clear[:e])
        if len(prev) < 20:
            continue
        ahead = np.arange(e, min(e + 100, len(t)))
        ahead = ahead[clear[ahead]]
        turns = np.round((np.mean(left[ahead]) - np.mean(left[prev[-100:]])) / (2.0 * np.pi))
        left[e:] -= 2.0 * np.pi * turns
    ph = left[clear]
    tc = t[clear]
    slope, icpt = np.polyfit(tc, ph, 1)
    # r(t_rec) = p((t_rec - a) / b): against a reference at the nominal frequency the phase falls
    # at 2 * pi * hz * (b - 1) radians per second.
    out.rate_ppm = float(-(rate_rad_s + slope) / (2.0 * np.pi * hz) * 1e6)
    out.scatter_us = float(np.std(ph - (slope * tc + icpt)) / (2.0 * np.pi * hz) * 1e6)

    # All of this rests on the pilot's phase standing still between steps. If the microphone, or
    # anything near it, moves during the run it does not: 7 mm of travel turns a 12 kHz pilot by a
    # quarter cycle, the same as one sample. Then jumps of every size appear and what is left
    # after the "steps" is far from a straight line. In that case nothing is repaired. (Seen on
    # 2026-12-23: a microphone carried 30 cm during a sweep gave 18 false steps, 126 other jumps
    # and a scatter of 79 us; held still it gave one step and 0.5 us.)
    out.jumps_seen = len(out.steps) + out.unresolved
    out.steady = out.unresolved <= MAX_ODD_JUMPS and out.scatter_us <= MAX_SCATTER_CYCLES / hz * 1e6
    if not out.steady:
        out.steps, out.in_hidden = [], []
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
