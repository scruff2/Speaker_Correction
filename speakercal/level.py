"""Level check: a steady test signal and a meter, for setting the volume before a measurement.

A measurement plays for a fixed few seconds, which is no time in which to set
a volume control. The level check plays a steady noise for as long as wanted
and shows, live, how far the microphone hears it above the noise of the room,
and what a sweep played at the same level would therefore achieve.

The signal is noise confined to the band a correction acts in, 200 Hz to
8 kHz, with equal power in each octave. Its peaks are at the level that is
set, which cannot be above the limit for a sweep, so it is never louder than
the sweep it stands in for.

The meter listens in the same band. Before the noise starts it listens to the
room alone; the figure that matters afterwards is the noise over that.

The prediction for a sweep rests on six real sweeps (laptop speaker and LRS+,
2026-12-20 and 2026-12-23): the sweep's "direct sound over noise" came out 5
to 8 dB above the sweep's own level over the room noise in this band. A sweep
is a sine, steadier than noise with the same peaks, and sits higher than this
signal by the difference in their crest factors, less the treble relief. The
prediction is good to about 5 dB.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

from .spl import a_weighting
from .sweep import MAX_SWEEP_DBFS

BAND = (200.0, 8000.0)
MAX_LEVEL_DBFS = MAX_SWEEP_DBFS  # the check is never louder than a sweep may be
SWEEP_GAIN_DB = 7.0  # a sweep's direct sound over noise, less its own in-band level over the room noise
SWEEP_CREST_DB = 5.0  # a sweep's peak over its in-band rms: 3 dB for a sine, about 2 more for treble relief
GOOD_SNR_DB = 40.0  # the same thresholds as the sweep's own Direct sound over noise readout
LOW_SNR_DB = 25.0
HOT_PEAK_DBFS = -6.0  # the microphone's peaks should stay below this
ROOM_S = 1.0  # how long the room is listened to before the noise starts
RAMP_S = 1.0  # the noise comes up over this long


def band_noise(fs: int, seconds: float = 4.0, level_dbfs: float = MAX_LEVEL_DBFS, band: tuple = BAND,
               seed: int = 0) -> np.ndarray:
    """Noise confined to `band` with equal power per octave, peaks at `level_dbfs`.

    The buffer is one period of a periodic signal, so playing it end to end,
    over and over, has no click at the join.
    """
    if level_dbfs > MAX_LEVEL_DBFS + 1e-9:
        raise ValueError(f"level {level_dbfs:.0f} dBFS is above the limit of {MAX_LEVEL_DBFS:.0f} dBFS")
    if band[1] > 0.45 * fs:
        raise ValueError(f"the band must stay below {0.45 * fs:.0f} Hz at this sample rate")
    n = int(round(seconds * fs))
    f = np.fft.rfftfreq(n, 1.0 / fs)
    inside = (f >= band[0]) & (f <= band[1])
    rng = np.random.default_rng(seed)
    spec = np.zeros(len(f), dtype=np.complex128)
    spec[inside] = np.exp(2j * np.pi * rng.random(int(np.sum(inside)))) / np.sqrt(f[inside])  # pink: power falls as 1/f
    x = np.fft.irfft(spec, n)
    return x * (10.0 ** (level_dbfs / 20.0) / np.max(np.abs(x)))


def crest_db(x: np.ndarray) -> float:
    return float(20.0 * np.log10(np.max(np.abs(x)) / np.sqrt(np.mean(np.square(x)))))


def _db(v: float) -> float:
    return float(20.0 * np.log10(max(v, 1e-12)))


@dataclass
class Reading:
    level_dbfs: float  # the microphone, in band, rms over the last fraction of a second
    peak_dbfs: float  # the microphone's largest sample of late, whole band: what could clip
    noise_dbfs: float  # the room alone, in band (NaN until it has been listened to)
    over_noise_db: float
    sweep_snr_db: float  # what a sweep at the same level would read as Direct sound over noise
    a_dbfs: float = float("nan")  # the level with the A weighting, whole band

    def verdict(self) -> tuple[str, str]:
        """What to do, in a line, and how to take it: good, warn, bad or dim."""
        if self.peak_dbfs >= -1.0:
            return f"The microphone is clipping (peak {self.peak_dbfs:.0f} dBFS): turn down.", "bad"
        if self.noise_dbfs != self.noise_dbfs:
            return "Listening to the room...", "dim"
        if self.peak_dbfs >= HOT_PEAK_DBFS:
            return f"Loud enough, and close to the microphone's limit (peak {self.peak_dbfs:.0f} dBFS): go no higher.", "warn"
        if self.sweep_snr_db >= GOOD_SNR_DB:
            return f"Good. A sweep at this level should read about {self.sweep_snr_db:.0f} dB over noise.", "good"
        short = GOOD_SNR_DB - self.sweep_snr_db
        if self.sweep_snr_db >= LOW_SNR_DB:
            return (f"Usable: a sweep should read about {self.sweep_snr_db:.0f} dB over noise. "
                    f"{short:.0f} dB more would make it good."), "warn"
        return (f"Too quiet: a sweep would read about {self.sweep_snr_db:.0f} dB over noise. Turn up by {short:.0f} dB, "
                "or move the microphone closer."), "bad"


class LevelMeter:
    """Follows the microphone's level in the band, block by block as the recording arrives."""

    def __init__(self, fs: int, signal_crest_db: float, band: tuple = BAND, window_s: float = 0.4,
                 peak_hold_s: float = 1.5):
        self.fs = int(fs)
        self.signal_crest_db = float(signal_crest_db)
        self._sos = butter(4, [band[0], min(band[1], 0.45 * fs)], btype="band", fs=fs, output="sos")
        self._zi = sosfilt_zi(self._sos) * 0.0
        self._a_sos = a_weighting(fs)
        self._a_zi = np.zeros((len(self._a_sos), 2))
        self._a_recent = np.zeros(0)
        self._win = max(1, int(window_s * fs))
        self._hold = max(1, int(peak_hold_s * fs))
        self._recent = np.zeros(0)  # in-band samples, the last window's worth
        self._raw = np.zeros(0)  # unfiltered, for the peak
        self._all_sq, self._all_n = 0.0, 0  # in band, since the last mark
        self.noise_rms = float("nan")
        self.seconds = 0.0

    def feed(self, block: np.ndarray) -> None:
        x = np.asarray(block, dtype=np.float64)
        x = x[:, 0] if x.ndim == 2 else x
        if len(x) == 0:
            return
        y, self._zi = sosfilt(self._sos, x, zi=self._zi)
        self._recent = np.concatenate([self._recent, y])[-self._win :]
        a, self._a_zi = sosfilt(self._a_sos, x, zi=self._a_zi)
        self._a_recent = np.concatenate([self._a_recent, a])[-self._win :]
        self._raw = np.concatenate([self._raw, x])[-self._hold :]
        self._all_sq += float(np.sum(y * y))
        self._all_n += len(y)
        self.seconds += len(x) / self.fs

    def mark_room(self) -> float:
        """Take everything heard since the start (or the last mark) as the room on its own."""
        self.noise_rms = float(np.sqrt(self._all_sq / max(self._all_n, 1)))
        self._all_sq, self._all_n = 0.0, 0
        return self.noise_rms

    def since_mark_dbfs(self) -> float:
        """The level in the band, averaged since the last mark."""
        return _db(np.sqrt(self._all_sq / max(self._all_n, 1)))

    def mark(self) -> None:
        self._all_sq, self._all_n = 0.0, 0

    def reading(self) -> Reading:
        level = float(np.sqrt(np.mean(self._recent**2))) if len(self._recent) else 0.0
        peak = float(np.max(np.abs(self._raw))) if len(self._raw) else 0.0
        over = _db(level) - _db(self.noise_rms) if self.noise_rms == self.noise_rms else float("nan")
        # A sweep with the same peaks sits higher in this band than the noise does, by the difference in crest.
        sweep = over + (self.signal_crest_db - SWEEP_CREST_DB) + SWEEP_GAIN_DB
        return Reading(_db(level), _db(peak), _db(self.noise_rms) if self.noise_rms == self.noise_rms else float("nan"),
                       over, sweep, _db(np.sqrt(np.mean(self._a_recent**2))) if len(self._a_recent) else float("nan"))
