"""The level check: its noise, its meter, and what the meter says a sweep will achieve."""
import numpy as np
import pytest

from speakercal.level import (BAND, GOOD_SNR_DB, LOW_SNR_DB, MAX_LEVEL_DBFS, LevelMeter, band_noise, crest_db)
from speakercal.sim import simulate_chain
from speakercal.sweep import MAX_SWEEP_DBFS, SweepSpec, analyze_sweep, build_sweep_schedule

FS = 48000


def test_noise_is_in_the_band_at_the_set_level_and_loops_without_a_click():
    assert MAX_LEVEL_DBFS == MAX_SWEEP_DBFS == -20.0
    x = band_noise(FS, 4.0, -20.0)
    assert len(x) == 4 * FS and abs(np.max(np.abs(x)) - 0.1) < 1e-9  # peaks at the level, never above
    with pytest.raises(ValueError, match="above the limit"):
        band_noise(FS, 4.0, -19.0)
    with pytest.raises(ValueError, match="band must stay below"):
        band_noise(16000, 4.0, -20.0)
    assert abs(np.max(np.abs(band_noise(FS, 4.0, -40.0))) - 0.01) < 1e-9
    spec = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(len(x), 1.0 / FS)
    inside = (f >= BAND[0]) & (f <= BAND[1])
    assert np.sum(spec[inside]) > 0.999999 * np.sum(spec)  # nothing outside 200 Hz to 8 kHz
    # Equal power in every octave.
    octaves = [np.sum(spec[(f >= lo) & (f < 2 * lo)]) for lo in (250.0, 500.0, 1000.0, 2000.0, 4000.0)]
    assert np.max(np.abs(10 * np.log10(np.array(octaves) / octaves[0]))) < 1.0
    # One period of a periodic signal: laid end to end, the join is like any other pair of neighbours.
    steps = np.abs(np.diff(x))
    assert abs(x[0] - x[-1]) < np.percentile(steps, 99.9)
    assert 8.0 < crest_db(x) < 15.0
    assert np.array_equal(x, band_noise(FS, 4.0, -20.0))  # the same every time


def meter_with_room(room_rms, seed=0):
    rng = np.random.default_rng(seed)
    noise = band_noise(FS, 4.0, -20.0)
    m = LevelMeter(FS, crest_db(noise))
    m.feed(rng.normal(0.0, room_rms, FS))  # a second of the room alone
    return m, noise, rng


def test_meter_reads_the_noise_over_the_room():
    m, noise, rng = meter_with_room(1e-4)
    before = m.reading()
    assert before.noise_dbfs != before.noise_dbfs and before.verdict() == ("Listening to the room...", "dim")
    m.mark_room()
    # The room's noise is white here and the meter listens only in the band: a third of its power.
    assert abs(m.reading().noise_dbfs - (20 * np.log10(1e-4) + 10 * np.log10(7800.0 / 24000.0))) < 0.7
    heard = 0.05 * noise  # the speaker and the path take 26 dB off
    for start in range(0, FS, 4800):  # arrives in blocks, as from a sound card
        m.feed(heard[start : start + 4800] + rng.normal(0.0, 1e-4, 4800))
    r = m.reading()
    want_level = 20 * np.log10(np.sqrt(np.mean(heard[:FS] ** 2)))
    assert abs(r.level_dbfs - want_level) < 1.0
    assert abs(r.over_noise_db - (r.level_dbfs - r.noise_dbfs)) < 1e-9 and 20.0 < r.over_noise_db < 40.0
    assert abs(r.peak_dbfs - 20 * np.log10(0.005)) < 1.0
    # The same recording fed in other block sizes reads the same.
    m2, _, rng2 = meter_with_room(1e-4)
    m2.mark_room()
    m2.feed(heard[:FS] + rng2.normal(0.0, 1e-4, FS))
    assert abs(m2.reading().level_dbfs - r.level_dbfs) < 0.3
    # A stereo block is taken by its first channel.
    m2.feed(np.stack([heard[:480], np.zeros(480)], axis=1))


def test_verdict_tells_what_to_do():
    def verdict(gain, room=1e-4):
        m, noise, rng = meter_with_room(room)
        m.mark_room()
        m.feed(gain * noise[:FS] + rng.normal(0.0, room, FS))
        return m.reading(), m.reading().verdict()

    r, (text, kind) = verdict(0.002)
    assert kind == "bad" and text.startswith("Too quiet") and r.sweep_snr_db < LOW_SNR_DB and "Turn up by" in text
    r, (text, kind) = verdict(0.02)
    assert kind == "warn" and text.startswith("Usable") and LOW_SNR_DB <= r.sweep_snr_db < GOOD_SNR_DB
    r, (text, kind) = verdict(0.5)
    assert kind == "good" and text.startswith("Good") and r.sweep_snr_db >= GOOD_SNR_DB
    # Near the microphone's limit it says to go no higher, and at the limit to turn down.
    r, (text, kind) = verdict(6.0)
    assert kind == "warn" and "go no higher" in text and -6.0 <= r.peak_dbfs < -1.0
    r, (text, kind) = verdict(12.0)
    assert kind == "bad" and "clipping" in text
    # Each 10 dB more at the microphone is 10 dB more predicted for the sweep.
    a, b = verdict(0.01)[0], verdict(0.0316)[0]
    assert abs((b.sweep_snr_db - a.sweep_snr_db) - 10.0) < 0.7


def test_loop_playback_fades_in_wraps_and_fades_out():
    """The output side of the live loop, driven by hand: no sound card is opened."""
    import threading

    from speakercal.audio_io import LiveLoop

    loop = LiveLoop.__new__(LiveLoop)  # the streams are what __init__ opens; the callback needs only these
    fs = 1000
    ramp = 0.1 + 0.001 * np.arange(250, dtype=np.float32)  # a quarter-second buffer that is easy to recognise
    loop._loop = np.stack([ramp, np.zeros_like(ramp)], axis=1)
    loop._pos, loop._gain, loop._target = 0, 0.0, 0.0
    loop._step, loop._step_down = 1.0 / (1.0 * fs), 1.0 / (0.2 * fs)
    loop._lock, loop._blocks, loop.overflows, loop.underflows = threading.Lock(), [], 0, 0

    def play(frames):
        out = np.full((frames, 2), 9.0, dtype=np.float32)
        loop._on_output(out, frames, None, None)
        return out

    assert np.all(play(100) == 0.0)  # silent until the sound is switched on
    loop.sound_on()
    out = np.concatenate([play(128) for _ in range(10)])  # 1.28 s, across several wraps of the buffer
    gain = out[:, 0] / loop._loop[(100 + np.arange(len(out))) % 250, 0]
    assert np.all(np.diff(gain) >= -1e-6) and abs(gain[499] - 0.5) < 0.01  # rises evenly: half way after half a second
    assert np.allclose(gain[1000:], 1.0, atol=1e-5) and loop.gain == 1.0  # and is at full level after one
    assert np.all(out[:, 1] == 0.0) and np.max(np.abs(out)) <= float(ramp.max()) + 1e-6  # one channel, never above the buffer
    loop.sound_off()
    tail = play(300)
    assert tail[0, 0] > 0 and np.all(tail[200:] == 0.0) and loop.gain == 0.0  # gone in a fifth of a second
    # The recording side hands over what has arrived since it was last asked, once.
    loop._on_input(np.ones((5, 1), dtype=np.float32), 5, None, None)
    loop._on_input(2 * np.ones((3, 1), dtype=np.float32), 3, None, None)
    assert list(loop.read()) == [1, 1, 1, 1, 1, 2, 2, 2] and len(loop.read()) == 0


def test_prediction_for_a_sweep_holds_on_the_simulated_chain():
    """Play the check's noise and then a sweep through the same chain with the same noise, and compare."""
    for noise_dbfs in (-75.0, -60.0):
        check = band_noise(FS, 4.0, -20.0)
        rec, _ = simulate_chain(np.concatenate([np.zeros(FS), check]), FS, FS, ppm=0.0, nonlinearity=0.0,
                                noise_dbfs=noise_dbfs, offset_s=0.0)
        m = LevelMeter(FS, crest_db(check))
        m.feed(rec[: int(0.9 * FS)])
        m.mark_room()
        m.feed(rec[int(1.5 * FS) : int(4.5 * FS)])
        predicted = m.reading().sweep_snr_db
        spec = SweepSpec(level_dbfs=-20.0)
        sched = build_sweep_schedule(FS, spec)
        got = analyze_sweep(sched, spec, simulate_chain(sched.samples, FS, FS, ppm=30.0, nonlinearity=0.0,
                                                        noise_dbfs=noise_dbfs)[0], FS).snr_db
        assert abs(predicted - got) < 8.0, (noise_dbfs, predicted, got)
