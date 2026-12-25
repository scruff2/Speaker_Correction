"""The waveform match and the timing correction, against chains whose impulse response is known."""
import re

import numpy as np
import pytest
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

from speakercal import cli
from speakercal.apo import config_text, export_apo, headroom_db, impulse_pair
from speakercal.apo_live import BYPASS, ON, read_state, set_state
from speakercal.batch import Job, run_job
from speakercal.correct import (
    Correction, design_correction, design_timing_correction, export_corrected_wav, flatness_db, predict_match,
    smoothed_response_db,
)
from speakercal.correction_view import same_correction
from speakercal.sim import simulate_chain
from speakercal.sweep import SweepSpec, analyze_sweep, build_sweep_schedule, load_sweep_capture, save_sweep_capture
from speakercal.waveform import WHOLE_ROOM, waveform_match, window_name

FS = 48000
BAND = (200.0, 8000.0)


def impulse(taps, n=FS):
    """An impulse response from (time in s, gain) pairs, starting at index 0."""
    h = np.zeros(n)
    for t, g in taps:
        h[int(round(t * FS))] += g
    return h


def speaker(reflections=(), fs=FS, n=None):
    """A two-way speaker whose halves do not add up in time, with reflections: flat enough, but not the waveform."""
    n = n or fs
    x = np.zeros(n)
    x[0] = 1.0
    low = sosfilt(butter(4, 1500.0, "low", fs=fs, output="sos"), x)
    high = sosfilt(butter(4, 1500.0, "high", fs=fs, output="sos"), x)
    d = int(round(0.0002 * fs))
    y = low + np.concatenate([np.zeros(d), high[: n - d]])
    out = y.copy()
    for t, g in reflections:
        k = int(round(t * fs))
        out[k:] += g * y[: n - k]
    return out


ROOM = ((0.0043, 0.45), (0.0117, -0.35), (0.031, 0.3), (0.072, 0.2))


def test_match_of_known_waveforms():
    m = waveform_match(impulse([(0.01, 0.3)]), FS, BAND, at=480)
    assert m.correlation > 0.99999 and abs(m.delay_s) < 1e-6 and not m.inverted  # a quieter, later copy is a perfect copy
    m = waveform_match(impulse([(0.01, -2.0)]), FS, BAND)
    assert m.correlation > 0.99999 and m.inverted and abs(m.delay_s - 0.01) < 1e-6
    # Hardly any likeness: which way up fits better is chance, and is not reported.
    noise = np.random.default_rng(3).normal(size=FS // 2)
    for h in (noise, -noise):
        assert waveform_match(h, FS, BAND).correlation < 0.5 and not waveform_match(h, FS, BAND).inverted
    # One reflection as strong as the direct sound and far away from it: half the power is something else.
    m = waveform_match(impulse([(0.0, 1.0), (0.2, 1.0)]), FS, BAND)
    assert abs(m.correlation - np.sqrt(0.5)) < 0.01 and abs(m.residual_db + 3.0) < 0.1
    # A reflection of -20 dB leaves 10 % over.
    m = waveform_match(impulse([(0.0, 1.0), (0.2, 0.1)]), FS, BAND)
    assert abs(m.residual_pct - 10.0) < 0.5
    with pytest.raises(ValueError):
        waveform_match(impulse([(0.0, 1.0)]), FS, (200.0, 200.1))


def test_match_is_the_correlation_of_real_signals():
    """The figure from the impulse response is what comparing the two waveforms themselves gives."""
    h = speaker(ROOM)
    rng = np.random.default_rng(1)
    n = 40 * FS
    f = np.fft.rfftfreq(n, 1 / FS)
    pink = np.where((f >= BAND[0]) & (f <= BAND[1]), 1.0 / np.sqrt(np.maximum(f, 1.0)), 0.0)
    X = pink * np.exp(2j * np.pi * rng.random(len(f)))
    x = np.fft.irfft(X, n)
    y = np.fft.irfft(X * np.fft.rfft(h, n), n)
    m = waveform_match(h, FS, BAND)
    k = m.delay_s * FS
    shifted = np.fft.irfft(X * np.exp(-2j * np.pi * np.fft.rfftfreq(n) * k), n)
    assert abs(np.corrcoef(shifted, y)[0, 1] - m.correlation) < 0.01


@pytest.mark.parametrize("fs", [44100, 48000])
def test_timing_correction_brings_the_waveform_closer(fs):
    h = speaker(ROOM, fs)
    before = waveform_match(h, fs, BAND).correlation
    flat = design_correction(np.fft.rfftfreq(fs, 1 / fs), np.fft.rfft(h), BAND, max_boost_db=6.0)
    level_only = predict_match(flat, h, 0, fs, BAND).correlation
    got = {p: predict_match(design_timing_correction(h, 0, fs, p, BAND), h, 0, fs, BAND) for p in (4, 32, WHOLE_ROOM)}
    assert got[4].correlation > max(before, level_only) + 0.03
    assert got[4].correlation < got[32].correlation < got[WHOLE_ROOM].correlation
    assert got[WHOLE_ROOM].correlation > 0.99
    assert all(not m.inverted and abs(m.delay_s) < 0.0005 for m in got.values())  # the delay stated is the delay there is


@pytest.mark.parametrize("periods", [4, 16, WHOLE_ROOM])
def test_the_tone_is_as_even_as_with_the_level_only_design(periods):
    h = speaker(ROOM)
    level = design_correction(np.fft.rfftfreq(FS, 1 / FS), np.fft.rfft(h), BAND, max_boost_db=6.0)
    c = design_timing_correction(h, 0, FS, periods, BAND)
    assert flatness_db(c.f, c.predicted_db, BAND) < flatness_db(level.f, level.predicted_db, BAND) + 0.1
    assert flatness_db(c.f, c.predicted_db, BAND) < 0.5 * flatness_db(c.f, c.before_db, BAND)
    # The prediction, and the gain shown, are what the filter as built does.
    n = 4 * FS
    f, H = np.fft.rfftfreq(n, 1 / FS), np.fft.rfft(np.convolve(h, c.fir(FS)), n)
    inb = (c.f >= BAND[0]) & (c.f <= BAND[1])
    assert np.max(np.abs((smoothed_response_db(f, H)[1] - c.predicted_db)[inb])) < 0.3


def test_without_a_room_the_shortest_window_is_enough():
    c = design_timing_correction(speaker(), 0, FS, 4, BAND)
    assert predict_match(c, speaker(), 0, FS, BAND).correlation > 0.998
    assert np.isclose(c.delay_s, 0.02) and flatness_db(c.f, c.predicted_db, BAND) < 0.05


def test_an_inverted_speaker_is_turned_the_right_way_up():
    c = design_timing_correction(-speaker(), 0, FS, 4, BAND)
    m = predict_match(c, -speaker(), 0, FS, BAND)
    assert m.correlation > 0.99 and not m.inverted


@pytest.mark.parametrize("periods", [4, WHOLE_ROOM])
def test_the_filter_keeps_to_its_limits_and_leaves_the_rest_alone(periods):
    h = speaker(ROOM + ((0.0009, 0.95),))  # a strong early reflection: deep notches
    c = design_timing_correction(h, 0, FS, periods, BAND, max_boost_db=6.0)
    f = np.arange(20.0, 20000.0)
    g = 20 * np.log10(np.abs(c.timing.response_at(f)))
    assert np.max(g) < (7.0 if periods == 4 else 9.0)  # cutting the filter to length can overshoot between the notches
    assert abs(c.peak_gain_db - np.max(g)) < 0.05 and headroom_db(c, c) >= np.max(g) - 0.01
    outside = (f < 130.0) | (f > 12500.0)
    assert np.max(np.abs(g[outside])) < 0.6
    assert np.all(c.gain_db[(c.f < 130.0) | (c.f > 12500.0)] == 0.0)


def test_the_filter_is_the_same_at_every_sample_rate():
    c = design_timing_correction(speaker(ROOM), 0, FS, 8, BAND)
    f = np.arange(100.0, 16000.0, 7.3)
    ref = c.timing.response_at(f, 48000)
    for fs in (44100, 88200, 96000):
        assert np.max(np.abs(c.timing.response_at(f, fs) - ref)) < 0.02
        assert len(c.fir(fs)) == round(c.timing.length_s * fs)
        assert float(c.delay_s * fs).is_integer()


def test_saved_and_loaded_it_is_the_same_filter(tmp_path):
    c = design_timing_correction(speaker(ROOM), 0, FS, WHOLE_ROOM, BAND, label="Left", source="s.npz")
    back = Correction.load(c.save(tmp_path))
    assert np.array_equal(back.fir(44100), c.fir(44100)) and same_correction(back, c)
    assert back.timing.periods == WHOLE_ROOM and "whole room" in back.title and "250 ms" in back.describe()
    level = design_correction(*(lambda r: (r[0], r[1]))((np.fft.rfftfreq(FS, 1 / FS), np.fft.rfft(speaker(ROOM)))), BAND)
    assert level.timing is None and level.delay_s == 0.0 and "timing" not in level.title
    twin = Correction(**{**c.__dict__, "timing": None})
    assert not same_correction(twin, c)  # the same gain curve, but not the same filter


def test_applied_to_a_signal_it_adds_no_delay(tmp_path):
    """A corrected copy of a song lines up with the original, whatever the filter's own delay."""
    c = design_timing_correction(speaker(), 0, FS, 16, BAND)
    x = np.zeros(FS)
    x[FS // 2] = 0.5
    y = c.apply(x, FS)
    assert len(y) == len(x)
    heard = np.convolve(y, speaker())[: len(x)]
    assert abs(int(np.argmax(np.abs(heard))) - FS // 2) <= 30  # at the original moment, give or take this speaker's own 0.5 ms
    # and a pair with different delays stays together in a song
    level = design_correction(np.fft.rfftfreq(FS, 1 / FS), np.ones(FS // 2 + 1), BAND)
    rng = np.random.default_rng(0)
    song = tmp_path / "s.wav"
    wavfile.write(song, FS, (rng.normal(0, 3000, (FS, 2))).astype(np.int16))
    assert run_job(level, c, Job(song, tmp_path / "o.wav"))["ok"]
    assert export_corrected_wav(c, song, tmp_path / "p.wav")["seconds"] == 1.0


def test_a_pair_in_equalizer_apo_is_lined_up_and_states_its_delay(tmp_path):
    timed = design_timing_correction(impulse([(0.0, 1.0)]), 0, FS, 8, BAND, label="Right")
    level = design_correction(np.fft.rfftfreq(FS, 1 / FS), np.ones(FS // 2 + 1), BAND, label="Left")
    for fs in (44100, 48000, 88200, 96000):
        h = impulse_pair(level, timed, fs)
        assert np.all(np.argmax(np.abs(h), axis=0) == round(0.04 * fs))  # both arrive together, 40 ms late
    text = config_text("x", level, timed, device="Some Speakers")
    assert "delays the sound by 40 ms" in text and "no timing" in text and text.isascii()
    assert "delays the sound" not in config_text("x", level, level)

    info = export_apo(level, timed, tmp_path, "x", "Some Speakers", rates=(48000,))
    assert info["delay_ms"] == 40.0 and "40 ms" in info["readme"].read_text()
    (tmp_path / "config.txt").write_text(info["include"] + "\n")
    st = read_state(tmp_path)
    assert st.state == ON and st.delay_ms == 40.0
    st = set_state(tmp_path, BYPASS)
    assert st.state == BYPASS and st.delay_ms == 40.0
    assert re.search(r"^Delay: 40 ms\r?$", st.bypass_file.read_text(), re.M)  # the music does not jump when switched


def test_the_songs_window_warns_of_a_pair_that_does_not_match(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    from speakercal.batch_ui import CorrectSongsDialog

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    h = speaker(ROOM)
    made = [design_timing_correction(h, 0, FS, p, BAND, label=s) for p, s in ((4, "Left"), (4, "Right"), (16, "Right"))]
    level = design_correction(np.fft.rfftfreq(FS, 1 / FS), np.fft.rfft(h * 0.9), BAND, label="Right")
    note = CorrectSongsDialog.pair_note

    class Window:  # what pair_note reads
        corrections = made

        def __init__(self, left, right):
            self.pair = {"Left": left, "Right": right}

        def chosen(self, side):
            return self.pair[side]

    other = design_timing_correction(speaker(ROOM[:2]), 0, FS, 4, BAND, label="Right")
    assert "20 ms late" in note(Window(made[0], other))[0]
    assert "different things" in note(Window(made[0], made[2]))[0]
    assert "level only" in note(Window(made[0], level))[0]
    assert app is not None


def test_from_a_sweep_through_two_clocks_to_a_corrected_sweep(tmp_path, capsys):
    """The whole path: sweep, design, play the next sweep through the filter, and find the match predicted."""
    spec = SweepSpec(dur=4.0)
    sched = build_sweep_schedule(FS, spec)

    def run(x, seed):
        rec, _ = simulate_chain(x, FS, FS, ppm=80.0, nonlinearity=0.0, noise_dbfs=-80.0, seed=seed)
        return rec

    first, second = run(sched.samples, 1), run(sched.samples, 2)
    a, b = (analyze_sweep(sched, spec, r, FS, {}, 5.0, BAND) for r in (first, second))
    assert abs(a.match.correlation - b.match.correlation) < 0.005
    c = design_timing_correction(a.ir_full, a.i0, a.fs, 8, BAND)
    expect = predict_match(c, b.ir_full, b.i0, b.fs, BAND)
    # Through the filter as Equalizer APO would apply it, markers and all.
    played = np.convolve(sched.samples, c.fir(FS))
    got = analyze_sweep(sched, spec, run(played, 3), FS, {}, 5.0, BAND)
    assert expect.correlation > b.match.correlation + 0.02
    assert abs(got.match.correlation - expect.correlation) < 0.01
    _, db = smoothed_response_db(got.f, got.h_room)
    assert flatness_db(c.f, db, BAND) < flatness_db(c.f, c.before_db, BAND)

    # The same from the command line, tested on the second sweep.
    p1 = save_sweep_capture(tmp_path / "1", spec, FS, first, FS, {}, {"channel": "Left"})
    p2 = save_sweep_capture(tmp_path / "2", spec, FS, second, FS, {}, {})
    old, cli.CAPTURE_DIR = cli.CAPTURE_DIR, tmp_path / "captures"
    try:
        assert cli.main(["correct", "--capture", str(p1), "--timing", "8", "--max-boost", "6", "--check", str(p2)]) == 0
        assert cli.main(["correct", "--capture", str(p1), "--timing", "none"]) == 2
    finally:
        cli.CAPTURE_DIR = old
    out = capsys.readouterr().out
    assert "window 8 periods; delays the sound by 40 ms" in out
    assert f"{b.match.correlation:.3f} measured, {expect.correlation:.3f} predicted" in out
    saved = Correction.load(next((tmp_path / "corrections").glob("*.npz")))
    assert saved.timing.periods == 8 and saved.label == "Left"
    assert np.isclose(load_sweep_capture(p1).match.correlation, a.match.correlation, atol=1e-6)
    assert window_name(WHOLE_ROOM) == "whole room"
