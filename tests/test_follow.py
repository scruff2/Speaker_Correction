"""Chirps inside the song, reading the air from what is played, and cancelling the error heard before."""
import numpy as np
import pytest
from scipy.io import wavfile
from scipy.signal import fftconvolve

from speakercal import cli
from speakercal.follow import (
    PAD_S, Heard, Reading, chirp_spec, degrees, expected_stretch, lay_out_pass, load_pass_capture, make_drive, read_air, run_follow,
    stretched, through,
)
from speakercal.match import MatchSpec, compare
from speakercal.sim import simulate_chain
from speakercal.signals import db_to_lin
from speakercal.waveform import PRE_S, WHOLE_ROOM

from test_match import BAND, FS, song

AT = int(PRE_S * FS)
SPEC = MatchSpec(periods=WHOLE_ROOM)


def room(seed=1, level=0.012):
    """An impulse response as waveform.cut_out gives it, with reflections of a room inside the band."""
    t = np.arange(int(0.3 * FS)) / FS
    h = np.random.default_rng(seed).normal(size=len(t)) * np.exp(-t / 0.05) * level
    h[:200] = 0.0
    h[0] = 1.0
    out = np.zeros(int(0.6 * FS))
    out[AT : AT + len(h)] = h
    f = np.fft.rfftfreq(len(out), 1 / FS)
    return np.fft.irfft(np.fft.rfft(out) / (1 + (f / 14000.0) ** 16), len(out))


def recorded(p, h):
    pad = np.zeros(int(PAD_S * FS))
    return np.concatenate([pad, through(p, h, FS), pad])


class Room:
    """A simulated speaker and room whose air changes with the time. Only playing and waiting take time."""

    def __init__(self, air, h=None, extra=None):
        self.h, self.air, self.extra, self.t, self.streams, self.waits = room() if h is None else h, air, extra, 0.0, 0, []

    def now(self):
        return self.t

    def wait(self, s):
        self.waits.append(s)
        self.t += s

    def play(self, x):
        b, y = FS // 2, np.zeros(len(x) + FS)
        w = np.sin(np.pi * (np.arange(2 * b) + 0.5) / (2 * b)) ** 2
        padded = np.concatenate([np.zeros(b), x, np.zeros(2 * b)])
        for a in range(0, len(padded) - 2 * b, b):
            v = fftconvolve(padded[a : a + 2 * b] * w, stretched(self.h, FS, self.air(self.t + a / FS)))[AT:]
            i, j = max(0, b - a), min(len(v), len(y) - (a - b))
            y[a - b + i : a - b + j] += v[i:j]
        self.streams += 1
        rec, _ = simulate_chain(y, FS, FS, ppm=60.0, nonlinearity=0.0, noise_dbfs=-75.0, wander_us=20.0, seed=self.streams, channel=False)
        self.t += len(x) / FS
        return rec, FS, {"source": "simulation"}


# ------------------------------------------------------------------ the air
def test_stretching_moves_the_reflections_and_not_the_direct_sound():
    h = np.zeros(int(0.6 * FS))
    h[AT], h[AT + 10000] = 1.0, 0.5
    g = stretched(h, FS, 2e-3)
    assert np.argmax(g) == AT and g[AT] == pytest.approx(1.0)
    assert np.argmax(np.abs(g[AT + 5000 :])) + 5000 == 10020
    assert np.allclose(stretched(room(), FS, 0.0), room())
    assert degrees(1.7e-3) == pytest.approx(-1.0)  # cooler air: later reflections


@pytest.mark.parametrize("e", [-2.3e-3, 0.0, 0.4e-3, 4.1e-3])
def test_the_air_is_read_from_the_song(e):
    x = song(6.0)
    y = 0.05 * recorded(x, stretched(room(level=0.03), FS, e))
    y = y + np.random.default_rng(0).normal(size=len(y)) * 0.03 * np.std(y)
    half = len(x) // 2
    got = read_air(x, y, room(level=0.03), FS, BAND, [(0, half), (half, half)])
    for r in got:
        assert r.stretch == pytest.approx(e, abs=3e-5)
        assert r.gain == pytest.approx(0.05, rel=0.02) and r.likeness > 0.99
    upside_down = read_air(x, -y, room(level=0.03), FS, BAND, [(0, len(x))], around=e)[0]
    assert upside_down.gain == pytest.approx(-0.05, rel=0.02)


def test_the_air_is_expected_to_go_on_as_it_was_going():
    line = [Reading(1e-5 * t, 1.0, 0.0, 1.0, t) for t in (0.0, 10.0, 20.0, 30.0)]
    assert expected_stretch(line, 50.0) == pytest.approx(5e-4)
    assert expected_stretch(line, 5000.0) == pytest.approx(3e-4 + 6e-4)  # but not without limit
    long_ago = [Reading(9e-3, 1.0, 0.0, 1.0, -500.0), *line]
    assert expected_stretch(long_ago, 50.0) == pytest.approx(5e-4)
    assert expected_stretch(line[-1:], 60.0) == pytest.approx(3e-4)  # one reading shows no direction


# ------------------------------------------------------------------ the calibration pass
def test_the_pass_holds_the_whole_song_and_keeps_to_the_limits():
    x, chirp = song(6.0, peak=0.4), chirp_spec(SPEC, -24.0)
    played, where = lay_out_pass(x, FS, SPEC, chirp, 4)
    assert len(where.chirps) == 4 and len(where.sections) == 3
    whole = np.zeros(len(x))
    for a, s, n in where.sections:
        whole[s : s + n] += played[a : a + n]
    f = np.fft.rfftfreq(len(x), 1 / FS)
    inside = f < 9000
    assert np.allclose(np.fft.rfft(whole)[inside], np.fft.rfft(x)[inside], atol=1e-6 * len(x))
    assert np.max(np.abs(played)) <= 0.4 + 1e-9
    for a in where.chirps:
        assert np.max(np.abs(played[a : a + int(2.0 * FS)])) <= db_to_lin(-24.0) + 1e-9
    assert chirp.f2 <= SPEC.pilot_hz - 1500  # clear of the timing pilot
    with pytest.raises(ValueError):
        chirp_spec(SPEC, -10.0)
    with pytest.raises(ValueError):
        lay_out_pass(x, FS, SPEC, chirp, 1)


# ------------------------------------------------------------------ the error
def test_an_error_heard_before_is_cancelled():
    """The speaker adds something of its own, the same at every playing: the impulse response does not know it."""
    x, h = song(6.0), room(level=0.02)
    first = make_drive(x, FS, SPEC, h, 0.0)
    extra = 0.15 * np.std(through(first.samples, h, FS)) / np.std(x) * song(6.0, seed=77)

    def play(d):
        y = recorded(d.samples, h)
        y[int(PAD_S * FS) + d.delay :][: len(extra)] += extra
        heard = Heard(d.samples, y, [(0, len(d.samples))], [-d.delay])
        heard.read(h, FS, BAND, around=0.0)
        return heard

    def match(d, heard):
        return compare(x, heard.rec[d.delay :], FS, BAND, int(PAD_S * FS)).match.correlation

    once = play(first)
    before = match(first, once)
    second = make_drive(x, FS, SPEC, h, 0.0, [once], rounds=3)
    after = match(second, play(second))
    assert before < 0.99 and after > before and 1 - after < 0.5 * (1 - before)
    assert after == pytest.approx(second.predicted, abs=0.005)
    assert np.max(np.abs(second.samples)) <= np.max(np.abs(x)) + 1e-9


# ------------------------------------------------------------------ whole runs
def test_run_follows_air_that_keeps_cooling(tmp_path):
    def air(t):
        return min(1.5e-5 * t, 3e-3)

    r = Room(air, room(level=0.03))
    seen = []
    out = run_follow(r.play, song(9.0), FS, SPEC, passes=1, later_min=3.0, folder=tmp_path, now=r.now, wait=r.wait, on_test=seen.append)
    cal, tests = out.passes[0], out.tests
    assert [t.label for t in seen] == [t.label for t in tests] and len(tests) == 3
    true = np.array([air(c.at_s) for c in cal.chirps])
    got = np.array([c.stretch for c in cal.chirps])
    assert np.allclose(got - got[0], true - true[0], atol=4e-5)  # the chirps saw the air move...
    between = 0.5 * (got[1:] + got[:-1])
    assert np.allclose([s.stretch for s in cal.song.readings], between, atol=6e-5)  # ...and the song agrees with them
    assert tests[0].match > 0.97
    assert tests[1].match < tests[0].match - 0.05  # minutes later the same correction no longer fits
    assert tests[2].match > 0.97  # and the song alone was enough to put it right
    assert r.streams == 4
    again = load_pass_capture(next(tmp_path.glob("chirps_*.npz")))
    assert np.allclose([c.stretch for c in again.chirps], got, atol=1e-6)
    assert len(list(tmp_path.glob("match_*.npz"))) >= 1


def test_a_playing_whose_timing_slipped_is_repeated():
    r = Room(lambda t: 0.0)
    plain, count = r.play, []

    def play(x):
        rec, fs, info = plain(x)
        count.append(1)
        if len(count) == 2:  # the first test: something swings in front of the microphone
            n = np.arange(len(rec))
            way = 60.0 * np.sin(2 * np.pi * n / fs / 1.5)
            rec = np.interp(n - way, n, rec) + 0.7 * np.interp(n + way - 100, n, rec)
        return rec, fs, info

    said = []
    out = run_follow(play, song(6.0), FS, SPEC, passes=1, later_min=0.0, cancel=True, now=r.now, wait=r.wait, say=said.append)
    assert len(count) == 3 and any("once more" in s for s in said)
    assert len(out.tests) == 1 and out.tests[0].match > 0.97
    with pytest.raises(ValueError):
        run_follow(play, song(6.0), FS, MatchSpec())


def test_a_playing_at_the_wrong_speed_is_repeated():
    """As a Bluetooth speaker does while it makes up for a break in the link."""
    r, count, said = Room(lambda t: 0.0), [], []

    def play(x):
        rec, fs, info = r.play(x)
        count.append(1)
        if len(count) == 2:
            n = np.arange(int(len(rec) / 1.003))
            rec = np.interp(n * 1.003, np.arange(len(rec)), rec)
        return rec, fs, info

    out = run_follow(play, song(6.0), FS, SPEC, passes=1, later_min=0.0, now=r.now, wait=r.wait, say=said.append)
    assert len(count) == 3 and any("once more" in s for s in said)
    assert len(out.tests) == 1 and out.tests[0].match > 0.97 and out.tests[0].report.timing_text()[1] != "bad"


def test_command_line_refuses_what_cannot_work(tmp_path, capsys):
    for wrong in (["--chirps", "4"], ["--calibrate", "room", "--chirps", "1"], ["--calibrate", "room", "--chirps", "4", "--hold", "1"]):
        assert cli.main(["match", str(tmp_path / "none.wav"), "--sim", *wrong]) == 2
        assert "Not played" in capsys.readouterr().out


def test_command_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "CAPTURE_DIR", tmp_path)
    path = tmp_path / "song.wav"
    wavfile.write(path, FS, (song(7.0) * 32767).astype(np.int16))
    assert cli.main(["match", str(path), "--start", "1", "--dur", "5", "--calibrate", "room", "--chirps", "2", "--passes", "1",
                     "--later", "0", "--sim"]) == 0
    out = capsys.readouterr().out
    assert "PASS" in out and "after calibration pass 1" in out and "the chirps agree" in out
