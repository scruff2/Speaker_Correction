"""The song match: the comparison itself, and whole runs on a simulated speaker in a simulated room."""
import os

import numpy as np
import pytest
from scipy.io import wavfile
from scipy.signal import fftconvolve

from speakercal import cli
from speakercal.match import (
    CORRECTED, PLAIN, MatchSpec, build_match_schedule, clear_of_pilot, compare, lay_out, load_match_capture, run_hold, run_match,
)
from speakercal.sim import simulate_chain
from speakercal.sweep import SweepSpec
from speakercal.waveform import WHOLE_ROOM

FS = 48000
BAND = (50.0, 8000.0)


def song(seconds=5.0, seed=5, peak=0.5):
    """Something with a song's spectrum and unevenness: pink noise that swells and fades."""
    n = int(seconds * FS)
    f = np.fft.rfftfreq(n, 1 / FS)
    X = np.fft.rfft(np.random.default_rng(seed).normal(size=n)) / np.sqrt(np.maximum(f, 40.0))
    x = np.fft.irfft(X, n) * (0.6 + 0.4 * np.sin(2 * np.pi * 1.3 * np.arange(n) / FS))
    x[:480] *= np.linspace(0, 1, 480)
    x[-480:] *= np.linspace(1, 0, 480)
    return peak * x / np.max(np.abs(x))


def room(seed=1, level=0.012):
    t = np.arange(int(0.3 * FS)) / FS
    h = np.random.default_rng(seed).normal(size=len(t)) * np.exp(-t / 0.05) * level
    h[:200] = 0.0
    h[0] = 1.0
    return h


def player(rooms, lose=True, **chain):
    """Plays through a room, a different one for each stream if several are given, and loses a sample now and then."""
    calls = []

    def play(samples):
        h = rooms[min(len(calls), len(rooms) - 1)]
        calls.append(len(samples))
        rec, _ = simulate_chain(fftconvolve(samples, h)[: len(samples) + FS // 2], FS, FS,
                                **{"ppm": 80.0 + 40 * len(calls), "nonlinearity": 0.0, "noise_dbfs": -75.0, "wander_us": 20.0,
                                   "seed": len(calls), "channel": False, **chain})
        if lose:
            rec = np.delete(rec, np.arange(3 * FS, len(rec) - FS, 4 * FS + 777))
        return rec, FS, {"source": "simulation"}

    play.calls = calls
    return play


# ------------------------------------------------------------------ comparing
def test_compare_known_waveforms():
    x = song()
    p = compare(x, np.concatenate([np.zeros(500), -0.03 * x]), FS, BAND, 480)
    assert p.match.correlation > 0.9999 and p.match.inverted
    assert p.match.delay_s == pytest.approx(20 / FS, abs=1e-7)
    assert np.allclose(p.x, p.y, atol=1e-3)  # laid on one another: right way up, and equally loud
    assert np.max(np.abs(p.difference)) < 1e-3

    # Noise of its own: the match is what the share of the power says it is.
    y = x + song(seed=9) * 0.5 * np.std(x) / np.std(song(seed=9))
    p = compare(x, y, FS, BAND, 0)
    assert p.match.correlation == pytest.approx(1 / np.sqrt(1.25), abs=0.02)
    left = np.sqrt(np.mean(p.difference**2) / np.mean(p.x**2))
    assert 100 * left == pytest.approx(p.match.residual_pct, abs=0.2)  # the number and the trace say the same

    assert compare(x, song(seed=10), FS, BAND, 0).match.correlation < 0.1  # another song is no match


def test_compare_ignores_what_is_outside_the_band():
    x = song()
    t = np.arange(len(x)) / FS
    fade = np.clip(np.minimum(t, t[-1] - t) / 0.5, 0, 1) ** 2  # a tone that starts at once has a click inside the band
    hum = x + fade * (0.5 * np.sin(2 * np.pi * 30 * t) + 0.2 * np.sin(2 * np.pi * 11000 * t))
    assert compare(x, hum, FS, BAND, 0).match.correlation > 0.999
    octaves = compare(x, hum, FS, BAND, 0).octaves
    assert octaves[0][0] == 50 and octaves[-1][1] == 8000
    assert sum(o[3] for o in octaves) == pytest.approx(1.0)


def test_a_part_that_does_not_match_shows_where_it_is():
    x = song(6.0)
    y = x.copy()
    y[2 * FS : 3 * FS] = song(1.0, seed=20)
    p = compare(x, y, FS, BAND, 0)
    bad = (p.t > 2) & (p.t < 3)
    assert np.all(np.abs(p.r[bad]) < 0.4) and np.all(p.r[~bad] > 0.99)


# ------------------------------------------------------------------ playing
def test_levels_and_pilot_are_kept_in_check():
    x = song(peak=0.9)
    spec = MatchSpec()
    played, laid = lay_out(x, FS, spec)
    s = build_match_schedule(played, FS, laid).samples
    assert np.max(np.abs(played)) <= 0.9 + 1e-9 and np.max(np.abs(s)) < 0.95
    f = np.fft.rfftfreq(len(x), 1 / FS)
    near = np.abs(f - spec.pilot_hz) < 600
    before, after = np.fft.rfft(x)[near], np.fft.rfft(clear_of_pilot(x, FS, spec.pilot_hz))[near]
    assert np.sum(np.abs(after) ** 2) < 1e-4 * np.sum(np.abs(before) ** 2)


@pytest.mark.parametrize("bad", [
    {"band": (8000.0, 50.0)}, {"band": (50.0, 11500.0)}, {"pilot_dbfs": -10.0}, {"lead_in_s": 60.0}, {"pass_mark": 1.5}])
def test_settings_that_cannot_work_are_refused(bad):
    with pytest.raises(ValueError):
        MatchSpec(**bad)


# ------------------------------------------------------------------ runs
def test_calibrated_run_passes_where_the_plain_one_fails(tmp_path):
    x = song()
    play = player([room()])
    rep = run_match(play, x, FS, MatchSpec(periods=WHOLE_ROOM), folder=tmp_path)
    fixed, plain = rep.passage(CORRECTED), rep.passage(PLAIN)
    assert len(play.calls) == 2  # the sweep, then both passages in one stream
    assert rep.main is fixed and rep.passed and fixed.match.correlation > 0.98
    assert plain.match.correlation < rep.spec.pass_mark
    for p in (fixed, plain):
        assert p.match.correlation == pytest.approx(p.predicted, abs=0.01)
    assert rep.pilot.steady and len(rep.pilot.steps) >= 2  # the lost samples were put back

    again = load_match_capture(next(tmp_path.glob("match_*.npz")))
    assert again.spec == rep.spec
    for a, b in zip(again.passages, rep.passages):
        assert a.name == b.name
        assert a.match.correlation == pytest.approx(b.match.correlation, abs=1e-4)
        assert a.predicted == pytest.approx(b.predicted, abs=1e-4)
    assert len(list(tmp_path.glob("sweep_*.npz"))) == 1


def test_room_that_changed_after_the_sweep_fails_and_shows():
    rep = run_match(player([room(1, 0.02), room(2, 0.02)]), song(), FS, MatchSpec(periods=WHOLE_ROOM), plain=False)
    assert [p.name for p in rep.passages] == [CORRECTED]
    assert not rep.passed
    assert rep.main.predicted > 0.95 and rep.main.match.correlation < rep.main.predicted - 0.1


def test_speaker_that_turns_itself_down_does_not_cost_the_pilot():
    """Its level moves with the music. That is not a microphone being moved: the lost samples are still put back."""
    plain = player([np.array([1.0])])

    def play(samples):
        rec, fs, info = plain(samples)
        t = np.arange(len(rec)) / fs
        return rec * 10 ** (-4.0 * (1 - np.cos(2 * np.pi * t / 4.0)) / 20), fs, info  # by 8 dB, over 2 s

    rep = run_match(play, song(), FS, MatchSpec())
    assert 6.0 < rep.pilot.level_span_db < 9.0
    assert rep.pilot.steady and len(rep.pilot.steps) >= 1 and rep.pilot.unresolved == 0


def test_microphone_that_moves_during_the_song_is_still_refused():
    plain = player([np.array([1.0])], lose=False)

    def play(samples):
        rec, fs, info = plain(samples)
        n = np.arange(len(rec))
        # Moved 30 cm in half a second, with a reflection whose path changes the other way.
        way = np.clip((n / fs - 4.0) / 0.5, 0, 1) * 0.3 / 343 * fs
        moved = np.interp(n - way, n, rec) + 0.7 * np.interp(n - 100 + way, n, rec)
        return moved, fs, info

    rep = run_match(play, song(), FS, MatchSpec())
    assert not rep.pilot.steady and rep.timing_text()[1] == "bad"


def test_hold_sees_the_match_go_and_the_room_as_the_cause(tmp_path):
    before, after = room(1, 0.02), room(2, 0.02)
    streams, waits = player([before, before, before, after]), []  # sweep, 0 min, 1 min, then the room changes

    def play(samples):
        if len(streams.calls) == 3 and not lost:
            lost.append(True)
            raise OSError("the link dropped")
        return streams(samples)

    seen, lost = [], []
    out = run_hold(play, song(), FS, MatchSpec(periods=WHOLE_ROOM), [5, 1, 9], folder=tmp_path, wait=waits.append,
                   on_point=lambda age, rep: seen.append(rep))
    values = [r if isinstance(r, str) else r.main.match.correlation for _, r in out.points]
    assert values[0] > 0.95 and values[1] > 0.95
    assert "the link dropped" in values[2]  # noted, and the run went on
    assert values[3] < 0.9
    assert out.old_after == pytest.approx(values[3], abs=0.02) and out.new_after > 0.95
    assert len(waits) == 3 and waits == sorted(waits) and len(seen) == 4
    assert len(list(tmp_path.glob("sweep_*.npz"))) >= 1
    with pytest.raises(ValueError):
        run_hold(play, song(), FS, MatchSpec(), [1])


def test_uncalibrated_run():
    play = player([np.array([1.0])], lose=False)
    rep = run_match(play, song(), FS, MatchSpec())
    assert len(play.calls) == 1 and rep.main.name == PLAIN
    assert rep.passed and not np.isfinite(rep.main.predicted)
    assert rep.summary()["timing_window"] is None


def test_sweep_that_cannot_be_used_is_repeated_once():
    good, tries = player([room()]), []

    def play(samples):
        tries.append(len(samples))
        rec, fs, info = good(samples)
        return (np.random.default_rng(0).normal(size=len(rec)) * 0.01 if len(tries) == 1 else rec), fs, info

    rep = run_match(play, song(), FS, MatchSpec(periods=16), SweepSpec(dur=5, pilot_hz=12000.0))
    assert len(tries) == 3 and rep.main.match.correlation > 0.9

    def deaf(samples):
        return np.random.default_rng(0).normal(size=len(samples)) * 0.01, FS, {}

    with pytest.raises(ValueError, match="the sweep before the song could not be used"):
        run_match(deaf, song(), FS, MatchSpec(periods=16), SweepSpec(dur=5, pilot_hz=12000.0))


# --------------------------------------------------------------- the program
def test_command_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "CAPTURE_DIR", tmp_path)
    path = tmp_path / "song.wav"
    wavfile.write(path, FS, (song(7.0) * 32767).astype(np.int16))
    assert cli.main(["match", str(path), "--start", "1", "--dur", "5", "--calibrate", "room", "--sim"]) == 0
    out = capsys.readouterr().out
    assert "PASS" in out and "whole room" in out and "Match, uncorrected" in out
    assert cli.main(["match", str(path), "--start", "1", "--dur", "5", "--calibrate", "4", "--shared", "--sim"]) == 2
    assert "Equalizer APO" in capsys.readouterr().out
    assert cli.main(["match", str(path), "--calibrate", "soon", "--sim"]) == 2


def test_front_panel(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    from speakercal.scope_ui import ScopeWindow

    run_match(player([room(1, 0.02), room(2, 0.02)]), song(), FS, MatchSpec(periods=WHOLE_ROOM), folder=tmp_path)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    win = ScopeWindow()
    win.load_path(next(tmp_path.glob("match_*.npz")), blocking=True)
    app.processEvents()
    assert win.cb_mode.currentText() == "Song match"
    panel = win.match
    assert panel.lbl_verdict.text().startswith("FAIL")
    panel.sp_pass.setValue(0.1)  # the mark can be moved afterwards, and the verdict follows
    assert panel.lbl_verdict.text().startswith("PASS")
    panel.cb_show.setCurrentText(PLAIN)
    assert np.array_equal(panel.curves["all"][1].getOriginalDataset()[1], panel.report.passage(PLAIN).y)
    panel.chk_diff.setChecked(True)
    assert len(panel.curves["zoom"][2].getOriginalDataset()[1]) == len(panel.report.main.x)
    # Calibrating through the Windows mixer would correct the sound twice: refused before anything plays.
    panel.report = None
    win.chk_excl.setChecked(False)
    if win.cb_out.count() and win.cb_in.count():
        panel.run_capture()
        assert "exclusive" in win.lbl_status.text() and win.worker is None
    win.close()
