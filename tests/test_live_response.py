"""The live response: right against a known room whatever the clocks do, and its window worked as a user would. No sound."""
import os

import numpy as np
import pytest
from scipy.signal import fftconvolve

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6 import QtCore  # noqa: E402

from speakercal import live_response as live  # noqa: E402
from speakercal import scope_ui  # noqa: E402
from speakercal.guided import simulated_room  # noqa: E402
from speakercal.mic_cal import MicCalibration  # noqa: E402
from speakercal.sim import simulate_chain  # noqa: E402

FS = 48000
X = live.noise_period(FS)


def heard(place=(0, 0, 0), ppm=0.0, fs=FS, noise_dbfs=-80.0, room_dbfs=-80.0, periods=8, mic=None):
    h = simulated_room("Left", place)
    y = 0.3 * fftconvolve(np.tile(X, periods), h)[: periods * len(X)]
    rec, _ = simulate_chain(y, FS, fs, ppm=ppm, channel=False, nonlinearity=0.0, noise_dbfs=noise_dbfs)
    m = live.LiveResponse(fs, X, FS, mic)
    m.feed(np.random.default_rng(1).normal(0.0, 10 ** (room_dbfs / 20), 2 * m.n))
    m.mark_room()
    true = live.Response(m.f, np.abs(np.fft.rfft(h, len(X))[m._bins]) ** 2, np.full(len(m.f), 1e-30))
    return m, rec, true


def rms(a, b):
    return live.changed_db(a.curve()[1], b.curve()[1])


@pytest.mark.parametrize("ppm, fs, lost", [(0.0, FS, 0), (-340.0, FS, 1), (100.0, 44100, 0)])
def test_response_is_right_with_clocks_that_differ_and_a_lost_sample(ppm, fs, lost):
    m, rec, true = heard(ppm=ppm, fs=fs)
    if lost:
        rec = np.delete(rec, int(6.2 * fs))
    for k in range(3 * fs, 3 * fs + 3 * m.n, 4800):  # from an arbitrary point, in blocks
        m.feed(rec[k : k + 4800])
    assert rms(m.now(), true) < 0.2 and rms(m.steady(), true) < 0.2 and not m.moving()
    a, b = m.now().score(), true.score()
    assert abs(a.uneven_db - b.uneven_db) < 0.1 and abs(a.dip_hz - b.dip_hz) < 5 and abs(a.level_db - b.level_db) < 0.1


def test_noise_level_and_limit():
    assert len(X) == 67200 and abs(np.max(np.abs(X)) - 0.1) < 1e-9
    with pytest.raises(ValueError, match="above the limit"):
        live.noise_period(FS, -19.0)


def test_the_microphones_own_response_is_taken_out():
    f = np.geomspace(10, 24000, 200)
    mic = MicCalibration(path="", f=f, db=6.0 * np.log10(f / 1000.0))
    m, rec, _ = heard(mic=mic)
    plain, _, _ = heard()
    for q in (m, plain):
        q.feed(rec[3 * FS : 3 * FS + q.n])
    g, a, _ = m.now().curve()
    b = plain.now().curve()[1]
    slope = np.polyfit(np.log10(g), a - b, 1)[0]
    assert abs(slope + 6.0) < 0.1


def test_what_the_rooms_noise_hides_is_not_shown():
    m, rec, _ = heard(noise_dbfs=-38.0, room_dbfs=-38.0)
    m.feed(rec[3 * FS : 3 * FS + m.n])
    g, db, noise = m.now().curve()
    assert np.any(np.isnan(db)) or m.now().score() is None
    silent, rec, _ = heard()
    silent.feed(np.random.default_rng(2).normal(0.0, 1e-4, silent.n))  # the speaker is off
    assert np.all(np.isnan(silent.now().curve()[1])) and silent.now().score() is None


def test_movement_is_noticed_and_not_kept():
    m, rec, _ = heard()
    other = heard(place=(0, -40, 0))[1]
    m.feed(rec[3 * FS : 3 * FS + 2 * m.n])
    m.feed(other[3 * FS : 3 * FS + m.n])
    assert m.moving()
    with pytest.raises(ValueError, match="something moved"):
        m.steady()


def test_the_best_is_chosen_for_each_speaker_apart():
    _, _, true = heard()
    worse = heard(place=(0, -40, 0))[2]
    kept = [live.Position("a", "Left", worse), live.Position("b", "Left", true), live.Position("c", "Right", worse)]
    assert live.best_of(kept) == {1} and live.best_of(kept[:1]) == set()
    assert live.best_of([*kept, live.Position("d", "Left", true)]) == {1, 3}  # equals are all shown as best


# ------------------------------------------------------------------ the window
@pytest.fixture
def pair():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    win = scope_ui.ScopeWindow()
    win.show()
    w = win.open_study("response")
    yield win, w
    win.close()
    win.deleteLater()
    app.processEvents()


def run(w, seconds):
    w.timer.stop()  # driven by hand, faster than it would go
    for _ in range(int(round(10 * seconds))):
        w._tick()


def test_positions_are_kept_compared_and_removed(pair):
    win, w = pair
    assert not w.btn_keep.isEnabled()
    w.start(simulated=True)
    assert not win.study_running()  # a simulation does not hold the devices
    run(w, 2.5)
    assert w.now is None
    run(w, 4.0)
    assert w.now is not None and "Steady" in w.lbl_status.text() and w.c_now.getOriginalDataset()[0] is not None
    w.keep()
    run(w, 2.0)
    assert "keep still" in w.lbl_status.text() and not w.positions
    run(w, 2.5)
    assert len(w.positions) == 1 and "Kept as Position 1" in w.lbl_status.text()
    w.keep()
    run(w, 2.0)
    w.sl_back.setValue(40)
    run(w, 2.5)
    assert len(w.positions) == 1 and "Not kept" in w.lbl_status.text()  # it was moved during the measurement
    w.keep()
    run(w, 4.5)
    assert [p.name for p in w.positions] == ["Position 1, 0 cm back", "Position 2, 40 cm back"]
    first, second = (p.response.score() for p in w.positions)
    assert ("best" in w.table.item(0, 2).text()) == (first.uneven_db <= second.uneven_db + live.SAME_DB)
    assert f"{first.uneven_db:.1f} dB" in w.table.item(0, 2).text() and [n for n, *_ in w.graph.readings()][0] == "now"
    # The other speaker is another matter: its own score, and nothing kept for it yet.
    w.cb_speaker.setCurrentIndex(1)
    assert w.now is None and "none kept" in w.lbl_score.text() and not w.btn_keep.isEnabled()
    assert "now" not in [n for n, *_ in w.graph.readings()]
    run(w, 2.5)
    assert w.now is not None
    w.stop()
    w.table.item(0, 0).setText("Against the wall")
    w.table.item(0, 0).setCheckState(QtCore.Qt.Unchecked)
    assert w.positions[0].name == "Against the wall" and len(w.kept_curves) == 1
    w.table.selectRow(1)
    w.remove()
    assert len(w.positions) == 1 and not w._ticked(0) and not w.kept_curves


def test_devices_are_shared_and_the_sound_stops_with_the_window(pair, monkeypatch):
    from speakercal import audio_io

    win, w = pair
    made = []

    class Loop(live.SimulatedRoom):
        def __init__(self, out, inp, noise, fs, fs_rec, out_channel, **_):
            super().__init__(noise, out_channel)
            self.stopped = False
            made.append(self)

        def stop(self):
            self.stopped = True

    class Device:
        default_fs = FS

    monkeypatch.setattr(audio_io, "LiveLoop", Loop)
    for cb in (win.cb_out, win.cb_in):
        cb.addItem("a device", Device())
        cb.setCurrentIndex(cb.count() - 1)
    w.start()
    assert w.loop is made[0] and win.study_running() and w.btn_run.text() == "STOP"
    win.run_sim()
    assert win.worker is None  # the front panel waits
    win.open_level()
    assert win.level_window is None
    w.close()
    assert made[0].stopped and w.loop is None and not win.study_running()
    w.show()
    w.start()
    win.close()  # the front panel goes, and this window with it
    assert made[1].stopped


def test_the_noise_goes_to_the_speakers_chosen_and_never_above_its_level():
    """The output side of the live loop, driven by hand: no sound card is opened."""
    from speakercal.audio_io import LiveLoop

    def play(n_ch, channels):
        loop._n_ch = n_ch
        loop.play_on(channels)
        out = np.zeros((len(X), n_ch), dtype=np.float32)
        loop._on_output(out, len(X), None, None)
        return np.max(np.abs(out), axis=0)

    loop = LiveLoop.__new__(LiveLoop)
    loop._mono, loop._pos, loop._gain, loop._target, loop._step, loop._step_down = X.astype(np.float32), 0, 1.0, 1.0, 1e-4, 1e-4
    assert np.allclose(play(2, (0,)), [0.1, 0.0]) and np.allclose(play(2, (1,)), [0.0, 0.1])
    assert np.allclose(play(2, (0, 1)), [0.1, 0.1])
    assert np.allclose(play(1, (0, 1)), [0.1])  # both on a device with one channel: not twice as loud
