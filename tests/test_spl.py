"""Loudness in dB SPL: the scale, the A curve, the check in the Level check window, and what runs keep of it."""
import json
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from speakercal import mic_volume, spl
from speakercal.level import LevelMeter, band_noise, crest_db
from speakercal.mic_volume import MicVolume
from speakercal.sweep import SweepSpec, analyze_sweep, build_sweep_schedule

FS = 48000
SENS = 0.871
AT = MicVolume(0.0, -96.0, 24.0, 80.0, True)


def test_scale_from_the_setting_and_from_the_check():
    s = spl.from_setting(SENS, AT, exclusive=True)
    assert abs(s.offset_db - (94.0 + 24.0 - SENS)) < 1e-9 and not s.measured
    assert s.text(-47.1) == "about 70 dB SPL" and s.text(float("nan")) == "--"
    # At maximum the sensitivity holds as it is.
    assert abs(spl.from_setting(SENS, MicVolume(24.0, -96.0, 24.0, 100.0, True), False).offset_db - (94.0 - SENS)) < 1e-9
    # Where Windows does the arithmetic itself, exclusive mode does not get it.
    soft = MicVolume(-10.0, -96.0, 0.0, 70.0, False)
    assert abs(spl.from_setting(SENS, soft, False).offset_db - (104.0 - SENS)) < 1e-9
    assert abs(spl.from_setting(SENS, soft, True).offset_db - (118.0 - SENS)) < 1e-9
    assert spl.from_setting(None, AT, True) is None and spl.from_setting(SENS, None, True) is None

    m = spl.from_check(SENS, -60.0, -41.0, AT, True, "2026-12-26 12:00")
    assert m.measured and abs(m.offset_db - (94.0 - SENS + 19.0)) < 1e-9 and m.text(-43.1) == "69 dB SPL"
    with pytest.raises(ValueError, match="changed nothing"):
        spl.from_check(SENS, -60.0, -60.1, AT, True)
    with pytest.raises(ValueError, match="quieter"):
        spl.from_check(SENS, -60.0, -64.0, MicVolume(24.0, -96.0, 24.0, 100.0, True), True)
    assert spl.SplScale.from_info(json.loads(json.dumps({"spl": m.to_info()}))) == m
    assert spl.SplScale.from_info({}) is None and spl.SplScale.from_info(None) is None


def test_a_check_is_used_only_at_its_own_setting_and_mode():
    kept = spl.from_check(SENS, -60.0, -41.0, AT, True).to_info()
    assert spl.choose(SENS, AT, True, kept).measured
    assert not spl.choose(SENS, AT, False, kept).measured
    assert not spl.choose(SENS, MicVolume(3.0, -96.0, 24.0, 85.0, True), True, kept).measured
    assert spl.choose(SENS, None, True, kept) is None  # the setting now is not known
    # A room quieter than the microphone's own noise gives a wrong scale away.
    assert not spl.plausible(spl.SplScale(93.1, False), -86.0) and spl.plausible(spl.SplScale(117.1, False), -86.0)


def test_only_a_umik_gets_a_scale(monkeypatch):
    monkeypatch.setattr(spl, "read_or_none", lambda name: AT)
    assert spl.for_device("Microphone (UMIK-1)", SENS, True, {}) is not None
    assert spl.for_device("Microphone (fifine)", SENS, True, {}) is None
    assert spl.for_device("Microphone (UMIK-1)", None, True, {}) is None


def test_a_weighting_is_the_standard_curve():
    from scipy.signal import sosfreqz

    for fs in (44100, 48000):
        f = np.array([31.5, 63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0])
        want = np.array([-39.4, -26.2, -16.1, -8.6, -3.2, 0.0, 1.2, 1.0, -1.1])
        got = 20 * np.log10(np.abs(sosfreqz(spl.a_weighting(fs), f, fs=fs)[1]))
        assert np.max(np.abs(got[:-1] - want[:-1])) < 0.25 and abs(got[-1] - want[-1]) < 1.2


def test_the_sweep_says_how_loud_it_was():
    spec = SweepSpec(level_dbfs=-20.0, dur=5.0)
    sched = build_sweep_schedule(FS, spec)
    rec = np.concatenate([np.zeros(6000), 0.1 * sched.samples, np.zeros(FS // 2)])
    rec += np.random.default_rng(0).normal(0.0, 1e-5, len(rec))
    rep = analyze_sweep(sched, spec, rec, FS)
    assert abs(rep.tone_dbfs() - (-20.0 - 20.0 - 3.01)) < 0.3


class FakeLoop:
    """The speaker's noise as the microphone hears it, its gain following the volume set in Windows."""

    gain_db = 0.0
    out_mode = in_mode = "exclusive"

    def __init__(self, *a, **k):
        self.noise = 0.05 * band_noise(FS, 4.0, -20.0)
        self.on, self.at, self.gain, self.rng = False, 0, 0.0, np.random.default_rng(0)

    def start(self):
        pass

    def stop(self):
        pass

    def sound_on(self):
        self.on, self.gain = True, 1.0

    def read(self):
        n = 4800
        x = self.noise[(self.at + np.arange(n)) % len(self.noise)] * self.on + self.rng.normal(0.0, 1e-4, n)
        self.at += n
        return x * 10 ** (FakeLoop.gain_db / 20.0)


@pytest.fixture
def level(monkeypatch, tmp_path):
    from PySide6 import QtWidgets

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from speakercal import audio_io, level_ui
    from speakercal.mic_cal import MicCalibration
    from speakercal.scope_ui import ScopeWindow

    state = {"level": 0.0, "set": []}

    def set_level(name, db):
        state["level"] = db
        state["set"].append(db)
        FakeLoop.gain_db = state.get("rise", 19.0) * db / 24.0

    FakeLoop.gain_db = 0.0
    monkeypatch.setattr(audio_io, "LiveLoop", FakeLoop)
    monkeypatch.setattr(mic_volume, "set_level", set_level)
    read = lambda name: MicVolume(state["level"], -96.0, 24.0, 80.0, True)
    monkeypatch.setattr(mic_volume, "read_or_none", read)
    monkeypatch.setattr(spl, "read_or_none", read)
    win = ScopeWindow()
    win.cal_settings = tmp_path / "settings.json"
    win.cal_settings.write_text('{"suffix": "kept"}')
    dev = audio_io.DeviceInfo(index=0, name="Microphone (UMIK-1)", hostapi="Windows WASAPI", max_in=1, max_out=2, default_fs=48000.0)
    for cb in (win.cb_in, win.cb_out):
        cb.clear()
        cb.addItem(dev.name, dev)
    mic = MicCalibration(np.array([20.0, 20000.0]), np.zeros(2), SENS, "0", "", "x.txt")
    monkeypatch.setattr(win, "mic_cal", lambda: mic)
    w = level_ui.LevelCheckWindow(win)
    w.start()
    w.timer.stop()  # driven by hand below
    yield w, win, state
    w.stop()
    win.close()


def test_the_loudness_check_measures_the_gain_and_puts_the_volume_back(level):
    w, win, state = level
    for _ in range(20):
        w._tick()
    assert w.val["loud"].text().startswith("about ") and w.val["scale"].text() == "from Windows' setting"
    w.measure_scale()
    for _ in range(100):
        w._tick()
    assert state["set"] == [24.0, 0.0] and state["level"] == 0.0 and w.check is None
    assert w.scale.measured and abs(w.scale.offset_db - (94.0 - SENS + 19.0)) < 0.3  # 19 dB, not the 24 that Windows says
    assert w.val["scale"].text().startswith("measured")
    kept = json.loads(win.cal_settings.read_text())
    assert kept["suffix"] == "kept" and win.spl_scale().measured
    assert win.mic_info()["spl"]["offset_db"] == w.scale.offset_db


def test_stopping_or_failing_halfway_puts_the_volume_back(level):
    w, win, state = level
    for _ in range(20):
        w._tick()
    w.measure_scale()
    while state["level"] != 24.0:
        w._tick()
    w.stop()
    assert state["level"] == 0.0 and not json.loads(win.cal_settings.read_text()).get("loudness")

    state["rise"], FakeLoop.gain_db = 0.0, 0.0  # a microphone on which the setting does nothing
    w.start()
    w.timer.stop()
    for _ in range(20):
        w._tick()
    w.measure_scale()
    for _ in range(100):
        w._tick()
    assert state["level"] == 0.0 and "changed nothing" in w.lbl_scale.text() and not w.scale.measured


def test_the_meters_average_since_a_mark():
    x = band_noise(FS, 4.0, -20.0)
    m = LevelMeter(FS, crest_db(x))
    m.feed(0.1 * x[:FS])
    m.mark()
    m.feed(x[FS:])
    assert abs(m.since_mark_dbfs() - 20 * np.log10(np.std(x[FS:]))) < 0.3


def test_a_sweep_goes_to_rew_in_db_spl(tmp_path):
    from speakercal.compare import export_for_rew, read_curve

    spec = SweepSpec(level_dbfs=-20.0, dur=5.0)
    sched = build_sweep_schedule(FS, spec)
    rec = np.concatenate([np.zeros(6000), 0.1 * sched.samples, np.zeros(FS // 2)])
    rec += np.random.default_rng(0).normal(0.0, 1e-5, len(rec))
    rep = analyze_sweep(sched, spec, rec, FS, {"spl": spl.SplScale(117.0, True).to_info()})
    f, db = read_curve(export_for_rew(rep, tmp_path, "x")["text"])
    assert abs(np.median(db[(f > 300) & (f < 1200)]) - (117.0 - 43.01)) < 0.3
