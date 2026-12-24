"""Microphone calibration: reading the file, and taking the microphone's response out of a run."""
import json

import numpy as np
import pytest
from scipy.signal import butter, fftconvolve, sosfilt

from speakercal.correct import Correction, design_correction, minimum_phase_fir
from speakercal.mic_cal import (INFO_KEY, MicCalibration, choose, default_for_device, find_calibrations, load_calibration,
                                mic_title)
from speakercal.music import analyze_passes, build_music_schedule
from speakercal.sim import simulate_chain
from speakercal.sweep import SweepSpec, analyze_sweep, build_sweep_schedule, load_sweep_capture, save_sweep_capture

FS = 48000
BAND = (200.0, 8000.0)


def curve(f, treble=2.0):
    """A microphone like the UMIK-1: rolling off below 20 Hz, a broad rise of `treble` dB around 9 kHz."""
    f = np.asarray(f, dtype=float)
    return -4.0 / (1.0 + (f / 12.0) ** 4) + treble * np.exp(-0.5 * (np.log2(f / 9000.0) / 0.9) ** 2)


def write_minidsp(path, treble=2.0, extra=()):
    f = np.geomspace(10.054, 20016.816, 615)
    lines = ['"Sens Factor =0.871dB, SERNO: 7226051"', *extra] + [f"{a:.3f}\t{b:.4f}" for a, b in zip(f, curve(f, treble))]
    path.write_text("\n".join(lines) + "\n")
    return path


def coloured_by(cal, rec):
    """The recording as this microphone would have made it: its response put in."""
    grid = np.geomspace(cal.f[0], cal.f[-1], 1200)
    return fftconvolve(rec, minimum_phase_fir(grid, cal.response_db(grid), FS, hold_ends=True))[: len(rec)]


def test_reads_the_files_a_umik_comes_with(tmp_path):
    cal = load_calibration(write_minidsp(tmp_path / "7226051.txt"))
    assert cal.serial == "7226051" and cal.sens_db == 0.871 and cal.angle == 0 and len(cal.f) == 615
    assert cal.title == "7226051.txt  (0 deg)" and cal.note == ""
    side = load_calibration(write_minidsp(tmp_path / "7226051_90deg.txt", -3.0,
                                          ['"Auto-generated 90-degree calibration file"']))
    assert side.angle == 90 and side.serial == "7226051" and "90-degree" in side.note
    # Between the points it interpolates on a logarithmic frequency scale; beyond the ends it holds the end values.
    assert abs(cal.response_db(9000.0) - curve(9000.0)) < 0.01
    assert cal.response_db(1.0) == cal.db[0] and cal.response_db(30000.0) == cal.db[-1]


def test_reads_other_layouts_and_refuses_what_is_not_a_calibration(tmp_path):
    f = np.geomspace(20.0, 20000.0, 60)
    rew = tmp_path / "mic.cal"
    rew.write_text("* REW style, with a phase column\n* Freq(Hz) SPL(dB) Phase(deg)\n"
                   + "\n".join(f"{a:.2f}, {b:.3f}, 0.0" for a, b in zip(f, curve(f))) + "\n")
    cal = load_calibration(rew)
    assert len(cal.f) == 60 and cal.sens_db is None and cal.serial == "" and "REW style" in cal.note
    assert np.allclose(cal.db, np.round(curve(f), 3), atol=1e-9)
    notes = tmp_path / "notes.txt"
    notes.write_text("Speaker correction for Equalizer APO\nPreamp: -6 dB\n")
    with pytest.raises(ValueError, match="not a calibration file"):
        load_calibration(notes)
    falling = tmp_path / "falling.txt"
    falling.write_text("\n".join(f"{a:.1f}\t0.0" for a in f[::-1]))
    with pytest.raises(ValueError, match="rising"):
        load_calibration(falling)
    with pytest.raises(ValueError, match="cannot be read"):
        load_calibration(tmp_path / "absent.txt")
    # A folder is searched through its sub-folders; what is not a calibration is passed over; 0 degrees comes first.
    sub = tmp_path / "UMIK-1 (SN 722-6051)"
    sub.mkdir()
    write_minidsp(sub / "7226051_90deg.txt", -3.0, ['"Auto-generated 90-degree calibration file"'])
    write_minidsp(sub / "7226051.txt")
    found = find_calibrations(sub)
    assert [c.name for c in found] == ["7226051.txt", "7226051_90deg.txt"]
    assert len(find_calibrations(tmp_path)) == 3 and find_calibrations(tmp_path / "nowhere") == []


def test_a_calibration_is_offered_only_to_the_microphone_it_belongs_to(tmp_path):
    write_minidsp(tmp_path / "7226051_90deg.txt", -3.0, ['"Auto-generated 90-degree calibration file"'])
    write_minidsp(tmp_path / "7226051.txt")
    cals = find_calibrations(tmp_path)
    assert default_for_device("Microphone (UMIK-1)", cals).name == "7226051.txt"
    assert default_for_device("Microphone (fifine Microphone)", cals) is None
    assert default_for_device("Microphone (UMIK-1)", []) is None
    # The command line's choices.
    assert choose("auto", "Microphone (UMIK-1)", tmp_path).angle == 0
    assert choose("auto", "Microphone (fifine Microphone)", tmp_path) is None
    assert choose("none", "Microphone (UMIK-1)", tmp_path) is None
    assert choose("90", "anything", tmp_path).name == "7226051_90deg.txt"
    assert choose(str(tmp_path / "7226051.txt"), "anything", tmp_path / "nowhere").serial == "7226051"
    with pytest.raises(ValueError, match="no 90-degree"):
        choose("90", "anything", tmp_path / "nowhere")


def test_inverse_filter_undoes_the_curve_and_adds_no_delay(tmp_path):
    cal = load_calibration(write_minidsp(tmp_path / "7226051.txt"))
    for fs in (44100, 48000, 96000):
        h = cal.inverse_fir(fs)
        f = np.fft.rfftfreq(1 << 17, 1.0 / fs)
        sel = (f >= 20.0) & (f <= 20000.0)
        left = 20 * np.log10(np.abs(np.fft.rfft(h, 1 << 17))[sel]) + cal.response_db(f[sel])
        assert np.max(np.abs(left)) < 0.1 and np.sqrt(np.mean(left**2)) < 0.01
        assert int(np.argmax(np.abs(h))) == 0  # minimum phase: the largest sample is the first
        assert np.sum(h[: int(0.001 * fs)] ** 2) / np.sum(h**2) > 0.99
    # Applied to a recording: same length, and a recording coloured by the microphone comes back as it was.
    rng = np.random.default_rng(0)
    x = sosfilt(butter(2, [30.0, 18000.0], btype="bandpass", fs=FS, output="sos"), rng.normal(size=FS))
    back = cal.remove_from(coloured_by(cal, x), FS)
    assert len(back) == len(x) and np.sqrt(np.mean((back - x) ** 2)) < 0.01 * np.sqrt(np.mean(x**2))


def test_sweep_measures_the_sound_and_not_the_microphone(tmp_path):
    cal = load_calibration(write_minidsp(tmp_path / "7226051.txt", treble=3.0))
    spec = SweepSpec()
    sched = build_sweep_schedule(FS, spec)
    rec, _ = simulate_chain(sched.samples, FS, FS, ppm=100.0, nonlinearity=0.3, noise_dbfs=-75.0)
    truth = analyze_sweep(sched, spec, rec, FS, {"in_device": "ideal microphone"})
    mic_rec = coloured_by(cal, rec)
    plain = analyze_sweep(sched, spec, mic_rec, FS, {"in_device": "Microphone (UMIK-1)"})
    fixed = analyze_sweep(sched, spec, mic_rec, FS, {"in_device": "Microphone (UMIK-1)", INFO_KEY: cal.to_info()})
    g = truth.grid
    sel = (g >= 100.0) & (g <= 16000.0)
    # Without the file the microphone's curve is in the response; with it the response is the true one.
    wrong = (plain.room_db - truth.room_db)[sel]
    assert abs(np.max(wrong) - 3.0) < 0.3 and np.max(np.abs(wrong - cal.response_db(g[sel]))) < 0.15
    assert np.max(np.abs((fixed.room_db - truth.room_db)[sel])) < 0.05
    assert np.nanmax(np.abs((fixed.gated_db - truth.gated_db)[sel])) < 0.05
    assert abs(fixed.flatness() - truth.flatness()) < 0.02 < abs(plain.flatness() - truth.flatness())
    # Distortion: a harmonic is at another frequency than its fundamental, so the curve shifts it too.
    k = int(np.argmin(np.abs(truth.hd_f - 4000.0)))  # 2nd harmonic at 8 kHz, where this microphone reads high
    assert plain.hd_db[2][k] - truth.hd_db[2][k] > 1.0
    assert abs(fixed.hd_db[2][k] - truth.hd_db[2][k]) < 0.2
    # Timing and quality are not disturbed.
    assert abs(fixed.summary()["drift_ppm"] - truth.summary()["drift_ppm"]) < 0.05
    assert abs(fixed.explained_pct - truth.explained_pct) < 0.5 and abs(fixed.rec_peak - plain.rec_peak) < 1e-12
    assert fixed.summary()["mic_calibration"] == "7226051.txt (0 deg)" and plain.summary()["mic_calibration"] == "none"
    assert mic_title(fixed.info) == "7226051.txt (0 deg)" and mic_title(plain.info) == "" and mic_title(None) == ""

    # The calibration is stored with the capture: loading it gives the same result with no file at hand.
    path = save_sweep_capture(tmp_path, spec, FS, mic_rec, FS, {}, fixed.info)
    (tmp_path / "7226051.txt").unlink()
    again = load_sweep_capture(path)
    assert again.summary()["mic_calibration"] == "7226051.txt (0 deg)"
    assert np.max(np.abs((again.room_db - fixed.room_db)[sel])) < 1e-6
    stored = MicCalibration.from_info(again.info)
    assert stored.serial == "7226051" and stored.sens_db == 0.871 and np.allclose(stored.db, cal.db, atol=1e-4)
    json.dumps(again.info[INFO_KEY])  # plain data, as a capture's info must be

    # A correction designed from the run says which calibration it rests on, and keeps saying so.
    c = design_correction(fixed.f, fixed.h_room, BAND, max_boost_db=6.0, label="Left", mic=mic_title(fixed.info))
    back = Correction.load(c.save(tmp_path))
    assert back.mic == "7226051.txt (0 deg)" and "microphone calibration: 7226051.txt (0 deg)" in back.describe()
    bare = design_correction(plain.f, plain.h_room, BAND, max_boost_db=6.0)
    assert bare.mic == "" and "microphone calibration: none" in bare.describe()
    # The two corrections differ by the microphone's curve: that error would otherwise go into the music.
    inb = (c.f >= 400.0) & (c.f <= 6000.0)
    diff = (bare.gain_db - c.gain_db)[inb]
    assert np.max(np.abs(diff - np.mean(diff) + cal.response_db(c.f[inb]) - np.mean(cal.response_db(c.f[inb])))) < 0.3


def test_music_run_measures_the_sound_and_not_the_microphone(tmp_path):
    cal = load_calibration(write_minidsp(tmp_path / "7226051.txt", treble=3.0))
    rng = np.random.default_rng(1)
    x = sosfilt(butter(2, [150.0, 9000.0], btype="bandpass", fs=FS, output="sos"), rng.normal(size=8 * FS))
    music = 0.4 * x / np.max(np.abs(x))
    sched = build_music_schedule(music, FS)
    recs = [simulate_chain(sched.samples, FS, FS, ppm=40.0, nonlinearity=0.0, noise_dbfs=-85.0, seed=k)[0] for k in (0, 1)]
    truth = analyze_passes(sched, recs, FS, {}, BAND)
    mic_recs = [coloured_by(cal, r) for r in recs]
    plain = analyze_passes(sched, mic_recs, FS, {}, BAND)
    fixed = analyze_passes(sched, mic_recs, FS, {INFO_KEY: cal.to_info()}, BAND)
    g, t_db = truth.response_db()
    inb = (g >= BAND[0]) & (g <= BAND[1])
    assert np.max(np.abs((fixed.response_db()[1] - t_db)[inb])) < 0.1
    off = (plain.response_db()[1] - t_db)[inb]
    assert np.max(np.abs(off - cal.response_db(g[inb]))) < 0.2 and np.max(off) > 2.0
    assert fixed.summary()["mic_calibration"] == "7226051.txt (0 deg)"
    # Every pass is calibrated, not only the first: the two still line up and the noise split is unchanged.
    assert fixed.split is not None and fixed.split.passes == 2
    assert abs(fixed.summary()["residual_db"] - truth.summary()["residual_db"]) < 1.0
    assert abs(fixed.split.summary()["not_repeatable_db"] - truth.split.summary()["not_repeatable_db"]) < 1.5
