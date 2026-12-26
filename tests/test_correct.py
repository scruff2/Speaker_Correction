"""Linear correction: design, limits, and a before/after run on the simulated chain."""
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, freqz, sosfilt

from speakercal.correct import Correction, design_correction, export_corrected_wav, flatness_db
from speakercal.music import (
    analyze_passes, apply_correction, build_music_schedule, load_music_capture, save_music_capture,
)
from speakercal.sim import simulate_chain

FS = 48000
BAND = (200.0, 8000.0)


def fake_music(seconds, seed=1):
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    x = sosfilt(butter(2, [150.0, 9000.0], btype="bandpass", fs=FS, output="sos"), rng.normal(size=n))
    x = x * (0.55 + 0.45 * np.sin(2 * np.pi * 0.7 * np.arange(n) / FS))
    return 0.4 * x / np.max(np.abs(x))


def coloured(rec):
    """A speaker with a 12 dB hump around 1 kHz and a falling treble."""
    hump = sosfilt(butter(2, [700.0, 1400.0], btype="bandpass", fs=FS, output="sos"), rec)
    return sosfilt(butter(1, 3000.0, btype="lowpass", fs=FS, output="sos"), rec + 3.0 * hump)


def measure(music, correction=None, trim_db=0.0, original=None):
    sched = build_music_schedule(music, FS)
    rec, _ = simulate_chain(sched.samples, FS, FS, ppm=40.0, nonlinearity=0.0, noise_dbfs=-85.0)
    rep = analyze_passes(sched, [coloured(rec)], FS, None, BAND, correction, trim_db, original)
    return rep, sched, coloured(rec)


def synthetic_response():
    f = np.linspace(0.0, FS / 2, 4097)
    mag_db = np.zeros_like(f)
    mag_db += 15.0 * np.exp(-0.5 * (np.log2(np.maximum(f, 1.0) / 1000.0) / 0.3) ** 2)  # a broad peak
    mag_db -= 40.0 * np.exp(-0.5 * (np.log2(np.maximum(f, 1.0) / 3000.0) / 0.25) ** 2)  # a deep hole
    return f, 10.0 ** (mag_db / 20.0)


def test_limits_and_band_are_respected():
    f, h = synthetic_response()
    c = design_correction(f, h, BAND, max_boost_db=9.0, max_cut_db=12.0)
    assert np.max(c.gain_db) <= 9.0 + 1e-9
    assert np.min(c.gain_db) >= -12.0 - 1e-9
    assert np.max(c.gain_db) > 8.9  # the hole is deeper than the boost limit allows
    # Untouched well outside the band, on both sides.
    outside = (c.f < BAND[0] / 2 ** 0.5) | (c.f > BAND[1] * 2 ** 0.5)
    assert np.all(c.gain_db[outside] == 0.0)
    assert np.all(c.gain_at(np.array([5.0, 23000.0])) == 0.0)


def test_filter_follows_the_design_and_is_minimum_phase():
    f, h = synthetic_response()
    c = design_correction(f, h, BAND)
    fir = c.fir(FS)
    probe = np.geomspace(250.0, 7000.0, 60)
    _, resp = freqz(fir, worN=probe, fs=FS)
    assert np.max(np.abs(20 * np.log10(np.abs(resp)) - c.gain_at(probe))) < 0.3
    # No pre-ringing: the energy is at the start of the impulse response.
    energy = np.cumsum(fir**2) / np.sum(fir**2)
    assert energy[int(0.005 * FS)] > 0.9
    # The same design at another sample rate has the same response.
    _, resp44 = freqz(c.fir(44100), worN=probe, fs=44100)
    assert np.max(np.abs(20 * np.log10(np.abs(resp44)) - c.gain_at(probe))) < 0.3


def test_corrected_run_is_flatter(tmp_path):
    music = fake_music(8.0)
    before, _, _ = measure(music)
    flat_before = before.flatness()
    assert flat_before > 3.0  # the simulated speaker is strongly coloured

    c = design_correction(before.f, before.h, BAND, source="test")
    corrected, trim_db = apply_correction(music, FS, c)
    assert trim_db <= 0.0
    assert np.max(np.abs(corrected)) <= np.max(np.abs(music)) * 1.0001

    after, sched, rec = measure(corrected, c, trim_db, original=music)
    s = after.summary()["correction"]
    # "After" is measured against the original music, not computed from the design.
    assert s["measured_from_original"]
    assert abs(s["flatness_before_db"] - flat_before) < 0.05
    assert s["flatness_after_db"] < 1.0
    assert s["flatness_after_db"] < 0.3 * flat_before
    # The prediction made at design time was right.
    grid, measured = after.response_db()
    inb = (grid >= BAND[0]) & (grid <= BAND[1])
    assert np.max(np.abs((measured - trim_db - c.predicted_db)[inb])) < 0.1
    # Adding the gain to the smoothed response, as the prediction once did, is off by close to 1 dB here.
    assert np.max(np.abs((measured - trim_db - c.before_db - c.gain_db)[inb])) > 0.5
    # Without the original excerpt the figure is computed from the chain's response and the design
    # gain, with the gain applied before the smoothing. It agrees with the direct measurement.
    composed, _, _ = measure(corrected, c, trim_db)
    assert not composed.measured_from_original
    diff = np.abs((composed.response_db()[1] - measured)[inb])
    assert np.max(diff) < 0.1
    assert abs(composed.flatness() - after.flatness()) < 0.02

    # The correction and the original excerpt travel with the capture.
    path = save_music_capture(tmp_path, corrected, FS, [rec], FS, {}, {"source": "test"}, c, trim_db, music)
    again = load_music_capture(path)
    assert again.correction is not None and again.measured_from_original
    assert abs(again.summary()["correction"]["flatness_after_db"] - s["flatness_after_db"]) < 0.05

    # And on its own, as a correction file.
    saved = c.save(tmp_path)
    loaded = Correction.load(saved)
    assert np.allclose(loaded.gain_db, c.gain_db)
    assert loaded.band == BAND and loaded.name == saved.stem


def reflective_response(n=1 << 17):
    """A speaker in a room: direct sound and three reflections, so the response has fine structure."""
    ir = np.zeros(n)
    for ms, a in ((0.0, 1.0), (1.9, 0.6), (4.1, -0.5), (9.0, 0.4)):
        ir[int(round(ms * 1e-3 * FS))] += a
    return np.fft.rfftfreq(n, 1.0 / FS), np.fft.rfft(ir)


def test_prediction_applies_the_gain_before_smoothing(tmp_path):
    from speakercal.correct import predict_response_db, smooth_fractional_octave

    f, h = reflective_response()
    c = design_correction(f, h, BAND, max_boost_db=6.0)
    inb = (c.f >= BAND[0]) & (c.f <= BAND[1])
    # What a measurement of the corrected chain gives: the real filter on the real response, then smoothing.
    g = np.fft.rfft(c.fir(FS), 2 * (len(f) - 1))
    truth = 10.0 * np.log10(smooth_fractional_octave(f, np.abs(h * g) ** 2, c.f, c.fraction))
    assert c.prediction_is_exact
    assert np.max(np.abs((c.predicted_db - truth)[inb])) < 0.2
    # Adding the gain to the smoothed response instead is off by much more, and reads flatter than the truth.
    summed = c.before_db + c.gain_db
    assert np.max(np.abs((summed - truth)[inb])) > 0.5
    assert flatness_db(c.f, summed, BAND) < flatness_db(c.f, truth, BAND) - 0.1
    assert abs(flatness_db(c.f, c.predicted_db, BAND) - flatness_db(c.f, truth, BAND)) < 0.05
    # On a response that changes gently the two agree, so nothing changes there.
    fg = np.linspace(0.0, FS / 2, 4097)
    hg = 10.0 ** (6.0 * np.exp(-0.5 * np.log2(np.maximum(fg, 1.0) / 1000.0) ** 2) / 20.0)  # 6 dB hump, octaves wide
    gentle = design_correction(fg, hg, BAND)
    assert np.max(np.abs((gentle.predicted_db - gentle.before_db - gentle.gain_db)[inb])) < 0.05
    # The prediction is saved with the correction and can be made for another measurement of the chain.
    back = Correction.load(c.save(tmp_path))
    assert back.prediction_is_exact and np.allclose(back.predicted_db, c.predicted_db)
    assert np.allclose(predict_response_db(back, f, h), c.predicted_db)
    # A file saved before the prediction was stored falls back to the sum and says so.
    arrays = c.arrays()
    arrays.pop("corr_after_db")
    np.savez_compressed(tmp_path / "correction_20000101_000000.npz", kind="correction", **arrays)
    old = Correction.load(tmp_path / "correction_20000101_000000.npz")
    assert not old.prediction_is_exact and np.allclose(old.predicted_db, summed)
    assert "older file" in old.describe() and "older file" not in back.describe()


def test_flatness_of_a_flat_response_is_zero():
    grid = np.geomspace(20.0, 20000.0, 400)
    assert flatness_db(grid, np.full(400, -17.0), BAND) == 0.0


def test_export_can_give_each_channel_its_own_correction(tmp_path):
    f, h = synthetic_response()
    left = design_correction(f, h, BAND)  # boosts around 3 kHz, cuts around 1 kHz
    right = design_correction(f, np.ones_like(h), BAND)  # flat response: nothing to correct
    assert np.max(np.abs(right.gain_db)) < 0.01
    rng = np.random.default_rng(4)
    stereo = np.clip(rng.normal(0.0, 0.1, size=(44100 * 2, 2)), -1.0, 1.0)
    src, dst = tmp_path / "song.wav", tmp_path / "song lr.wav"
    wavfile.write(src, 44100, (stereo * 32767).astype(np.int16))
    info = export_corrected_wav([left, right], src, dst)
    _, data = wavfile.read(dst)
    out = data.astype(float) / 32767.0
    trim = 10 ** (info["trim_db"] / 20)
    # The right channel is the original, turned down by the common trim; the left has been equalised.
    assert np.max(np.abs(out[:, 1] - stereo[:, 1] * trim)) < 3e-4
    assert np.std(out[:, 0] - stereo[:, 0] * trim) > 0.02
    # One correction per channel is required.
    import pytest
    with pytest.raises(ValueError, match="2 channels"):
        export_corrected_wav([left], src, tmp_path / "bad.wav")


def test_export_command_takes_several_songs_and_folders(tmp_path, capsys):
    from speakercal import cli

    f, h = synthetic_response()
    left, right = design_correction(f, h, BAND, label="Left"), design_correction(f, np.ones_like(h), BAND, label="Right")
    lp, rp = left.save(tmp_path / "c1"), right.save(tmp_path / "c2")
    rng = np.random.default_rng(5)
    album = tmp_path / "album"
    album.mkdir()
    for name in ("one.wav", "two.wav", "two (corrected).wav"):
        wavfile.write(album / name, 44100, (np.clip(rng.normal(0.0, 0.1, size=(22050, 2)), -1, 1) * 32767).astype(np.int16))
    single = tmp_path / "single.wav"
    wavfile.write(single, 44100, (np.clip(rng.normal(0.0, 0.1, size=(22050, 2)), -1, 1) * 32767).astype(np.int16))
    (album / "notes.txt").write_text("not a song")
    out = tmp_path / "out"
    code = cli.main(["export", "--left", str(lp), "--right", str(rp), "--out-dir", str(out), "--suffix", "corrected, test",
                     "--song", str(album), str(single), str(single)])
    assert code == 0
    # Each song once; the copy that was already corrected and the text file are left alone.
    assert sorted(p.name for p in out.iterdir()) == ["one (corrected, test).wav", "single (corrected, test).wav",
                                                    "two (corrected, test).wav"]
    assert "3 written" in capsys.readouterr().out
    # A file that cannot be read is reported and the others are still written.
    (tmp_path / "broken.wav").write_bytes(b"not audio")
    code = cli.main(["export", "--left", str(lp), "--right", str(rp), "--out-dir", str(tmp_path / "out2"),
                     "--song", str(tmp_path / "broken.wav"), str(single)])
    assert code == 2 and (tmp_path / "out2" / "single (corrected).wav").exists()
    # --out names one file, so it cannot take two songs.
    assert cli.main(["export", "--left", str(lp), "--right", str(rp), "--out", str(tmp_path / "x.wav"),
                     "--song", str(album)]) == 2


def test_export_keeps_the_format_and_avoids_clipping(tmp_path):
    f, h = synthetic_response()
    c = design_correction(f, h, BAND)
    rng = np.random.default_rng(3)
    stereo = np.clip(rng.normal(0.0, 0.25, size=(44100 * 2, 2)), -1.0, 1.0)
    src, dst = tmp_path / "song.wav", tmp_path / "out" / "song corrected.wav"
    wavfile.write(src, 44100, (stereo * 32767).astype(np.int16))
    info = export_corrected_wav(c, src, dst)
    sr, data = wavfile.read(dst)
    assert sr == 44100 and data.dtype == np.int16 and data.shape == (44100 * 2, 2)
    assert info["channels"] == 2 and info["trim_db"] <= 0.0
    assert np.max(np.abs(data)) <= 32767 * 10 ** (-0.3 / 20) + 2  # under the ceiling, bar the dither
    assert not np.array_equal(data[:, 0], data[:, 1])  # channels stay separate


def test_timing_corrections_of_december_2026_are_refused_and_not_listed(tmp_path):
    import json

    import pytest

    from speakercal.correct import list_corrections

    f, h = synthetic_response()
    good = design_correction(f, h, BAND, label="Left")
    good.write(tmp_path / "correction_1.npz")
    old = good.arrays()
    old["corr_meta"] = json.dumps({**json.loads(old["corr_meta"]), "timing": {"periods": 16.0, "delay_s": 0.25, "length_s": 1.0}})
    np.savez(tmp_path / "correction_2.npz", **old)
    with pytest.raises(ValueError, match="timing correction"):
        Correction.load(tmp_path / "correction_2.npz")
    assert [c.name for c in list_corrections(tmp_path)] == ["correction_1"]
