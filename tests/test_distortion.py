"""Distortion correction, on a simulated panel that follows its equation of motion and not the model fitted to it."""
import numpy as np
import pytest
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfilt

from speakercal.correct import design_correction, export_corrected_wav
from speakercal.distortion import (DistortionModel, TestSpec, analyze, build_schedule, list_models, load_recording, run_distortion, run_levels,
                                   save_recording)
from speakercal.sim import panel_speaker, simulate_chain

FS = 48000
SPEC = TestSpec(level_dbfs=-20.0)
SHORT = TestSpec(level_dbfs=-20.0, dur=6.0)
PANEL = dict(f0=48.0, q=1.0, force=(0.9, -9.0), stiffness=(0.5, 12.0))  # bass distortion about as the LRS+ sweeps read


def room():
    rng, t = np.random.default_rng(3), np.arange(int(0.4 * FS)) / FS
    h = rng.normal(size=len(t)) * np.exp(-t / 0.07) * 0.04
    h[:150], h[0] = 0.0, 1.0
    return h


def player(speaker, mic=lambda y: y, noise=-70.0, seen=None):
    def play(x):
        if seen is not None:
            seen.append(x)
        y = fftconvolve(speaker(x), room())[: len(x)]
        rec, _ = simulate_chain(y, FS, FS, ppm=60.0, channel=False, nonlinearity=0.0, noise_dbfs=noise, seed=len(x) % 97)
        return mic(rec), FS, {"source": "simulation"}
    return play


def panel(x):
    return panel_speaker(x, FS, **PANEL)


@pytest.fixture(scope="module")
def result():
    return run_distortion(player(panel), FS, SPEC, label="Left")


def test_the_test_signal_keeps_to_the_level_limit():
    with pytest.raises(ValueError, match="above the limit"):
        TestSpec(level_dbfs=-19.0)
    seg = next(s for s in build_schedule(FS, SPEC).segments if s.kind == "music")
    assert np.max(np.abs(build_schedule(FS, SPEC).samples[seg.start : seg.start + seg.length])) <= 10 ** (-19.0 / 20)


def test_harmonics_read_what_the_panel_makes():
    # A steady tone through the same panel, its harmonics read directly.
    t = np.arange(4 * FS) / FS
    y = panel_speaker(0.1 * np.sin(2 * np.pi * 80.0 * t), FS, **PANEL)[2 * FS :]
    level = [abs(np.mean(y * np.exp(-2j * np.pi * 80.0 * n * t[: len(y)]))) for n in (1, 2, 3)]
    sched = build_schedule(FS, SPEC)
    rec, _ = simulate_chain(panel(sched.samples), FS, FS, ppm=60.0, channel=False, nonlinearity=0.0, noise_dbfs=-90.0)
    rep = analyze(sched, SPEC, rec, FS)
    i = int(np.argmin(np.abs(rep.f - 80.0)))
    for n in (2, 3):
        assert abs(rep.hd_db[n][i] - 20 * np.log10(level[n - 1] / level[0])) < 1.5


def test_the_correction_lowers_harmonics_and_sum_and_difference_tones(result):
    assert result.model.trusted and result.model.probe_error < 0.05
    assert abs(result.model.f0 - 48.0) < 5.0
    rows = {r["what"]: r["before"] - r["after"] for r in result.rows()}
    assert result.plain.band(40, 60, 2) > -25.0  # there was something to correct
    assert rows["40 to 60 Hz, 2nd harmonic"] > 15.0 and rows["60 to 100 Hz, 2nd harmonic"] > 20.0
    assert rows["40 to 60 Hz, 3rd harmonic"] > 8.0
    assert all(v > 12.0 for k, v in rows.items() if "sum and difference" in k)


def bass_line(seconds=6.0, seed=5):
    rng, n = np.random.default_rng(seed), int(seconds * FS)
    x = np.zeros(n)
    for a in range(0, n, FS // 2):
        t = np.arange(n - a) / FS
        f = rng.choice([41.2, 49.0, 55.0, 65.4, 82.4, 98.0])
        x[a:] += 0.5 * sum(np.sin(2 * np.pi * f * k * t) / k**1.3 * np.exp(-3 * t * k**0.5) for k in range(1, 7))
        for f in rng.choice([196.0, 262.0, 330.0, 440.0, 659.0], 3):
            x[a:] += 0.12 * np.sin(2 * np.pi * f * t) * np.exp(-4 * t)
    return x / np.max(np.abs(x))


def error_db(x, played):
    """What the panel gets wrong of x when `played` is sent to it, against the same panel at a thousandth of the level."""
    right = panel(1e-3 * x) * 1e3
    return 10 * np.log10(np.sum((panel(played) - right) ** 2) / np.sum(right**2))


def test_music_comes_out_cleaner(result):
    x = bass_line() * 10 ** (-14 / 20)
    y, went = result.model.apply(x, FS)
    assert len(y) == len(x) and went["share"] == 1.0 and went["movement_db"] < 1.0
    assert error_db(x, y) < error_db(x, x) - 12.0


def test_the_volume_setting_is_allowed_for(result):
    # The same sound at the speaker: half the digital level with the volume 6.02 dB higher.
    x = bass_line(3.0) * 10 ** (-14 / 20)
    db = 20 * np.log10(2.0)
    y, _ = result.model.apply(x, FS)
    z, _ = result.model.apply(0.5 * x, FS, volume_db=db)
    assert np.allclose(2.0 * z, y, atol=1e-6)
    # Leaving it out leaves most of the distortion in.
    w, _ = result.model.apply(0.5 * x, FS)
    assert error_db(x, 2.0 * w) > error_db(x, y) + 6.0


def test_beyond_what_was_measured_the_panel_is_not_driven_further(result):
    m = result.model
    for level in (-14.0, -8.0, -2.0):
        x = bass_line(3.0) * 10 ** (level / 20)
        y, went = m.apply(x, FS)
        before, after = (np.max(np.abs(np.asarray(_movement(m, v)))) for v in (x, y))
        assert after <= max(m.d_max, before * 10 ** (2.0 / 20)) * 1.01
        assert np.all(np.isfinite(y))
    assert went["beyond_measured_pct"] > 1.0 and went["movement_db"] > 6.0


def _movement(m, x):
    from speakercal.distortion import _low_rate, sources

    low, fl = _low_rate(x, FS)
    return sources(low, fl, m.f0, m.q, m.mix, m.mix3)[2]


def test_distortion_of_the_microphone_is_not_corrected():
    seen = []
    res = run_distortion(player(lambda x: panel_speaker(x, FS, force=(0.0, 0.0), stiffness=(0.0, 0.0)),
                                mic=lambda y: y + 0.25 * y * y, seen=seen), FS, SHORT)
    assert res.plain.band(60, 100, 2) > -45.0  # it is heard
    assert not res.model.trusted and res.corrected is None and len(seen) == 1  # and nothing more is played for it


def test_a_speaker_without_distortion_is_left_alone():
    res = run_distortion(player(lambda x: panel_speaker(x, FS, force=(0.0, 0.0), stiffness=(0.0, 0.0))), FS, SHORT)
    assert not res.model.trusted and res.corrected is None
    assert res.plain.band(100, 200, 2) < -60.0


def test_saved_and_loaded(result, tmp_path):
    again = DistortionModel.load(result.model.save(tmp_path))
    x = bass_line(2.0) * 0.2
    assert np.array_equal(again.apply(x, FS)[0], result.model.apply(x, FS)[0]) and again.label == "Left"
    with pytest.raises(ValueError, match="does not hold a distortion model"):
        np.savez(tmp_path / "other.npz", a=1)
        DistortionModel.load(tmp_path / "other.npz")
    rec, fs_rec, info = player(panel)(build_schedule(FS, SPEC).samples)
    rep = load_recording(save_recording(tmp_path, "plain", SPEC, FS, rec, fs_rec, info))
    assert abs(rep.band(60, 100, 2) - result.plain.band(60, 100, 2)) < 0.3


def test_songs_are_written_with_each_speakers_model(result, tmp_path):
    f = np.linspace(0.0, 24000.0, 4097)
    flat = design_correction(f, np.ones_like(f), (200.0, 8000.0))
    x = np.stack([bass_line(2.0, 1), bass_line(2.0, 2)], axis=1) * 0.2
    wavfile.write(tmp_path / "song.wav", FS, x.astype(np.float32))
    info = export_corrected_wav([flat, flat], tmp_path / "song.wav", tmp_path / "out.wav", distortion=[result.model] * 2)
    y = wavfile.read(tmp_path / "out.wav")[1]
    for k in range(2):
        assert np.allclose(y[:, k], result.model.apply(x[:, k], FS)[0], atol=1e-4)
    assert info["trim_db"] == 0.0 and [d["share"] for d in info["distortion"]] == [1.0, 1.0]
    # Close to full scale the peaks still stay below the ceiling.
    wavfile.write(tmp_path / "loud.wav", FS, (x * 4.99).astype(np.float32))
    loud = export_corrected_wav([flat, flat], tmp_path / "loud.wav", tmp_path / "loud2.wav", distortion=[result.model] * 2)
    assert loud["peak_after_dbfs"] <= -0.29


def test_the_commands(tmp_path, capsys):
    from speakercal import cli

    assert cli.main(["distortion", "--sim", "--level", "-20", "--dur", "6", "--save", str(tmp_path)]) == 0
    said = capsys.readouterr().out
    assert "lower by" in said and "Saved" in said
    (model,) = tmp_path.glob("distortion_*.npz")
    assert cli.main(["distortion", "--level", "-10"]) == 2  # refused before anything is played
    f = np.linspace(0.0, 24000.0, 4097)
    c = design_correction(f, np.ones_like(f), (200.0, 8000.0)).save(tmp_path / "c")
    wavfile.write(tmp_path / "s.wav", FS, np.stack([bass_line(2.0)] * 2, axis=1).astype(np.float32) * 0.1)
    args = ["export", "--song", str(tmp_path / "s.wav"), "--left", str(c), "--right", str(c), "--out-dir", str(tmp_path / "o")]
    assert cli.main([*args, "--volume", "3"]) == 2
    assert cli.main([*args, "--distortion", str(model), str(model), "--volume", "-6"]) == 0
    assert "panel movement" in capsys.readouterr().out


def test_several_levels_quietest_first_and_no_louder_than_is_safe():
    seen, said = [], []
    specs = [TestSpec(level_dbfs=v, dur=6.0) for v in (-20.0, -32.0, -26.0)]
    run = run_levels(player(panel, seen=seen), FS, specs, "Left", said.append)
    assert [d.spec.level_dbfs for d in run.plain] == [-32.0, -26.0, -20.0] and not run.stopped
    peaks = [np.max(np.abs(x)) for x in seen]
    assert len(seen) == 4 and peaks[0] <= peaks[1] <= peaks[2]
    h2 = [d.band(60, 100, 2) for d in run.plain]
    assert 4.0 < h2[1] - h2[0] < 8.0 and 4.0 < h2[2] - h2[1] < 8.0  # a second harmonic rises dB for dB
    assert run.result.corrected.band(60, 100, 2) < h2[2] - 12.0

    # A panel that distorts far more: after the level where a harmonic reaches a third, nothing louder is played.
    seen.clear()
    low = butter(4, 400.0, "low", fs=FS, output="sos")  # the bass only: the timing pilot has to stay clean
    bad = run_levels(player(lambda x: x + 16.0 * sosfilt(low, x) ** 2, seen=seen), FS, specs)
    assert "nothing louder" in bad.stopped and len(bad.plain) == 2 and len(seen) <= 3
    assert [d.spec.level_dbfs for d in bad.plain] == [-32.0, -26.0]
    assert bad.result.corrected is None or bad.result.corrected.spec.level_dbfs == -26.0

    # Nor one that would overload the microphone, nor any once it has been told to stop.
    seen.clear()
    loud = run_levels(player(panel, mic=lambda y: y * 0.6 / np.max(np.abs(y)), seen=seen), FS, specs, should_stop=lambda: len(seen) > 0)
    assert "overloaded" in loud.stopped and len(seen) == 1 and loud.result is None


def test_listing_leaves_out_models_that_explain_nothing(result, tmp_path):
    result.model.save(tmp_path)
    np.savez(tmp_path / "distortion_0.npz", a=1)
    (m,) = list_models(tmp_path)
    assert m.trusted and "Left" in m.title
