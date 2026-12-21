"""The export for Equalizer APO: the files hold the same filter the corrected songs are made with."""
import numpy as np
from scipy.io import wavfile

from speakercal.apo import (config_text, device_pattern, export_apo, graphic_eq_gain, graphic_eq_line, graphic_eq_points,
                            headroom_db, safe_name)
from speakercal.correct import design_correction

BAND = (200.0, 8000.0)


def response(peak_hz, depth=0.5):
    f = np.linspace(0.0, 24000.0, 4097)
    return f, 10.0 ** (depth * np.exp(-0.5 * (np.log2(np.maximum(f, 1.0) / peak_hz) / 0.3) ** 2))


def pair():
    left = design_correction(*response(1000.0), BAND, max_boost_db=6.0, label="Left")
    right = design_correction(*response(3000.0, -0.6), BAND, max_boost_db=6.0, label="Right")
    return left, right


def test_impulse_files_are_the_filter_the_song_export_uses(tmp_path):
    left, right = pair()
    info = export_apo(left, right, tmp_path, "LRS+ listening position", rates=(44100, 48000))
    assert info["stem"] == "LRS_listening_position" and info["folder"] == tmp_path / "LRS_listening_position"
    assert [p.name for p in info["impulses"]] == ["LRS_listening_position_44100.wav", "LRS_listening_position_48000.wav"]
    rng = np.random.default_rng(0)
    for path, fs in zip(info["impulses"], (44100, 48000)):
        sr, h = wavfile.read(path)
        assert sr == fs and h.dtype == np.float32 and h.ndim == 2 and h.shape[1] == 2
        x = rng.normal(0.0, 0.1, fs)
        for ch, c in enumerate((left, right)):
            via_file = np.convolve(x, h[:, ch].astype(float))[: len(x)]
            assert np.max(np.abs(via_file - c.apply(x, fs))) < 1e-5  # the same filter, to float32 precision
            # and its magnitude is the designed gain
            f = np.fft.rfftfreq(1 << 16, 1.0 / fs)
            sel = (f >= 150.0) & (f <= 10000.0)
            got = 20 * np.log10(np.abs(np.fft.rfft(h[:, ch], 1 << 16))[sel])
            assert np.max(np.abs(got - c.gain_at(f[sel]))) < 0.25
    # left and right are different filters, in that order
    _, h = wavfile.read(info["impulses"][0])
    assert not np.allclose(h[:, 0], h[:, 1])


def test_graphic_eq_follows_the_curve_and_is_zero_at_its_ends():
    left, right = pair()
    for c in (left, right):
        line = graphic_eq_line(c)
        assert line.startswith("GraphicEQ: ") and line.isascii()
        f, g = graphic_eq_points(c)
        assert g[0] == 0.0 and g[-1] == 0.0 and np.all(np.diff(f) > 0) and len(f) < 300
        dense = np.geomspace(20.0, 20000.0, 4000)
        err = graphic_eq_gain(line, dense) - c.gain_at(dense)
        assert np.max(np.abs(err)) < 0.1  # Equalizer APO's interpolation between the points gives our curve back
    flat = design_correction(*response(1000.0, 0.0), BAND)
    assert graphic_eq_line(flat) == "GraphicEQ: 20.0 0.00; 20000.0 0.00"


def test_configuration_selects_by_sample_rate_and_falls_back_to_the_graphic_eq():
    left, right = pair()
    text = config_text("lrs", left, right, rates=(44100, 48000), device="RR2160 MkII")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    assert lines[:3] == ["Device: RR2160 MkII", "Preamp: -6.0 dB", "Channel: L R"]
    assert lines[3:8] == ["If: sampleRate == 44100", "Convolution: lrs_44100.wav", "ElseIf: sampleRate == 48000",
                          "Convolution: lrs_48000.wav", "Else:"]
    assert lines[8] == "Channel: L" and lines[9].startswith("GraphicEQ: ")
    assert lines[10] == "Channel: R" and lines[11].startswith("GraphicEQ: ")
    assert lines[12:] == ["EndIf:", "Channel: all", "Device: all"]  # leaves nothing selected for what follows
    assert text.isascii() and "`" not in text
    # Without a device there is no Device line at all; without rates, no If.
    plain = config_text("lrs", left, right, rates=(), device="")
    assert "Device:" not in plain and "If:" not in plain and "EndIf:" not in plain and plain.count("GraphicEQ: ") == 2
    assert "Preamp: -3.0 dB" in config_text("lrs", left, right, preamp_db=3)


def test_headroom_covers_the_largest_boost():
    left, right = pair()
    assert headroom_db(left, right) == 6.0  # both reach the 6 dB limit
    small = design_correction(*response(1000.0, -0.11), BAND, max_boost_db=6.0)  # boosts by about 2.2 dB
    boost = float(np.max(small.gain_db))
    assert 0 < boost < 3 and headroom_db(small, small) >= boost and headroom_db(small, small) - boost < 0.5
    cut_only = design_correction(*response(1000.0, 0.0), BAND)
    assert headroom_db(cut_only, cut_only) == 0.0


def test_export_writes_one_folder_and_says_how_to_use_it(tmp_path):
    left, right = pair()
    info = export_apo(left, right, tmp_path / "out", "my room!", device="RR2160", rates=(44100,))
    names = sorted(p.name for p in info["folder"].iterdir())
    assert names == ["README.txt", "my_room.txt", "my_room_44100.wav", "my_room_graphic_eq.txt"]
    assert info["include"] == "Include: my_room\\my_room.txt" and info["preamp_db"] == -6.0
    readme = info["readme"].read_text(encoding="ascii")
    assert info["include"] in readme and "RR2160" in readme and "exclusive" in readme
    raw = info["config"].read_bytes()
    assert b"\r\n" in raw and raw.isascii()  # Windows line ends, plain ASCII
    geq = info["graphic_eq"].read_text(encoding="ascii")
    assert "Convolution" not in geq and geq.count("GraphicEQ: ") == 2 and "Device: RR2160" in geq
    # Exporting again replaces the files and nothing else.
    again = export_apo(left, right, tmp_path / "out", "my room!", device="", rates=(44100,))
    assert sorted(p.name for p in again["folder"].iterdir()) == names
    assert "Device:" not in again["config"].read_text(encoding="ascii")


def test_names_and_device_words():
    assert safe_name("LRS+ listening position") == "LRS_listening_position"
    assert safe_name("  ..  ") == "speakercal" and safe_name("a/b\\c`d") == "a_b_c_d"
    assert device_pattern("Speakers (RR2160 MkII)") == "RR2160 MkII Speakers"
    assert device_pattern("Speakers (2- Realtek(R) Audio)") == "Realtek(R) Audio Speakers"
    assert device_pattern("Plain name") == "Plain name"
