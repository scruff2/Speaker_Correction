"""What a correction aims for, and the dips it leaves alone."""
import numpy as np
import pytest
from scipy.signal import freqz

from speakercal.correct import Correction, design_correction, log_grid, predict_response_db, smoothed_response_db
from speakercal.dips import excess_phase, find_dips, judge
from speakercal.target import Target

FS = 48000
F = np.fft.rfftfreq(65536, 1 / FS)
BAND = (100.0, 8000.0)
LEAD = np.exp(-2j * np.pi * F * 0.002)


def late(strength, ms, own=1.0):
    return LEAD * own * (1 + strength * np.exp(-2j * np.pi * F * ms / 1000))


def notch(hz, depth_db, q):
    """A dip in the speaker itself: minimum phase, filled exactly by its inverse."""
    s = 1j * F / hz
    return (1 + s * 10 ** (-depth_db / 20) / q + s * s) / (1 + s / q + s * s)


def test_a_slope_is_reached_and_held_above_the_band():
    x = np.log2(np.maximum(F, 1) / 800)
    h = 10 ** (4 * np.exp(-(x / 0.8) ** 2) / 20) * LEAD
    c = design_correction(F, h, BAND, target=Target(-1.0))
    g = c.f
    after = predict_response_db(c, F, h)
    inb = (g >= 120) & (g <= 7000)
    assert np.polyfit(np.log2(g[inb]), after[inb], 1)[0] == pytest.approx(-1.0, abs=0.03)
    assert c.unevenness(after) < 0.2 < 1.0 < c.unevenness(c.before_db)
    at = lambda hz: float(c.gain_at(np.array([hz]))[0])  # noqa: E731
    assert at(12000) == pytest.approx(at(19000), abs=0.01) and at(12000) == pytest.approx(-3.0, abs=0.25)
    assert abs(at(30)) < 0.01  # the deep bass is not raised
    w, y = freqz(c.fir(FS), worN=1 << 15, fs=FS)
    sel = (w > 50) & (w < 18000)
    assert np.max(np.abs(20 * np.log10(np.abs(y[sel])) - c.gain_at(w[sel]))) < 0.3


def test_flat_is_what_it_was(tmp_path):
    h = late(0.4, 0.9)
    a, b = design_correction(F, h, BAND), design_correction(F, h, BAND, target=Target(0.0), dips=[])
    assert np.array_equal(a.gain_db, b.gain_db) and a.shape_db is None and a.target == "flat"


def test_a_curve_from_a_file_and_saving(tmp_path):
    p = tmp_path / "house.txt"
    p.write_text("* my curve\n50 4\n200 1\n1000 0\n10000 -5\n")
    t = Target.from_file(p, -0.5)
    s = t.shape(np.array([50.0, 200.0, 1000.0, 8000.0, 16000.0]), (50.0, 8000.0))
    assert s[2] == 0 and s[1] == pytest.approx(1 + 0.5 * np.log2(5)) and s[3] == s[4] < -4
    c = design_correction(F, late(0.4, 0.9), BAND, target=t, label="Left")
    d = Correction.load(c.save(tmp_path))
    assert np.array_equal(d.shape_db, c.shape_db) and "house" in d.target and "house" in d.describe()
    with pytest.raises(ValueError, match="slope"):
        Target(-5.0)


def reasons(h, gated=None, **kw):
    g, db = smoothed_response_db(F, h)
    return g, judge(find_dips(g, db, BAND), g, F, h, FS, gated, **kw)


def test_the_phase_tells_a_stronger_late_sound():
    for strength, turns in ((0.8, False), (1.25, True)):
        x = excess_phase(F, late(strength, 1.0), FS)
        a, b = np.interp([400.0, 600.0], F, x)
        assert (abs(b - a) > np.pi) == turns
    _, left = reasons(late(1.25, 1.0))
    assert min(abs(d.hz - 500) for d in left) < 15 and "stronger" in left[0].why


def test_the_speakers_own_dip_is_corrected_and_the_reflections_is_not():
    own = notch(3000.0, 9.0, 1.4)
    h = late(0.8, 1.0, own)
    g, gated = smoothed_response_db(F, LEAD * own)
    gated = np.where(g > 300, gated, np.nan)
    assert any(abs(np.log2(d.hz / 3000)) < 0.2 for d in find_dips(g, gated, BAND))
    _, left = reasons(h, gated)
    assert any(abs(d.hz - 500) < 25 for d in left)
    only_own = reasons(LEAD * own, gated)[1]
    assert only_own == []
    c = design_correction(F, h, BAND, dips=left, max_boost_db=12)
    plain = design_correction(F, h, BAND, max_boost_db=12)
    i = int(np.argmin(np.abs(g - 500)))
    assert plain.gain_db[i] > c.gain_db[i] + 5 and c.gain_db[i] >= 0
    assert np.all(c.gain_db <= plain.gain_db + 1e-9)  # it only ever takes boost away
    j = plain.gain_db <= 0
    assert np.allclose(c.gain_db[j], plain.gain_db[j])  # and the peaks are cut as before
    assert c.dips and "left alone" in c.describe()


def test_a_dip_that_most_positions_lack():
    g = log_grid()
    dip = -10 * np.exp(-(np.log2(g / 400) / 0.2) ** 2)
    have = lambda n: judge(find_dips(g, dip * n / 5, BAND), g, spots_db=[dip] * n + [0 * g] * (5 - n))  # noqa: E731
    assert have(2) and "positions" in have(2)[0].why
    assert not have(4)


def test_a_wide_dip_is_tone_and_a_flat_response_has_none():
    g = log_grid()
    assert not find_dips(g, -8 * np.exp(-(np.log2(g / 900) / 2.0) ** 2), BAND)
    assert not find_dips(g, np.zeros_like(g), BAND)


def test_reverberation_does_not_make_the_speakers_own_dip_a_reflection():
    from speakercal.sweep import gated_response_db

    rng, n = np.random.default_rng(4), 65536
    t = np.arange(int(0.17 * FS)) / FS
    tail = rng.normal(size=len(t)) * np.exp(-t / 0.05) * 0.03 * (t > 0.006)
    tail[0] = 1.0
    for hz, wide in ((1700.0, 1.4), (4000.0, 1.6)):
        ir = np.fft.irfft(notch(hz, 9.0, wide) * np.fft.rfft(tail, n), n)
        h = np.fft.rfft(np.roll(ir, int(0.002 * FS)), n)
        gated, _ = gated_response_db(ir, 0, FS, 5.0)
        g, db = smoothed_response_db(F, h)
        near = lambda dips: [d for d in dips if abs(np.log2(d.hz / hz)) < 0.2]  # noqa: E731
        (d,) = near(find_dips(g, db, BAND))
        turn = excess_phase(F, h, FS)
        assert abs(np.interp(d.hi, F, turn) - np.interp(d.lo, F, turn)) > np.pi  # its phase alone would blame the room
        assert not near(judge(find_dips(g, db, BAND), g, F, h, FS, gated, 5.0))


def test_a_reflection_inside_the_gate_is_not_taken_for_the_speaker():
    from types import SimpleNamespace

    from scipy.signal import hilbert

    from speakercal.dips import first_reflection_ms, of_sweep
    from speakercal.sweep import gated_response_db

    n, at = 65536, 0.0026
    ir = np.fft.irfft(1 + 0.7 * np.exp(-2j * np.pi * F * at) + 0j, n)
    view = np.roll(ir, 240)[:9600]
    t_ms = (np.arange(9600) - 240) / 48.0
    etc = 20 * np.log10(np.maximum(np.abs(hilbert(view)), 1e-9) / np.max(np.abs(hilbert(view))))
    assert first_reflection_ms(t_ms, etc, 5.0) == pytest.approx(2.6, abs=0.1)
    assert first_reflection_ms(t_ms, etc, 2.0) is None
    g, room = smoothed_response_db(F, np.fft.rfft(np.roll(ir, 96), n))
    rep = SimpleNamespace(t_ms=t_ms, etc_db=etc, gate_ms=5.0, gated_db=gated_response_db(ir, 0, FS, 5.0)[0], ir_full=ir, i0=0,
                          fs=FS, room_db=room, f=F, h_room=np.fft.rfft(np.roll(ir, 96), n))
    left = of_sweep(rep, BAND)
    # The comb of a 2.6 ms reflection. Its lowest dip, at 192 Hz, is as wide as a speaker's own and passes for one.
    for hz in (577, 962):
        assert any(abs(d.hz / hz - 1) < 0.05 for d in left), (hz, left)


def test_target_and_dips_on_the_command_line(tmp_path, monkeypatch, capsys):
    from speakercal import cli
    from speakercal.sim import simulate_chain
    from speakercal.sweep import SweepSpec, build_sweep_schedule, save_sweep_capture

    monkeypatch.setattr(cli, "CAPTURE_DIR", tmp_path / "captures")
    spec = SweepSpec(dur=4.0)
    rec, _ = simulate_chain(build_sweep_schedule(FS, spec).samples, FS, FS, ppm=100.0, noise_dbfs=-75.0)
    path = str(save_sweep_capture(tmp_path / "captures", spec, FS, rec, FS, {}, {"source": "simulation"}))
    assert cli.main(["correct", "--capture", path, "--slope", "-1"]) == 0
    out = capsys.readouterr().out
    assert "-1.0 dB per octave" in out and "Dips left alone" in out and "Hz (" in out  # the simulated reflections' dips
    assert cli.main(["correct", "--capture", path, "--fill-dips"]) == 0
    assert "Hz (" not in capsys.readouterr().out.split("Dips left alone")[1].splitlines()[0]
    assert cli.main(["correct", "--capture", path, "--slope", "-9"]) == 2
