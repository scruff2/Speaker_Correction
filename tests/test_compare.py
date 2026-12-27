"""Traces side by side, and files that go to and come from REW."""
import numpy as np
from scipy.signal import fftconvolve
import pytest
from scipy.io import wavfile

from speakercal.compare import difference, export_for_rew, load_trace, read_curve, trace_of
from speakercal.correct import log_grid, smooth_fractional_octave
from speakercal.sim import simulate_chain
from speakercal.sweep import SweepSpec, analyze_sweep, build_sweep_schedule, save_sweep_capture

FS = 48000
BAND = (100.0, 8000.0)


@pytest.fixture(scope="module")
def capture(tmp_path_factory):
    spec = SweepSpec(dur=4.0)
    rec, _ = simulate_chain(build_sweep_schedule(FS, spec).samples, FS, FS, ppm=100.0, noise_dbfs=-75.0)
    return save_sweep_capture(tmp_path_factory.mktemp("c"), spec, FS, rec, FS, {}, {"source": "simulation", "channel": "Left"})


def test_text_files_in_the_forms_other_programs_write(tmp_path):
    p = tmp_path / "a.txt"
    for text in ("* Measurement data by REW V5.31\n* Freq(Hz) SPL(dB) Phase(degrees)\n20.0 70.1 12\n40 71.2 -3.0\n80.5 -1.5e0 0",
                 "Freq, SPL\n20, 70.1, 0, this line has a comment\n40, 71.2\n80.5, -1.5", "20,0\t70,1\t3\n40\t71,2\n80,5\t-1,5",
                 "  20;70.1\n 40;71.2\n 80.5;-1.5"):
        p.write_text(text)
        f, db = read_curve(p)
        assert np.allclose(f, [20, 40, 80.5]) and np.allclose(db, [70.1, 71.2, -1.5]), text
    for text, says in (("nothing here", "no frequency"), ("40 1\n20 2", "rising"), ("20 1\n40 9999", "levels in dB")):
        p.write_text(text)
        with pytest.raises(ValueError, match=says):
            read_curve(p)
    p.write_text("20 1\n40 2")
    with pytest.raises(ValueError, match="too few"):
        load_trace(p)


def test_what_rew_is_given_is_what_was_measured(capture, tmp_path):
    t = load_trace(capture)
    out = export_for_rew(t.report, tmp_path, "x")
    back = load_trace(out["text"])
    assert difference(back, t, BAND)[2] < 0.1  # the text is spaced by octaves, our own points by hertz
    # The impulse response, taken to a frequency response the way any other program would.
    fs, ir = wavfile.read(out["wav"])
    assert fs == FS and ir.dtype == np.float32 and np.argmax(np.abs(ir)) == int(0.1 * FS) and np.max(np.abs(ir)) <= 0.91
    ir = np.pad(ir[int(0.098 * FS) : int(0.27 * FS)], (0, 1 << 16))
    f = np.fft.rfftfreq(len(ir), 1 / FS)
    g = log_grid()
    mine = t.curve(6)[1]
    theirs = 10 * np.log10(smooth_fractional_octave(f, np.abs(np.fft.rfft(ir)) ** 2, g, 6))
    d = (theirs - mine)[(g > 100) & (g < 8000)]
    assert np.std(d) < 0.2


def test_differences(capture):
    t = load_trace(capture)
    u = trace_of(t.report, "louder")
    u.db = u.db + 7.0
    assert difference(u, t, BAND)[2] < 1e-9 and difference(u, t, BAND, align=False)[2] == pytest.approx(7.0)
    u.db = u.db + np.where((u.f > 900) & (u.f < 1100), 3.0, 0.0)
    g, d, rms = difference(u, t, BAND)
    assert 0.2 < rms < 1.5 and 2.4 < d[np.argmin(np.abs(g - 1000))] < 3.2
    assert np.isnan(t.curve(6)[1][0])  # below the sweep nothing is claimed


def test_other_captures_are_refused(tmp_path):
    np.savez(tmp_path / "m.npz", music_spec="{}")
    with pytest.raises(ValueError, match="not a sweep"):
        load_trace(tmp_path / "m.npz")


def test_a_reverberant_rooms_detail_survives_the_text_file(tmp_path):
    # A real room's response changes every few hertz, up to the top. The simulated chain's two reflections do not show that.
    rng, t = np.random.default_rng(5), np.arange(int(0.6 * FS)) / FS
    room = rng.normal(size=len(t)) * np.exp(-t / 0.05) * 0.012
    room[:200], room[0] = 0.0, 1.0
    spec = SweepSpec(dur=4.0)
    sched = build_sweep_schedule(FS, spec)
    rec, _ = simulate_chain(fftconvolve(sched.samples, room)[: len(sched.samples)],
                            FS, FS, ppm=50.0, channel=False, nonlinearity=0.0, noise_dbfs=-85.0)
    rep = analyze_sweep(sched, spec, rec, FS)
    back = load_trace(export_for_rew(rep, tmp_path, "room")["text"])
    assert difference(trace_of(rep), back, (100.0, 8000.0), 6)[2] < 0.1
