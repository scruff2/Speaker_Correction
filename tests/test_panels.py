"""Two sessions compared: a real change is told from the microphone not being put back exactly. No sound."""
import numpy as np
import pytest

from speakercal import decay, panels
from speakercal import guided as g
from speakercal.reflections import early_level

LEAD = 4800
F = 1000.0 * 2.0 ** (np.arange(-9, 10) / 3.0)


def session(root, name, left_over, seed, volume=1.0, places=range(1, 6), simulated=True):
    """A session as the simulated room gives it, straight from the impulse responses."""
    s = g.Session(root / "sessions" / name, g.Settings(), simulated)
    s.record("setup", g.Outcome([(g.PASS, "")]))
    rig, width = g.SimRig(left_over, 2.0, seed), 2 ** (1 / 6) - 2 ** (-1 / 6)
    for k in places:
        d = {}
        for side in g.SIDES:
            h = np.concatenate([np.zeros(LEAD), g.simulated_room(side, rig.really_at(g.SPOTS[k - 1][0]), left_over)])
            h = volume * (h + np.random.default_rng(seed).normal(0.0, 2e-5, len(h)))
            i0 = int(np.argmax(np.abs(h)))
            t20 = [decay.band_decay(e, i0, g.FS, width * c)[0] for c, e in zip(F, decay._envelopes(h, g.FS, F, 1 / 3))]
            d[side] = {"early_db": early_level(h, i0, g.FS), "t_f": F, "t20": t20, "curve": np.zeros(len(g.log_grid()))}
        s.record(f"spot_{k}", g.Outcome([(g.PASS, "")], d))
    return s


@pytest.fixture(scope="module")
def three(tmp_path_factory):
    root = tmp_path_factory.mktemp("panels")
    return session(root, "20270105_100000", 1.0, 1), session(root, "20270106_100000", 1.0, 2, volume=0.5), session(root, "20270107_100000", 0.4, 3)


def test_panels_are_told_from_putting_the_microphone_back(three):
    bare, again, treated = three
    assert not [c.what for c in panels.compare(bare, again) if c.clear]  # nor does the volume control matter
    changes = panels.compare(bare, treated)
    first, by = changes[0], {c.what: c for c in changes}
    assert first.clear and -8.0 < first.change < -3.0 and first.verdict == "lower"
    c = by["Decay time, 4 kHz"]
    assert c.clear and c.pairs == 10 and abs(c.change - 100.0 * (0.26 / 0.35 - 1.0)) < 6.0  # as simulated: 0.35 s and 0.26 s
    assert abs(100.0 * (c.after / c.before - 1.0) - c.change) < 0.1
    assert "weaker" in panels.in_words(changes)[0] and "did not clearly change" in panels.in_words(panels.compare(bare, again))[0]


def test_the_page(three):
    bare, again, treated = three
    assert panels.order(treated, bare) == (bare, treated)
    text = panels.write(bare, treated).read_text(encoding="utf-8")
    assert "<b>Simulated.</b>" in text and "<td class=n>lower</td>" in text and text.count("<svg") == 3
    assert "http" not in text and "nan" not in text.lower()
    assert "<td class=n>no clear change</td>" in panels.build(bare, again) and "<td class=n>lower</td>" not in panels.build(bare, again)


def test_what_cannot_be_compared_is_refused(three, tmp_path):
    bare, again, _ = three
    assert "same one" in panels.why_not(bare, bare)
    few = g.Session(tmp_path / "sessions" / "a", g.Settings(), True)
    assert "share 0" in panels.why_not(bare, few)
    moved = g.Session(again.folder, again.settings, True, results=again.results, places=[(0, 0, 0)] * 5)
    assert "places were not the same" in panels.why_not(bare, moved)
    real = g.Session(again.folder, again.settings, False, results=again.results)
    assert "simulated" in panels.why_not(bare, real)
    with pytest.raises(ValueError, match="simulated"):
        panels.compare(bare, real)
    other = g.Session(again.folder, again.settings, True, results=again.results, equipment={"out": "Headphones"})
    assert any("output device" in w for w in panels.warnings(bare, other)) and not panels.warnings(bare, again)


def test_one_wild_place_does_not_make_a_clear_change():
    x = np.zeros(10)
    y = np.array([0.0, 0.1, -0.1, 0.0, 0.1, -0.1, 0.0, 0.1, 0.0, -9.0])
    assert not panels._judge("", "dB", x, y, False).clear
    assert panels._judge("", "dB", x, np.linspace(-1.2, -0.8, 10), False).clear
    assert panels._judge("", "s", np.full(10, np.nan), y, True) is None
    for sign in (1.0, -1.0):  # percent and logarithms agree
        c = panels._judge("", "s", np.ones(10), np.exp(sign * np.linspace(0.05, 0.15, 10)), True)
        assert c.clear and np.sign(c.change) == sign
