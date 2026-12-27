"""Installing a correction in Equalizer APO, in a folder made to look like its own. Nothing real is touched."""
from datetime import date

import numpy as np
import pytest

from speakercal import apo, apo_install as ai
from speakercal.apo_live import BYPASS, OFF, ON, read_all, set_state
from speakercal.correct import Correction, log_grid

RR, JBL, DAY = "Speakers (RR2160 MkII)", "Speakers (JBL PartyBox Club 120)", date(2027, 1, 5)


def pair(boost=4.0):
    f = log_grid()
    bump = np.exp(-(np.log2(f / 120.0) ** 2) * 4)
    return tuple(Correction(f, g * bump, -g * bump, (50.0, 300.0), 6.0, 12.0, 6, 0.0, label=side) for side, g in (("Left", boost), ("Right", -3.0)))


@pytest.fixture
def folder(tmp_path):
    """As on the user's laptop: a correction for each of two devices, and a line of the user's own."""
    for stem, device in (("LRS", "RR2160 MkII Speakers"), ("JBL", "JBL PartyBox Club 120 Speakers")):
        apo.export_apo(*pair(2.0), tmp_path, stem, device, rates=(48000,))
    (tmp_path / "config.txt").write_bytes(b"# mine\r\nInclude: LRS\\LRS.txt\r\nInclude: JBL\\JBL.txt\r\n")
    return tmp_path


def test_it_takes_the_place_of_the_one_for_the_same_speakers_only(folder):
    p = ai.plan(folder, RR, *pair(), today=DAY)
    assert p.stem == "RR2160_MkII_2027-01-05" and [s.stem for s in p.replaces] == ["LRS"] and -4 < p.louder_db < 0
    before = (folder / "config.txt").read_bytes()
    st = ai.install(folder, *pair(), p)
    assert st.state == ON and st.device == "RR2160 MkII Speakers"
    assert (folder / "config.txt").read_bytes() == before.replace(b"LRS\\LRS.txt", b"RR2160_MkII_2027-01-05\\RR2160_MkII_2027-01-05.txt")
    assert (folder / p.stem / ai.BEFORE).read_bytes() == before and (folder / "LRS" / "LRS.txt").is_file()
    assert ai.look(folder, RR, pair(), True, RR).mine and not ai.look(folder, RR, pair(5.0), True, RR).mine
    assert ai.look(folder, "Speakers (2- RR2160 MkII)", pair(), True, "").mine  # on another USB port
    assert ai.look(folder, JBL, pair(), True, JBL).live.stem == "JBL"
    assert ai.plan(folder, RR, *pair(), today=DAY).stem.endswith("_2")  # never over one that is there


def test_going_back(folder):
    ai.install(folder, *pair(), ai.plan(folder, RR, *pair(), today=DAY))
    assert ai.still_there(folder, "LRS", RR) and not ai.still_there(folder, "LRS", JBL) and not ai.still_there(folder, "gone", RR)
    set_state(folder, BYPASS, "RR2160_MkII_2027-01-05")
    assert ai.go_back(folder, "LRS").state == ON
    assert {s.stem: s.state for s in read_all(folder)} == {"LRS": ON, "JBL": ON}


@pytest.mark.parametrize("was", [BYPASS, OFF])
def test_a_new_one_is_on_whatever_the_old_one_was(folder, was):
    set_state(folder, was, "LRS")
    assert ai.install(folder, *pair(), ai.plan(folder, RR, *pair(), today=DAY)).state == ON
    assert [s.stem for s in read_all(folder)] == ["RR2160_MkII_2027-01-05", "JBL"]


def test_two_never_act_on_one_device(folder):
    text = (folder / "LRS" / "LRS.txt").read_text().replace("Device: RR2160 MkII Speakers", "Device: RR2160")
    (folder / "LRS" / "LRS.txt").write_text(text)
    p = ai.plan(folder, RR, *pair(), today=DAY)
    assert [s.stem for s in p.replaces] == ["LRS"]
    ai.install(folder, *pair(), p)
    assert "LRS" not in (folder / "config.txt").read_text()


def test_with_nothing_there_before(tmp_path):
    (tmp_path / "config.txt").write_text("")
    p = ai.plan(tmp_path, RR, *pair(), today=DAY)
    assert not p.replaces and ai.install(tmp_path, *pair(), p).state == ON


@pytest.mark.parametrize("broken", ["export_apo", "use"])
def test_a_failure_leaves_everything_as_it_was(folder, monkeypatch, broken):
    def fail(*_, **__):
        raise PermissionError("denied")

    before = (folder / "config.txt").read_bytes()
    p = ai.plan(folder, RR, *pair(), today=DAY)
    monkeypatch.setattr(ai, broken, fail)
    with pytest.raises(PermissionError):
        ai.install(folder, *pair(), p)
    assert (folder / "config.txt").read_bytes() == before and not (folder / p.stem).exists()


def test_speakers_that_are_not_known_are_refused(folder):
    with pytest.raises(ValueError):
        ai.plan(folder, "", *pair())
    assert ai.attached("No such device (at all)") is None
