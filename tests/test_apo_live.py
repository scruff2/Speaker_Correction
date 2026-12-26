"""The Live correction switch: it rewrites one line of Equalizer APO's config.txt and nothing else."""
import numpy as np
import pytest

from speakercal.apo import export_apo
from speakercal.apo_live import (ABSENT, BYPASS, OFF, ON, available, average_loudness_change_db, bypass_text, for_device,
                                 read_all, read_state, set_state, use)
from speakercal.correct import design_correction

BAND = (200.0, 8000.0)


def response(peak_hz, depth=0.5):
    f = np.linspace(0.0, 24000.0, 4097)
    return f, 10.0 ** (depth * np.exp(-0.5 * (np.log2(np.maximum(f, 1.0) / peak_hz) / 0.3) ** 2))


def installed(tmp_path, device="RR2160 MkII Speakers", before="# my notes\r\n", after="Preamp: -1 dB\r\n"):
    """A config folder as Equalizer APO has it, with one exported correction included."""
    left = design_correction(*response(1000.0, -0.6), BAND, max_boost_db=6.0, label="Left")  # a dip: boosted
    right = design_correction(*response(3000.0, -0.6), BAND, max_boost_db=6.0, label="Right")
    cfg = tmp_path / "config"
    cfg.mkdir()
    info = export_apo(left, right, cfg, "my room", device=device, rates=(44100,))
    (cfg / "config.txt").write_bytes((before + info["include"] + "\r\n" + after).encode("latin-1"))
    return cfg, left, right


def test_state_is_read_from_the_include_line(tmp_path):
    cfg, left, right = installed(tmp_path)
    st = read_state(cfg)
    assert st.state == ON and st.stem == "my_room" and st.line_no == 1
    assert st.device == "RR2160 MkII Speakers" and st.headroom_db == -6.0
    assert st.left.startswith("Left") and st.right.startswith("Right")
    assert st.other_active == 1  # the Preamp line after it; the comment does not count
    # The loudness change is the power gain averaged over the octaves and the two speakers.
    f = np.geomspace(20.0, 20000.0, 2000)
    want = 10 * np.log10(np.mean([np.mean(10 ** (c.gain_at(f) / 10)) for c in (left, right)]))
    assert abs(st.loudness_db - want) < 0.05 and 0.2 < st.loudness_db < 3.0
    assert abs(st.bypass_db - (-6.0 + st.loudness_db)) < 1e-9 and st.bypass_db < 0


def test_switching_rewrites_one_line_and_keeps_the_rest(tmp_path):
    cfg, _, _ = installed(tmp_path)
    config = cfg / "config.txt"
    original = config.read_bytes()

    st = set_state(cfg, BYPASS)
    assert st.state == BYPASS and st.stem == "my_room"
    lines = config.read_bytes().split(b"\r\n")
    assert lines == [b"# my notes", b"Include: my_room\\my_room_bypass.txt", b"Preamp: -1 dB", b""]
    # The bypass file holds a level and no filter, for the same device, and hands every device back.
    body = [ln for ln in st.bypass_file.read_text(encoding="ascii").splitlines() if not ln.startswith("#")]
    assert body == ["Device: RR2160 MkII Speakers", "Channel: all", f"Preamp: {st.bypass_db:.1f} dB", "Device: all"]
    assert b"\r\n" in st.bypass_file.read_bytes()

    st = set_state(cfg, OFF)
    assert st.state == OFF and config.read_bytes().split(b"\r\n")[1] == b"# Include: my_room\\my_room.txt"
    assert st.other_active == 1 and st.device == "RR2160 MkII Speakers"  # still known while it is off

    st = set_state(cfg, ON)
    assert st.state == ON and config.read_bytes() == original  # back to exactly what it was
    # Asking for the state it is already in writes nothing.
    stamp = config.stat().st_mtime_ns
    assert set_state(cfg, ON).state == ON and config.stat().st_mtime_ns == stamp
    # From off straight to bypass, and round again.
    set_state(cfg, OFF)
    assert set_state(cfg, BYPASS).state == BYPASS and set_state(cfg, ON).state == ON
    assert config.read_bytes() == original
    with pytest.raises(ValueError):
        set_state(cfg, "louder")


def test_bypass_follows_the_correction_now_in_the_folder(tmp_path):
    cfg, _, _ = installed(tmp_path, device="")
    first = set_state(cfg, BYPASS)
    assert "Device:" not in first.bypass_file.read_text(encoding="ascii")
    set_state(cfg, ON)
    # A different pair is exported over the old one: it mostly cuts, so it needs little headroom
    # and makes the sound quieter. The bypass file is written again to match it.
    hump = design_correction(*response(1000.0, 0.3), BAND, label="Left")
    export_apo(hump, hump, cfg, "my room", device="", rates=(44100,))
    st = set_state(cfg, BYPASS)
    assert -1.0 <= st.headroom_db <= 0.0 and st.headroom_db != first.headroom_db
    assert st.loudness_db < 0 and st.bypass_db < st.headroom_db
    assert f"Preamp: {st.bypass_db:.1f} dB" in bypass_text(st)
    assert f"Preamp: {st.bypass_db:.1f} dB" in st.bypass_file.read_text(encoding="ascii")
    assert f"Preamp: {first.bypass_db:.1f} dB" not in st.bypass_file.read_text(encoding="ascii")


def test_what_is_not_a_speakercal_correction_is_left_alone(tmp_path):
    cfg = tmp_path / "config"
    cfg.mkdir()
    assert read_state(None).state == ABSENT and "not installed" in read_state(None).problem
    assert read_state(cfg).state == ABSENT  # no config.txt
    (cfg / "example.txt").write_text("Filter 1: ON PK Fc 20 Hz Gain 4 dB Q 1\n")
    (cfg / "config.txt").write_text("Preamp: -6 dB\nInclude: example.txt\nInclude: missing.txt\n")
    st = read_state(cfg)
    assert st.state == ABSENT and "speakercal" in st.problem
    before = (cfg / "config.txt").read_bytes()
    with pytest.raises(ValueError):
        set_state(cfg, BYPASS)
    assert (cfg / "config.txt").read_bytes() == before


def test_an_active_line_wins_over_a_commented_one_and_other_text_survives(tmp_path):
    cfg, _, _ = installed(tmp_path, before="# Include: my_room\\my_room.txt\n   ", after="# caf\xe9\n")
    config = cfg / "config.txt"
    assert config.read_bytes().endswith(b"# caf\xe9\n")  # a byte that is not valid UTF-8
    st = read_state(cfg)
    assert st.state == ON and st.line_no == 1  # the commented copy on line 0 is not the switch
    set_state(cfg, OFF)
    lines = config.read_bytes().splitlines(keepends=True)
    # Indentation and each line's own line end are kept.
    assert lines == [b"# Include: my_room\\my_room.txt\n", b"   # Include: my_room\\my_room.txt\r\n", b"# caf\xe9\n"]
    # With both copies commented the first is the one switched back on: one active line either way.
    assert set_state(cfg, ON).state == ON
    lines = config.read_bytes().splitlines(keepends=True)
    assert lines == [b"Include: my_room\\my_room.txt\n", b"   # Include: my_room\\my_room.txt\r\n", b"# caf\xe9\n"]


def test_a_file_held_open_for_a_moment_is_tried_again(tmp_path, monkeypatch):
    """Equalizer APO holds its files open while it reads them; a click in that moment must still switch."""
    from pathlib import Path

    from speakercal import apo_live

    cfg, _, _ = installed(tmp_path)
    real, refused = Path.write_bytes, []

    def busy(self, data):
        if len(refused) < 5:
            refused.append(self.name)
            raise PermissionError(13, "Permission denied")
        return real(self, data)

    monkeypatch.setattr(Path, "write_bytes", busy)
    assert set_state(cfg, BYPASS).state == BYPASS and len(refused) == 5
    # Held for good, it gives up in the end and says why, with the file as it was.
    before = (cfg / "config.txt").read_bytes()
    refused.clear()
    monkeypatch.setattr(Path, "write_bytes", lambda self, data: (_ for _ in ()).throw(PermissionError(13, "Permission denied")))
    with pytest.raises(PermissionError):
        apo_live.write_patiently(cfg / "config.txt", b"x", patience_s=0.1)
    assert (cfg / "config.txt").read_bytes() == before


def test_loudness_change_of_a_file_without_curves_is_zero():
    assert average_loudness_change_db("Preamp: -6 dB\nConvolution: x.wav\n") == 0.0


def test_a_correction_for_each_of_two_devices_is_switched_on_its_own(tmp_path):
    """A receiver and a Bluetooth speaker each have their own correction, kept apart by their Device lines."""
    cfg, left, right = installed(tmp_path, after="")
    jbl = export_apo(right, left, cfg, "JBL seat", device="JBL PartyBox Club 120 Speakers", rates=(48000,))
    config = cfg / "config.txt"
    config.write_bytes(config.read_bytes() + (jbl["include"] + "\r\n").encode("ascii"))
    original = config.read_bytes()
    both = read_all(cfg)
    assert [(s.stem, s.state) for s in both] == [("my_room", ON), ("JBL_seat", ON)]
    assert [s.other_active for s in both] == [0, 0]  # neither acts on the other's device

    # Switching one leaves the other's line alone, in every state.
    for state in (BYPASS, OFF, ON):
        assert set_state(cfg, state, "JBL_seat").state == state
        assert [(s.stem, s.state) for s in read_all(cfg)] == [("my_room", ON), ("JBL_seat", state)]
    assert config.read_bytes() == original
    st = set_state(cfg, BYPASS, "JBL_seat")
    assert "Device: JBL PartyBox Club 120 Speakers" in st.bypass_file.read_text(encoding="ascii")
    set_state(cfg, OFF, "JBL_seat")
    assert read_state(cfg, "JBL_seat").state == OFF  # asked for by name it is still the one that comes back
    assert read_state(cfg).stem == "my_room" and read_state(cfg, "gone").state == ABSENT
    with pytest.raises(ValueError, match="does not include gone"):
        set_state(cfg, ON, "gone")

    # The one for a playback device, by the name Windows gives it.
    every = read_all(cfg)
    assert for_device(every, "Speakers (JBL PartyBox Club 120)").stem == "JBL_seat"
    assert for_device(every, "Speakers (2- RR2160 MkII)").stem == "my_room"
    assert for_device(every, "Speakers (Realtek(R) Audio)") is None and for_device(every, "") is None

    # Two that can act on the same device do stack, and each says that something else is acting.
    export_apo(left, right, cfg, "JBL seat", device="", rates=(48000,))
    config.write_bytes(original)
    assert [s.other_active for s in read_all(cfg)] == [1, 1]
    assert for_device(read_all(cfg), "Speakers (Realtek(R) Audio)").stem == "JBL_seat"  # no Device line: every device


JBL = "JBL PartyBox Club 120 Speakers"


def two_devices(tmp_path):
    """A receiver's correction and a Bluetooth speaker's in use, and two more for the latter in the folder."""
    cfg, left, right = installed(tmp_path, after="Preamp: 0 dB\r\n")
    for name in ("JBL far", "JBL close", "JBL long"):
        info = export_apo(left, right, cfg, name, device=JBL, rates=(48000,))
        if name == "JBL far":
            config = cfg / "config.txt"
            config.write_bytes(config.read_bytes() + (info["include"] + "\r\n").encode("ascii"))
    (cfg / "somebody_elses").mkdir()
    (cfg / "somebody_elses" / "somebody_elses.txt").write_text("Preamp: -3 dB\n")
    return cfg, left, right


def test_another_correction_from_the_folder_takes_the_place_of_the_one_in_use(tmp_path):
    cfg, left, right = two_devices(tmp_path)
    config = cfg / "config.txt"
    original = config.read_bytes()
    names = ["my_room", "JBL_close", "JBL_far", "JBL_long"]
    assert [(s.stem, s.state) for s in available(cfg)] == list(zip(names, (ON, ABSENT, ON, ABSENT)))
    # One in use already is left alone, and nothing is written.
    st, replaced = use(cfg, "my_room")
    assert st.stem == "my_room" and replaced == [] and config.read_bytes() == original

    # The new one takes the line and the state; the other device's line and the rest stay.
    for state in (ON, BYPASS, OFF):
        set_state(cfg, state, "JBL_far")
        st, replaced = use(cfg, "JBL_close")
        assert (st.stem, st.state, replaced) == ("JBL_close", state, ["JBL_far"]) and st.main_file.is_file()
        assert st.bypass_file.is_file() == (state != ON)
        assert [(s.stem, s.state) for s in read_all(cfg)] == [("my_room", ON), ("JBL_close", state)]
        assert [s.stem for s in available(cfg)] == names  # the list keeps its order
        assert use(cfg, "JBL_far")[1] == ["JBL_close"]
        set_state(cfg, ON, "JBL_far")
        assert config.read_bytes() == original
    for bad in ("gone", "somebody_elses"):
        with pytest.raises(ValueError, match="no correction called"):
            use(cfg, bad)
    assert config.read_bytes() == original


def test_two_corrections_never_end_up_acting_on_one_device(tmp_path):
    cfg, left, right = two_devices(tmp_path)
    config = cfg / "config.txt"
    # A commented line of another one for the speaker: choosing it takes the active one out.
    config.write_bytes(config.read_bytes() + b"# Include: JBL_long\\JBL_long.txt")  # and no line end after it
    st, replaced = use(cfg, "JBL_long")
    assert st.state == ON and replaced == ["JBL_far"] and st.other_active == 1  # the Preamp line only
    assert [s.stem for s in read_all(cfg) if s.state != OFF] == ["my_room", "JBL_long"]
    # One for every device acts along with both, so it replaces the first and switches the other off.
    export_apo(left, right, cfg, "everywhere", device="", rates=(48000,))
    st, replaced = use(cfg, "everywhere")
    assert st.state == ON and sorted(replaced) == ["JBL_long", "my_room"]
    assert [s.stem for s in read_all(cfg) if s.state != OFF] == ["everywhere"]


def test_one_for_a_device_without_a_line_gets_one(tmp_path):
    cfg, _, _ = two_devices(tmp_path)
    config = cfg / "config.txt"
    config.write_bytes(b"# nothing yet")
    assert read_state(cfg).state == ABSENT and len(available(cfg)) == 4
    st, replaced = use(cfg, "JBL_close")
    assert st.state == ON and replaced == []
    assert config.read_bytes() == b"# nothing yet\r\nInclude: JBL_close\\JBL_close.txt\r\n"
    assert available(None) == [] and available(tmp_path / "nowhere") == []


def test_the_window_lists_every_correction_and_changes_to_the_chosen_one(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6 import QtWidgets

    from speakercal.apo_live_ui import LiveCorrectionWindow

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    cfg, _, _ = two_devices(tmp_path)
    config = cfg / "config.txt"
    w = LiveCorrectionWindow(None, cfg, output_name="Speakers (JBL PartyBox Club 120)")
    box = w.val["name"]
    assert [box.itemText(i) for i in range(box.count())] == ["my_room", "JBL_close", "JBL_far", "JBL_long"]
    assert box.currentText() == "JBL_far" and box.isEnabled()

    def choose(name):
        box.setCurrentIndex(box.findText(name))
        box.activated.emit(box.currentIndex())

    config.write_bytes(config.read_bytes().replace(b"Preamp: 0 dB\r\n", b""))
    choose("JBL_long")
    assert box.currentText() == "JBL_long" and "took the place of JBL_far" in w.lbl_status.text()
    assert [s.stem for s in read_all(cfg)] == ["my_room", "JBL_long"]
    w.toggle()
    assert read_state(cfg, "JBL_long").state == BYPASS
    choose("JBL_close")  # compared in the same state
    assert w.state.state == BYPASS and w.btn.text() == "BYPASSED"
    before = config.read_bytes()
    choose("my_room")  # the other device's: shown, nothing changed
    assert w.state.stem == "my_room" and config.read_bytes() == before
    w.refresh()
    assert box.currentText() == "my_room"
    # With none in use there is still a list to choose from.
    config.write_bytes(b"")
    w.refresh()
    assert w.state.state == ABSENT and box.currentIndex() == -1 and box.isEnabled() and "Choose one" in w.lbl_status.text()
    choose("JBL_far")
    assert w.state.state == ON and read_state(cfg).stem == "JBL_far"
    w.deleteLater()
    assert app is not None


def test_an_installed_timing_correction_keeps_its_delay_in_the_bypass(tmp_path):
    # speakercal no longer makes these, but one exported in December 2026 may still be installed.
    cfg, _, _ = installed(tmp_path)
    main = cfg / "my_room" / "my_room.txt"
    first, rest = main.read_bytes().split(b"\r\n", 1)
    main.write_bytes(first + b"\r\n# It corrects timing as well as level, and delays the sound by 20 ms\r\n" + rest)
    st = read_state(cfg)
    assert st.delay_ms == 20.0 and "Delay: 20 ms" in bypass_text(st)
