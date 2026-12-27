"""What the strip and the Set up page say about what is connected."""
from datetime import datetime

import pytest

from speakercal import setup_state as st
from speakercal.guided import FAIL, PASS, WARN

NOW = datetime(2027, 1, 5, 20, 0)
OUT, MIC = "Speakers (RR2160 USB Audio)", "Microphone (UMIK-1)"
WAS = {"out": OUT, "in": MIC}


def judged(out=OUT, mic=MIC, cal="90 degrees", exclusive=True, was=WAS, **more):
    return {i.key: i for i in st.judge(out, mic, cal, exclusive, was, now=NOW, **more)}


def test_names_are_the_same_on_another_usb_port():
    assert st.nice("Microphone (2- UMIK-1)") == "UMIK-1" and st.nice("Microphone Array (2- Intel Smart Sound)") == "laptop microphone"
    assert st.find("Microphone (UMIK-1)", ["Line in", "Microphone (3- UMIK-1)"]) == 1
    assert st.find("Microphone (UMIK-1)", ["Line in"]) is None


def test_a_missing_device_is_never_replaced():
    names = ["Speakers (Realtek(R) Audio)", OUT]
    assert st.choose(names, OUT) == 1
    assert st.choose(names[:1], OUT, wants=("realtek",), default=names[0]) == -1
    assert st.choose(names, "", default=OUT) == 1  # the first time: Windows' own choice
    assert st.choose(["Array", MIC], "", ("umik", "fifine")) == 1
    assert st.choose([], "") == -1


def test_all_in_order():
    items = judged(volume={"when": "2027-01-05 19:12", "out": OUT, "kind": "good", "loud": "74 dB(A)", "text": ""})
    assert all(i.status == PASS for i in items.values()) and items["volume"].short == "set 19:12" and st.ready(list(items.values()))


@pytest.mark.parametrize("change, key, status, words", [
    ({"out": ""}, "out", FAIL, "RR2160 USB Audio is not connected"),
    ({"out": "Speakers (2- Realtek(R) Audio)"}, "out", WARN, "laptop's own sound output"),
    ({"mic": ""}, "mic", FAIL, "UMIK-1 is not connected"),
    ({"mic": "Microphone Array (Intel Smart Sound)"}, "mic", FAIL, "laptop's own microphone"),
    ({"mic": "Microphone (fifine)"}, "mic", FAIL, "not the UMIK-1"),
    ({"muted": True}, "mic", FAIL, "muted"),
])
def test_what_has_to_be_put_right(change, key, status, words):
    items = judged(**change)
    assert items[key].status == status and words in items[key].text and not st.ready(list(items.values()))


def test_what_is_only_pointed_out():
    items = judged(cal="", exclusive=False)
    assert [items[k].status for k in ("mic", "volume", "mode")] == [WARN] * 3 and st.ready(list(items.values()))


@pytest.mark.parametrize("v", [None, {"when": "2027-01-04 19:12", "out": OUT, "kind": "good"}, {"when": "2027-01-05 19:12", "out": "Other", "kind": "good"}])
def test_the_volume_counts_for_the_same_day_and_speakers(v):
    assert judged(volume=v)["volume"].short == "not set today"
