"""Which job comes next, and each result in one line."""
import pytest

from speakercal import guided, journey
from speakercal.guided import FAIL, PASS, WARN
from speakercal.setup_state import Item

GOOD = [Item("out", "Plays through", "RR2160", PASS, "ready", ""), Item("mic", "Microphone", "UMIK-1", PASS, "calibrated", "")]
BAD = [GOOD[0], Item("mic", "Microphone", "laptop microphone", FAIL, "not for measuring", "")]
SKIPPED = {"skipped": True}


@pytest.fixture
def s(tmp_path):
    return guided.Session.new(tmp_path, guided.Settings())


def put(s, key, status=PASS, lines=None, data=None):
    s.record(key, guided.Outcome(lines or [(status, "A line.")], data or {}))


def test_the_jobs_in_order(s):
    assert journey.next_job(s, BAD, {}) == "setup" and journey.next_job(s, GOOD, {}) == "place"
    assert journey.next_job(s, GOOD, SKIPPED) == "measure" and journey.next_of(s, journey.MEASURE) == "clock"
    put(s, "setup")
    put(s, "clock")
    for key in ("close_left", "close_right"):
        s.skip(key)
    assert journey.next_of(s, journey.MEASURE) == "spot_1"
    for k in range(5):
        put(s, f"spot_{k + 1}", data={"Left": {}, "Right": {}})
    assert journey.next_job(s, GOOD, SKIPPED) == "correct"
    put(s, "correct")
    assert journey.next_job(s, GOOD, SKIPPED) == "correct"  # still to be checked
    put(s, "verify", data={v: {"before": 3.0, "after": 1.5} for v in guided.SIDES})
    assert journey.next_job(s, GOOD, SKIPPED) == "listen"
    rows = {r.key: r for r in journey.rows(s, GOOD, SKIPPED, "off")}
    assert [rows[k].state for k in ("setup", "place", "measure", "correct", "listen")] == ["done"] * 4 + ["now"]
    assert "left 3.0 to 1.5 dB" in rows["correct"].text and "5 of 5 places" in rows["measure"].text


def test_a_problem_is_said_first(s):
    row = journey.rows(s, BAD, {}, "")[0]
    assert row.state == "problem" and row.text == "laptop microphone is not for measuring"


def test_verdicts(s):
    assert journey.verdict(s, "clock") is None
    put(s, "setup")
    put(s, "clock", WARN, [(PASS, "Fine."), (WARN, "One sample lost."), (WARN, "Noisy."), (WARN, "Third.")])
    v = journey.verdict(s, "clock")
    assert v.headline == "Usable, with a remark" and v.reason == "One sample lost  ·  Noisy" and v.more == 2
    put(s, "verify", data={"Left": {"before": 2.0, "after": 2.1}, "Right": {"before": 3.0, "after": 1.0}})
    assert journey.verdict(s, "verify").headline == "A correction does not help here"


def test_where_the_speakers_were_put():
    placed = {"speakers": {"Left": {"first": 7.4, "best": 5.1}, "Right": {"first": 4.0, "best": 4.0}}}
    assert journey.placed_text(placed) == "bass unevenness left 5.1 dB, was 7.4; right 4.0 dB" and journey.placed_text(SKIPPED) == "skipped"
