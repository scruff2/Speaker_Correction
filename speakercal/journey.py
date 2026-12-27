"""Where a pair of speakers has got to: which job comes next, and each result in one line.

The jobs are Set up, Place, Measure, Correct and Listen. Measure and Correct
are the steps of a guided session (`guided.Session`), which keeps their
results. This only reads it, and holds no results of its own.
"""
from __future__ import annotations

from dataclasses import dataclass

from .guided import FAIL, N_SPOTS, NOTE, PASS, RANK, SIDES, WARN, Session
from .setup_state import Item, ready

MEASURE = ("clock", "close_left", "close_right", *(f"spot_{k + 1}" for k in range(N_SPOTS)))
CORRECT = ("correct", "verify", "walls")
SHORT = {"clock": "Clock", "close_left": "Distortion L", "close_right": "Distortion R", "correct": "Corrections", "verify": "Before and after",
         "walls": "Reflections", **{f"spot_{k + 1}": f"Place {k + 1}" for k in range(N_SPOTS)}}
TODO, NOW, DONE, PROBLEM = "todo", "now", "done", "problem"


# ------------------------------------------------------------------- the result
@dataclass(frozen=True)
class Verdict:
    status: str  # guided's pass, warn, fail or old
    headline: str
    reason: str
    more: int  # lines not told in the reason


HEADLINES = {"setup": ("Ready to measure", "Ready, with a remark", "Not ready to measure"),
             "clock": ("Clocks and audio are fine", "Usable, with a remark", "Not usable"),
             "close": ("Distortion measured", "Measured, with a remark", "Not usable"),
             "spot": ("Good measurement", "Usable measurement", "Not usable: measure this place again"),
             "correct": ("Corrections made", "Corrections made, with a remark", "No corrections"),
             "verify": ("The corrections help", "Measured, with a remark", "Not usable"),
             "walls": ("Reflections found", "Look at the remarks", "Not usable")}


def verdict(s: Session, key: str) -> Verdict | None:
    """A step's result in a headline and at most two reasons. None if it has none."""
    r = s.results.get(key)
    if r is None or r["status"] not in RANK:
        return None
    worst, lines = r["status"], r["lines"]
    headline = HEADLINES[key.split("_")[0]][RANK[worst]]
    if key == "verify" and any(r["data"].get(side) and not helps(r["data"][side]) for side in SIDES):
        headline = "A correction does not help here"
    about = [text for kind, text in lines if kind == worst] or [text for _, text in lines]
    if key == "setup" and worst == PASS:
        about = []
    reason = "  ·  ".join(text.rstrip(".") for text in about[:2])
    if s.status(key) == "old":
        return Verdict("old", "Out of date", "Something this rests on was measured again. Do it again.", len(lines))
    return Verdict(worst, headline, reason, len(lines) - min(2, len(about)))


def helps(side: dict) -> bool:
    return side["after"] < side["before"] - 0.2


# --------------------------------------------------------------------- what next
def next_of(s: Session, keys) -> str:
    """The first of these steps still to be done, or an empty string. A skipped one counts as done."""
    return next((k for k in keys if s.status(k) in ("", FAIL, "old")), "")


def next_job(s: Session, items: list[Item], placed: dict) -> str:
    if not s.simulated and not ready(items):
        return "setup"
    measured = bool(s.spots())
    if not placed and not measured:
        return "place"
    if s.status("correct") not in (PASS, WARN) and next_of(s, MEASURE):
        return "measure"
    return "correct" if next_of(s, ("correct", "verify")) else "listen"


@dataclass(frozen=True)
class Row:
    key: str
    title: str
    state: str
    text: str


def placed_text(placed: dict) -> str:
    best = [f"{side.lower()} {v['best']:.1f} dB" + (f", was {v['first']:.1f}" if v["first"] > v["best"] + 0.05 else "")
            for side, v in placed.get("speakers", {}).items()]
    return "bass unevenness " + "; ".join(best) if best else "skipped"


def rows(s: Session, items: list[Item], placed: dict, listening: str, installed: bool = False) -> list[Row]:
    """The five jobs as Home shows them. `installed`: this session's correction is the one in use."""
    job = next_job(s, items, placed)

    def row(key, title, done, text, problem=False):
        return Row(key, title, PROBLEM if problem else DONE if done else NOW if key == job else TODO, text)

    bad = [i for i in items if i.status == FAIL or (i.key == "out" and i.status == WARN)]
    volume = next((i for i in items if i.key == "volume"), None)
    if s.simulated:
        setup = row("setup", "Set up", True, "simulated: nothing to connect")
    else:
        text = "; ".join(f"{i.value} is {i.short}" if i.value != "none" else f"{i.title.lower()}: none" for i in bad) if bad else ", ".join(i.value for i in items if i.key in ("out", "mic"))
        if not bad and volume is not None and volume.status != PASS:
            text += f"; volume {volume.short}"
        setup = row("setup", "Set up", not bad, text, bool(bad))
    done = [k for k in MEASURE if s.usable(k)]
    spots = len(s.spots())
    parts = [f"{spots} of {N_SPOTS} places"] if spots else []
    parts += [f"distortion of {' and '.join(sides)}"] if (sides := [v.lower() for v in SIDES if s.usable(f"close_{v.lower()}")]) else []
    left = next_of(s, MEASURE)
    measured = ", ".join(parts) or ("clock checked" if done else "nothing yet")
    corrected = "needs at least 2 places at the seat" if s.why_not("correct") else "ready to be made"
    if s.status("correct") == "old":
        corrected = "out of date: places were measured again"
    elif s.usable("correct"):
        d = s.data("verify")
        corrected = "; ".join(f"{side.lower()} {d[side]['before']:.1f} to {d[side]['after']:.1f} dB" for side in SIDES) + " unevenness, measured" if d else "made, not checked yet"
    return [setup, row("place", "Place", bool(placed), placed_text(placed) if placed else "where the speakers stand best"),
            row("measure", "Measure", not left or s.usable("correct"), measured),
            row("correct", "Correct", s.usable("correct") and s.usable("verify"), corrected),
            row("listen", "Listen", installed, listening)]


def details(s: Session, key: str) -> list:
    """Every line of a step's result, and when it was made."""
    r = s.results.get(key)
    return [] if r is None else [*map(tuple, r["lines"]), *([(NOTE, f"Measured {r['when']}")] if r.get("when") else [])]
