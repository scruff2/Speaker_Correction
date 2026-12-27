"""Two guided sessions compared: did the absorbing panels help, and is the change more than chance?

The sweeps at the places around the seat are compared place by place and
speaker by speaker: up to ten pairs. A microphone never goes back to quite the
same spot, so each pair differs a little even when the room has not changed.
How much the pairs disagree with each other shows how large that part is. A
change is called clear only when it is larger than chance would make it in 99
of 100 repeats. In simulated rooms where nothing had changed, 2 of 343 figures
were called clear.

Only what does not depend on the volume control is compared: how strong the
reflections are against the direct sound, and how long the sound takes to die
away.
"""
from __future__ import annotations

import html
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import t as student

from .correct import log_grid
from .guided import SIDES, Session, _floats

LEAST_PLACES = 3
SURE = 0.99
OCTAVES = (63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0)
SAME_PLACE_CM = 1.0


@dataclass
class Change:
    """One figure in both sessions, over the pairs."""

    what: str
    unit: str
    before: float
    after: float
    change: float  # after against before: dB, or % for a time
    within: float  # how far off that may be, same unit
    pairs: int

    @property
    def clear(self) -> bool:
        return abs(self.change) > self.within

    @property
    def verdict(self) -> str:
        return ("lower" if self.change < 0 else "higher") if self.clear else "no clear change"


def _pairs(a: Session, b: Session, key: str):
    """`key` of every sweep both sessions have, as two arrays with one row a pair."""
    both = [k for k in a.spots() if k in b.spots()]
    rows = [(a.data(k)[side], b.data(k)[side]) for k in both for side in SIDES]
    return tuple(np.array([_floats(np.atleast_1d(r[i][key])) for r in rows]) for i in (0, 1))


def _judge(what: str, unit: str, x: np.ndarray, y: np.ndarray, ratio: bool) -> Change | None:
    """`x` before and `y` after, one value a pair. A ratio is judged in logarithms and told in percent."""
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(np.count_nonzero(ok))
    if n < 2 * LEAST_PLACES:
        return None
    x, y = x[ok], y[ok]
    d = np.log(y / x) if ratio else y - x
    mean, within = float(np.mean(d)), float(student.ppf(0.5 + SURE / 2.0, n - 1) * np.std(d, ddof=1) / np.sqrt(n))
    if ratio:
        change = 100.0 * float(np.expm1(mean))
        within = abs(change) * within / abs(mean) if abs(mean) > 1e-9 else 100.0 * within  # so that "clear" means the same in percent as in logarithms
        return Change(what, unit, float(np.exp(np.mean(np.log(x)))), float(np.exp(np.mean(np.log(y)))), change, float(within), n)
    return Change(what, unit, float(np.mean(x)), float(np.mean(y)), mean, within, n)


def why_not(a: Session, b: Session) -> str:
    """Why these two cannot be compared, or an empty string."""
    if a.folder == b.folder:
        return "Choose another session: this is the same one."
    if a.simulated != b.simulated:
        return "One of the two is simulated."
    both = [k for k in a.spots() if k in b.spots()]
    if len(both) < LEAST_PLACES:
        return f"Both sessions need the same {LEAST_PLACES} places at the seat or more. They share {len(both)}."
    if any(np.linalg.norm(np.subtract(a.places[int(k[5:]) - 1], b.places[int(k[5:]) - 1])) > SAME_PLACE_CM for k in both):
        return "The microphone's places were not the same in the two sessions."
    return ""


def warnings(a: Session, b: Session) -> list[str]:
    """What else changed between the two, besides the room."""
    out = []
    for key, name in (("out", "The output device"), ("in", "The microphone"), ("exclusive", "WASAPI exclusive")):
        if a.equipment.get(key) != b.equipment.get(key):
            out.append(f"{name} was not the same in the two sessions.")
    if a.settings.sweep != b.settings.sweep:
        out.append("The sweep's settings were not the same in the two sessions.")
    moved = [k for k in ("forward", "left", "right", "low", "high", "ear") if abs(getattr(a.room, k) - getattr(b.room, k)) > 3.0]
    if moved and a.usable("walls") and b.usable("walls"):
        out.append("The tape measure's figures differ: if the speakers or the seat moved, that changes the reflections too.")
    return out


def order(a: Session, b: Session) -> tuple[Session, Session]:
    """The earlier one first."""
    return (a, b) if a.folder.name <= b.folder.name else (b, a)


def compare(a: Session, b: Session) -> list[Change]:
    """`a` before, `b` after. The reflections first, then the decay by octave."""
    if why := why_not(a, b):
        raise ValueError(why)
    x, y = _pairs(a, b, "early_db")
    out = [_judge("Reflections in the first 20 ms, against the direct sound, 1 to 8 kHz", "dB", x[:, 0], y[:, 0], False)]
    f = _floats(a.data(a.spots()[0])["Left"]["t_f"])
    tx, ty = _pairs(a, b, "t20")
    if tx.shape == ty.shape:
        for c in OCTAVES:
            sel = np.abs(np.log2(f / c)) < 0.45
            if not np.any(sel):
                continue
            # A band counts in a pair only where both sessions have it.
            both = np.isfinite(tx[:, sel]) & np.isfinite(ty[:, sel])
            n = np.count_nonzero(both, axis=1)
            u, v = (np.exp(np.where(both, np.log(np.where(both, t[:, sel], 1.0)), 0.0).sum(axis=1) / np.maximum(n, 1)) for t in (tx, ty))
            out.append(_judge(f"Decay time, {c:.0f} Hz" if c < 1000 else f"Decay time, {c / 1000:.0f} kHz", "s",
                              np.where(n > 0, u, np.nan), np.where(n > 0, v, np.nan), True))
    return [c for c in out if c is not None]


def in_words(changes: list[Change]) -> list[str]:
    """The result in a sentence or three."""
    out, first = [], changes[0]
    if first.unit == "dB":
        out.append(f"The reflections in the first 20 ms are {abs(first.change):.1f} dB {'weaker' if first.change < 0 else 'stronger'}, give or take {first.within:.1f} dB."
                   if first.clear else f"The reflections in the first 20 ms did not clearly change: {first.change:+.1f} dB, give or take {first.within:.1f} dB.")
    decay = [c for c in changes if c.unit == "s"]

    def names(cs):
        return "in every octave measured" if len(cs) == len(decay) > 2 else "at " + ", ".join(c.what.split(", ")[1] for c in cs)

    down, up = [c for c in decay if c.clear and c.change < 0], [c for c in decay if c.clear and c.change > 0]
    if down:
        out.append(f"The sound dies away faster {names(down)}: by {min(-c.change for c in down):.0f} to {max(-c.change for c in down):.0f} %."
                   if len(down) > 1 else f"The sound dies away faster {names(down)}: by {-down[0].change:.0f} %.")
    if up:
        out.append(f"It dies away more slowly {names(up)}.")
    rest = [c for c in decay if not c.clear]
    if rest:
        out.append(f"No clear change in the decay {names(rest)}.")
    return out


def _average(s: Session, keys, side: str) -> np.ndarray:
    """The response of the places averaged in power, dB."""
    v = np.array([_floats(s.data(k)[side]["curve"]) for k in keys])
    return 10.0 * np.log10(np.mean(10.0 ** (v / 10.0), axis=0))


def build(a: Session, b: Session) -> str:
    """The comparison as one HTML page. `a` before, `b` after."""
    from . import report

    changes, both = compare(a, b), [k for k in a.spots() if k in b.spots()]
    out = [f"<h1>The room, before and after</h1><p class='sub'>Guided sessions of {html.escape(a.created)} and {html.escape(b.created)}</p>"]
    if a.simulated:
        out.append("<p class='sim'><b>Simulated.</b> These figures come from a simulated room and simulated speakers, not from yours.</p>")
    out.append("<ul>" + "".join(f"<li>{html.escape(v)}</li>" for v in in_words(changes)) + "</ul>")
    out += [f"<p class='warn'>! {html.escape(v)}</p>" for v in warnings(a, b)]
    out.append(report._table(("Measured", "before", "after", "change", "give or take", "verdict"), [
        (c.what, f"{c.before:.1f} dB" if c.unit == "dB" else f"{c.before:.2f} s", f"{c.after:.1f} dB" if c.unit == "dB" else f"{c.after:.2f} s",
         f"{c.change:+.1f} dB" if c.unit == "dB" else f"{c.change:+.0f} %", f"{c.within:.1f} dB" if c.unit == "dB" else f"{c.within:.0f} %", c.verdict) for c in changes]))
    out.append(f"<p class='sub'>{len(both)} places, both speakers. &ldquo;Give or take&rdquo; comes from how much the places disagree with each other, and covers 99 repeats in 100. "
               "Lower is what panels are for, but it is not better without limit: a room can be made too dead.</p>")

    (f, ta), (_, tb) = report.decay_at_seat(a, both), report.decay_at_seat(b, both)
    if len(ta) == len(tb) and np.any(np.isfinite(ta)) and np.any(np.isfinite(tb)):
        top = max(0.8, float(np.ceil(np.nanmax(np.concatenate([ta, tb])) * 5 + 0.5) / 5))
        out.append("<h2>Decay time</h2><p>T20, the time for 60 dB, in third octaves: the middle of all places and both speakers.</p>")
        out.append(report._chart(f, [("before", "--s2", ta), ("after", "--s1", tb)], 0, top, 0.2, "s", "decay time (s)", 30, 14000, digits=2))
        ok = np.isfinite(ta) | np.isfinite(tb)
        show = lambda v: f"{v:.2f}" if np.isfinite(v) else None  # noqa: E731
        out.append("<details><summary>As a table</summary>" + report._table(("Hz", "before, s", "after, s"), [(f"{h:.0f}", show(u), show(v)) for h, u, v in zip(f[ok], ta[ok], tb[ok])]) + "</details>")

    wa, wb = ({v["name"]: v for v in s.data("walls").get("surfaces", [])} for s in (a, b))
    if wa or wb:
        def level(w, name, side):
            r = w.get(name, {}).get("sides", {}).get(side)
            return f"{r['level_db']:.0f} dB" if r else "not found"

        rows = [(name[0].upper() + name[1:], side.lower(), level(wa, name, side), level(wb, name, side)) for name in dict.fromkeys([*wa, *wb]) for side in SIDES
                if any(side in w.get(name, {}).get("sides", {}) for w in (wa, wb))]
        out.append("<h2>Surface by surface</h2><p>Each reflection against the direct sound. &ldquo;Not found&rdquo; after panels can mean that it is gone, or only that "
                   "it no longer stands out. The figures at the top are the safer guide.</p>")
        out.append(report._table(("Surface", "speaker", "before", "after"), rows))

    out.append("<h2>Tone at the seat</h2><p>The average of the places, without any correction, smoothed over 1/6 octave. If this changed, make the corrections again.</p>")
    for side in SIDES:
        out.append(f"<h3>{side} speaker</h3>" + report._chart(log_grid(), [("before", "--s2", _average(a, both, side)), ("after", "--s1", _average(b, both, side))],
                                                              -20, 15, 5, "dB", "level (dB)", 30, 18000, b.settings.band))
    out.append(f"<p class='sub'>From {html.escape(str(a.file))} and {html.escape(str(b.file))}.</p>")
    return report.page("The room, before and after", out)


def write(a: Session, b: Session) -> Path:
    path = b.folder / f"compared_with_{a.folder.name}.html"
    path.write_text(build(a, b), encoding="utf-8")
    return path
