"""The curves of one step of a guided session, ready to be drawn: used by the session's window and by the Measure and Correct pages."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore

from .correct import log_grid
from .guided import SIDES, _floats
from .ui_common import CH1, CH2, DIM

SIDE_COLOUR = {"Left": CH1, "Right": CH2}


@dataclass
class Curve:
    f: np.ndarray
    values: np.ndarray
    colour: str
    name: str = ""
    width: int = 2
    dash: bool = False


@dataclass
class StepCurves:
    curves: list = field(default_factory=list)
    what: str = "level (dB)"
    y: tuple = (-20, 15)
    x: tuple = (30.0, 18000.0)

    def key(self) -> str:
        """The colours' meaning, as rich text."""
        return " &nbsp; ".join(f"<span style='color:{c.colour}'>{c.name}</span>" for c in self.curves if c.name)


def curves_of(key: str, d: dict, others: list | None = None) -> StepCurves:
    """`d`: the step's data. `others`: the data of the other places at the seat, drawn faintly behind this one's."""
    out = StepCurves()

    def add(f, values, colour, name="", width=2, dash=False):
        out.curves.append(Curve(np.asarray(f, dtype=np.float64), _floats(values), colour, name, width, dash))

    if key.startswith("close_") and d.get("hd"):
        out.what, out.y, out.x = "relative to the tone (dB)", (-80, 0), (33.0, 1100.0)
        for n, colour, name in (("2", CH2, "2nd harmonic"), ("3", CH1, "3rd harmonic")):
            add(d["f"], d["hd"][n][-1], colour, name)
            if d["after"]:
                add(d["f"], d["after"][n], colour, f"{name}, corrected (dashed)", dash=True)
        add(d["f"], d["noise"], DIM, "noise", 1)
    elif key.startswith("spot_"):
        for k, o in enumerate(others or []):
            for side in SIDES:
                if side in o:
                    add(log_grid(), o[side]["curve"], "#46505a", "other places" if k == 0 and side == SIDES[0] else "", 1)
        for side in SIDES:
            if side in d:
                add(log_grid(), d[side]["curve"], SIDE_COLOUR[side], side)
    elif key in ("correct", "verify"):
        first, second, names = ("average", "gain", ("average of the places", "correction gain")) if key == "correct" else (
            "corrected", "plain", ("corrected", "before"))
        for side in SIDES:
            if side in d:
                add(log_grid(), d[side][first], SIDE_COLOUR[side], f"{side}, {names[0]}")
                add(log_grid(), d[side][second], SIDE_COLOUR[side], f"{side}, {names[1]} (dashed)", 1, True)
    return out


def draw(plot: pg.PlotWidget, old: list, step: StepCurves) -> list:
    """Puts a step's curves in the place of the `old` ones. Returns the new ones."""
    p = plot.getPlotItem()
    for c in old:
        p.removeItem(c)
    new = [p.plot(c.f, c.values, pen=pg.mkPen(c.colour, width=c.width, style=QtCore.Qt.DashLine if c.dash else QtCore.Qt.SolidLine),
                  connect="finite", name=c.name.replace(" (dashed)", "") or None) for c in step.curves]
    if new:
        p.setLabel("left", step.what)
        p.setYRange(*step.y, padding=0)
        p.setXRange(np.log10(step.x[0]), np.log10(step.x[1]), padding=0)
    return new
