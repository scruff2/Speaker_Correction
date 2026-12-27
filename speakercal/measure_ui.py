"""The Measure and Correct pages: one button for what is next, and the last result as a verdict with one large graph.

Both show steps of the guided session. The session's own window (`guided_ui`)
does the work, so the two can never disagree.
"""
from __future__ import annotations

import html
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from . import journey, step_plot
from .graph_bar import GraphBar
from .guided import PASS, SIDES, SPOTS, WARN as WARNED
from .guided_ui import LOOK, SeatMap
from .home_ui import CARD, button, label
from .journey import CORRECT, MEASURE, SHORT
from .step_plot import SIDE_COLOUR
from .sweep import load_sweep_capture
from .ui_common import BAD, BG, DIM, GRID_FG, WARN, Worker, freq_plot

STOP = "background: #4d1d1d; border-color: #a03a3a; font-size: 15px; padding: 9px 22px;"
START = "font-size: 15px; padding: 9px 22px;"
TAB = "QPushButton { padding: 5px 12px; } QPushButton:checked { background: #2c4a63; border-color: #6fa8d6; color: #ffffff; }"
TABS = ("Response", "Impulse", "Distortion", "Decay")


def time_plot() -> pg.PlotWidget:
    w = pg.PlotWidget(background=BG)
    p = w.getPlotItem()
    p.setLabel("bottom", "time after the direct sound (ms)")
    p.setLabel("left", "level (dB)")
    p.showGrid(x=True, y=True, alpha=0.25)
    for side in ("left", "bottom"):
        p.getAxis(side).enableAutoSIPrefix(False)
    return w


def look_into(path, band) -> dict:
    """What the Impulse and Distortion tabs draw, from a saved sweep. It takes some seconds."""
    rep = load_sweep_capture(path, band=band)
    sel = (rep.t_ms >= -5.0) & (rep.t_ms <= 170.0)
    return {"t": rep.t_ms[sel], "etc": rep.etc_db[sel], "f": rep.hd_f, "thd": rep.thd_db, "noise": rep.hd_noise_db}


class StepsPage(QtWidgets.QWidget):
    """`which`: "measure" or "correct"."""

    def __init__(self, win, which: str):
        super().__init__()
        self.win, self.g, self.which = win, win.guided, which
        self.keys = MEASURE if which == "measure" else CORRECT
        self.session = None
        self.shown = self.wanted = self.running = ""
        self.drawn: tuple = ()
        self.looked: dict = {}  # capture file: what look_into gave
        self.loader: Worker | None = None
        self.clock = QtCore.QElapsedTimer()
        self.timer = QtCore.QTimer(self, interval=250)
        self.timer.timeout.connect(self._progress)

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 6)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(4)
        self.chips = {}
        for k in self.keys:
            b = QtWidgets.QPushButton(SHORT[k])
            b.setCheckable(True)
            b.setAutoDefault(False)
            b.clicked.connect(partial(self.choose, k))
            self.chips[k] = b
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)

        self.card = QtWidgets.QFrame(objectName="card")
        self.card.setStyleSheet(CARD)
        self.card.setFixedWidth(330)
        words = QtWidgets.QVBoxLayout(self.card)
        words.setSpacing(9)
        self.lbl_next = label(style="font-size: 17px; font-weight: 600;")
        self.lbl_do = label(style="font-size: 14px;")
        self.lbl_sound = label(style=f"color: {GRID_FG};")
        self.lbl_volume = label("The volume is not set today: click Volume at the top for the level check first.", f"color: {WARN};")
        for w in (self.lbl_next, self.lbl_do, self.lbl_sound, self.lbl_volume):
            words.addWidget(w)
        self.btn_go = button("", self.go, main=True)
        self.btn_skip = button("Skip", self.skip, "Go on without this step. It can be done later.")
        self.btn_other = button("", self.other)
        self.bar = QtWidgets.QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(8)
        for w in (self.btn_go, self.bar, self.btn_skip, self.btn_other):
            words.addWidget(w)
        self.lbl_status = label()
        words.addWidget(self.lbl_status)
        words.addStretch(1)
        self.map = SeatMap()
        words.addWidget(self.map, 0, QtCore.Qt.AlignHCenter)
        both = QtWidgets.QHBoxLayout()
        both.setSpacing(14)
        both.addWidget(self.card)
        lay.addLayout(both, 1)

        self.result = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(self.result)
        rl.setContentsMargins(0, 4, 0, 0)
        row = QtWidgets.QHBoxLayout()
        self.lbl_head = label(rich=True)
        row.addWidget(self.lbl_head, 1)
        self.btn_details = QtWidgets.QPushButton("Details")
        self.btn_details.setCheckable(True)
        self.btn_details.toggled.connect(lambda _: self._show_result())
        self.btn_open = QtWidgets.QPushButton("Open in Instruments")
        self.btn_open.setToolTip("The sweep in Sweep mode, with every readout and control.")
        menu = QtWidgets.QMenu(self.btn_open)
        self.open_side = {}
        for side in SIDES:
            self.open_side[side] = menu.addAction(f"{side} speaker")
            self.open_side[side].triggered.connect(partial(self._open_capture, side))
        self.btn_open.setMenu(menu)
        self.btn_again = button("Measure again", self.again)
        for b in (self.btn_details, self.btn_open, self.btn_again):
            b.setAutoDefault(False)
            row.addWidget(b, 0, QtCore.Qt.AlignTop)
        rl.addLayout(row)
        self.lbl_details = label(style="font-size: 13px;", rich=True)
        rl.addWidget(self.lbl_details)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(4)
        self.tabs = QtWidgets.QButtonGroup(self)
        for k, name in enumerate(TABS):
            b = QtWidgets.QPushButton(name)
            b.setCheckable(True)
            b.setAutoDefault(False)
            b.setChecked(k == 0)
            b.setStyleSheet(TAB)
            self.tabs.addButton(b, k)
            row.addWidget(b)
        self.tabs.idClicked.connect(lambda _: self._draw())
        self.lbl_key = QtWidgets.QLabel()
        self.lbl_key.setTextFormat(QtCore.Qt.RichText)
        row.addSpacing(12)
        row.addWidget(self.lbl_key, 1)
        rl.addLayout(row)
        self.plots = (freq_plot("level (dB)"), time_plot(), freq_plot("total, relative to the fundamental (dB)"), freq_plot("time to fall 60 dB (s)"))
        self.curves: list[list] = [[] for _ in self.plots]
        self.stack = QtWidgets.QStackedWidget()
        self.graphs = GraphBar(lambda: f"{self.g.session.step(self.shown).title}, {'simulated session' if self.g.session.simulated else 'session of ' + self.g.session.created}" if self.shown else "")
        for plot, name, x, y, digits in zip(self.plots, TABS, ("Hz", "ms", "Hz", "Hz"), ("dB", "dB", "dB", "s"), (1, 1, 1, 2)):
            self.stack.addWidget(plot)
            self.graphs.add(plot, name, x=x, y=y, digits=digits)
        self.graphs.cb_graph.setVisible(False)  # the tabs choose
        rl.addWidget(self.stack, 1)
        rl.addWidget(self.graphs)
        self.under = QtWidgets.QWidget()  # takes the room of the graph for a step that has none
        rl.addWidget(self.under, 1)
        both.addWidget(self.result, 1)
        self.filler = label("The result will be shown here.", f"font-size: 14px; color: {DIM};")
        self.filler.setAlignment(QtCore.Qt.AlignCenter)
        both.addWidget(self.filler, 1)

        self.g.finished_step.connect(self._finished)

    # ------------------------------------------------------------- which step
    def todo(self) -> str:
        """The step the button does: one chosen by hand, else the first not done yet."""
        s = self.g.session
        if self.wanted and s.status(self.wanted) not in (PASS, WARNED):
            return self.wanted
        return journey.next_of(s, self.keys)

    def choose(self, key: str):
        """A click on a step's name: shows its result, or makes it the next one to do."""
        if self.g.session.results.get(key, {}).get("lines"):
            self.shown = key
        if self.g.session.status(key) not in (PASS, WARNED):
            self.wanted = key
        self.refresh()

    # ---------------------------------------------------------------- doing it
    def go(self):
        if self.g.busy():
            self.g._stop()
            return
        key = self.todo()
        if self.which == "measure" and not key:
            self.win.make_corrections()
        elif self.which == "correct" and key == "correct" and self.g.session.why_not(key):
            self.win.show_page("measure")
        elif self.which == "correct" and key in ("", "walls"):
            self.win.show_page("listen")
        else:
            self.run(key)

    def run(self, key: str):
        """Has the session do a step. What is connected is checked first; that makes no sound."""
        g = self.g
        if g.busy():
            return
        if not g.session.usable("setup"):
            g.key = "setup"
            g.run_step()
            if not g.session.usable("setup"):
                v = journey.verdict(g.session, "setup")
                g.say(f"Not started. {v.reason}." if v else "Not started.", BAD)
                return
        g.key = key
        g.run_step()
        if g.busy():
            self.running = key
            self.clock.start()
            self.timer.start()
        self.refresh()

    def again(self):
        if self.shown:
            self.run(self.shown)

    def skip(self):
        self.g.session.skip(self.todo())
        self.wanted = ""
        self.g.say("")
        self.g.refresh()

    def other(self):
        if self.which == "measure":
            self.win.make_corrections()
        else:
            self.win.open_reflections()

    def _finished(self, key: str):
        if key in self.keys:
            self.shown = key
            self.wanted = ""
            self.refresh()

    # ---------------------------------------------------------------- display
    def refresh(self):
        g, s = self.g, self.g.session
        if s is None:
            return
        if s is not self.session:
            self.session, self.wanted, self.drawn = s, "", ()
            self.looked.clear()
            self.shown = next((k for k in reversed(self.keys) if s.results.get(k, {}).get("lines")), "")
        busy = g.busy()
        if not busy and self.running:
            self.running = ""
            self.timer.stop()
        key = self.running or self.todo()
        for k, b in self.chips.items():
            mark, colour = LOOK[s.status(k)]
            b.setText(f"{mark} {SHORT[k]}")
            b.setChecked(k == self.shown)
            b.setEnabled(not busy)
            b.setStyleSheet(f"QPushButton {{ color: {colour if s.status(k) else GRID_FG}; padding: 3px 9px; }} "
                            f"QPushButton:checked {{ background: #2c3742; }}" + ("QPushButton { border-color: #d6dde4; }" if k == key else ""))
        self._show_next(key, busy)
        self._show_result()

    def _show_next(self, key: str, busy: bool):
        g, s = self.g, self.g.session
        spots, step = len(s.spots()), s.step(key) if key else None
        sim = "Simulated, no sound. Really: " if s.simulated else "You will hear: "
        if self.which == "correct" and key in ("", "walls"):
            title, do, sound, go = "Corrected and checked", "Next, listen to it.", "", "Go on to Listen"
        elif not key:
            title, do, sound, go = "All measured", f"The sweeps from {spots} places are averaged into one correction for each speaker.", "", "Make the corrections"
        elif key == "correct" and (why := s.why_not(key)):
            title, do, sound, go = "Nothing to correct from yet", why, "", "Go to Measure"
        else:
            title, do = step.title, step.do
            sound = sim + step.sound if step.sound else "No sound."
            go = {"correct": "Make the corrections", "clock": "Start the clock check", "verify": "Measure before and after"}.get(
                key, f"Measure {SHORT[key].lower()}" if key.startswith("spot_") else f"Test the {key[6:]} speaker")
            if step.sound and not s.simulated:
                go += "\n(plays sound)"
        self.lbl_next.setText(("Now: " if busy else "Next: ") + title if step is not None and do == step.do else title)
        self.lbl_do.setText(do)
        self.lbl_sound.setText(sound)
        self.lbl_sound.setVisible(bool(sound))
        volume = next((i for i in self.win.setup_items if i.key == "volume"), None)
        self.lbl_volume.setVisible(bool(sound) and step is not None and bool(step.sound) and not busy and not s.simulated and volume is not None and volume.status != PASS)
        self.btn_go.setText("Stop after this sound" if busy else go)
        self.btn_go.setStyleSheet(STOP if busy else START)
        self.btn_go.setEnabled(not busy or (g.btn_stop.isEnabled() and bool(self.running)))
        self.btn_skip.setVisible(not busy and self.which == "measure" and bool(key) and s.status(key) == "" and s.usable("setup"))
        if self.which == "measure":
            self.btn_other.setText(f"Make the corrections now,\nfrom {spots} places")
            self.btn_other.setToolTip("Five places give a correction that holds better around the seat.")
            self.btn_other.setVisible(not busy and bool(key) and spots >= 2 and key.startswith("spot_"))
        else:
            self.btn_other.setText("Find the reflections...")
            self.btn_other.setToolTip("Which walls reflect most, from the sweeps at the seat. It needs a few distances from a tape measure.")
            self.btn_other.setVisible(not busy and key in ("", "walls"))
        self.bar.setVisible(busy)
        place = int(key[5:]) - 1 if key.startswith("spot_") else len(SPOTS) if key == "verify" else 0 if key == "clock" else None
        self.map.setVisible(place is not None)
        if place is not None:
            self.map.show_place(place, [int(k[5:]) - 1 for k in s.spots()])
        text, colour = g.said
        # What went well is told by the verdict below; here only what is going on or went wrong.
        self.lbl_status.setText(text if busy or colour in (BAD, WARN) else "")
        self.lbl_status.setStyleSheet(f"color: {colour};")
        self.lbl_status.setVisible(bool(self.lbl_status.text()))

    def _progress(self):
        s = self.g.session
        if not self.g.busy() or not self.running:
            self.timer.stop()
            return
        whole = 0 if s.simulated else s.step(self.running).seconds
        self.bar.setRange(0, int(10 * whole))
        self.bar.setValue(min(int(self.clock.elapsed() / 100), int(9.8 * whole)) if whole else -1)

    def _show_result(self):
        s = self.g.session
        v = journey.verdict(s, self.shown) if self.shown else None
        self.result.setVisible(v is not None)
        self.filler.setVisible(v is None)
        if v is None:
            return
        mark, colour = LOOK[v.status]
        more = f"&nbsp; <span style='color:{DIM}'>{v.more} more under Details</span>" if v.more > 0 and v.status != PASS and not self.btn_details.isChecked() else ""
        self.lbl_head.setText(f"<span style='font-size:17px; font-weight:600; color:{colour}'>{mark}&nbsp; {html.escape(v.headline)}</span>"
                              f"&nbsp; <span style='color:{GRID_FG}'>{html.escape(s.step(self.shown).title)}</span>"
                              f"<br><span style='font-size:13px'>{html.escape(v.reason)}</span>{more}")
        self.lbl_details.setVisible(self.btn_details.isChecked())
        self.lbl_details.setText("<br>".join(f"<span style='color:{LOOK[k][1]}'><b>{LOOK[k][0]}</b>&nbsp; {html.escape(t)}</span>" for k, t in journey.details(s, self.shown)))
        busy, spot = self.g.busy(), self.shown.startswith("spot_")
        self.btn_again.setText("Make them again" if self.shown == "correct" else "Measure again")
        self.btn_again.setVisible(self.shown != "walls")
        self.btn_again.setEnabled(not busy and not s.why_not(self.shown))
        d = s.results[self.shown]["data"]
        self.btn_open.setVisible(spot)
        self.btn_open.setEnabled(not busy)
        for k in range(1, len(TABS)):
            self.tabs.button(k).setVisible(spot)
        self.tabs.button(0).setVisible(spot)
        if not spot:
            self.tabs.button(0).setChecked(True)
        now = (id(s), self.shown, s.results[self.shown].get("when"), id(d), tuple(s.spots()))
        if now != self.drawn:
            self.drawn = now
            self._draw()

    def _draw(self):
        """The tab that is open, for the step that is shown."""
        s, tab = self.g.session, self.tabs.checkedId()
        d = s.results[self.shown]["data"]
        plot = self.plots[tab]
        key = ""
        if tab == 0:
            others = [s.data(k) for k in s.spots() if k != self.shown] if self.shown.startswith("spot_") else []
            step = step_plot.curves_of(self.shown, d, others)
            self.curves[0] = step_plot.draw(plot, self.curves[0], step)
            key, some = step.key(), bool(step.curves)
        else:
            some = True
            for c in self.curves[tab]:
                plot.removeItem(c)
            self.curves[tab] = []
            key = self._draw_decay(plot, d) if tab == 3 else self._draw_deep(plot, tab, d)
        for w in (self.stack, self.graphs):
            w.setVisible(some)
        self.under.setVisible(not some)
        self.lbl_key.setText(key)
        self.stack.setCurrentIndex(tab)
        if some:
            self.graphs.choose(self.graphs.of(plot))
            self.graphs.fresh()

    def _curve(self, tab: int, x, y, colour, name, width=2, dash=False):
        style = QtCore.Qt.DashLine if dash else QtCore.Qt.SolidLine
        self.curves[tab].append(self.plots[tab].plot(np.asarray(x, dtype=float), np.asarray(y, dtype=float), pen=pg.mkPen(colour, width=width, style=style),
                                                     connect="finite", name=name))

    @staticmethod
    def _sides(d: dict, more: str = "") -> str:
        return " &nbsp; ".join(f"<span style='color:{SIDE_COLOUR[v]}'>{v}</span>" for v in SIDES if v in d) + (f" &nbsp; <span style='color:{DIM}'>{more}</span>" if more else "")

    def _draw_decay(self, plot, d: dict) -> str:
        top = 0.3
        for side in SIDES:
            if side in d:
                t = np.array([np.nan if v is None else v for v in d[side]["t20"]], dtype=float)
                self._curve(3, d[side]["t_f"], t, SIDE_COLOUR[side], side)
                top = max(top, float(np.nanmax(t)) if np.any(np.isfinite(t)) else 0.0)
        plot.setYRange(0, 1.08 * top, padding=0)
        plot.setXRange(np.log10(30.0), np.log10(18000.0), padding=0)
        return self._sides(d)

    def _draw_deep(self, plot, tab: int, d: dict) -> str:
        files = {side: d[side]["capture"] for side in SIDES if side in d}
        if any(f not in self.looked for f in files.values()):
            self._load(files)
            return f"<span style='color:{WARN}'>Reading the sweeps ...</span>"
        if any(self.looked[f] is None for f in files.values()):
            return f"<span style='color:{BAD}'>The recordings of this place could not be read.</span>"
        for side, f in files.items():
            v = self.looked[f]
            if tab == 1:
                self._curve(1, v["t"], v["etc"], SIDE_COLOUR[side], side, 1)
            else:
                self._curve(2, v["f"], v["thd"], SIDE_COLOUR[side], side)
                self._curve(2, v["f"], v["noise"], SIDE_COLOUR[side], f"{side}, noise", 1, True)
        if tab == 1:
            plot.setXRange(-2, 40, padding=0)
            plot.setYRange(-60, 5, padding=0)
            return self._sides(d, "each later peak is a reflection")
        plot.setXRange(np.log10(30.0), np.log10(8000.0), padding=0)
        plot.setYRange(-90, 0, padding=0)
        return self._sides(d, "dashed: what the noise alone would read")

    def _load(self, files: dict):
        """Reads the sweeps of a place on another thread, then draws again if it is still the one shown."""
        if self.loader is not None and self.loader.isRunning():
            return  # it draws again when it is done, which comes back here for what is missing
        s = self.g.session
        want = [f for f in files.values() if f not in self.looked]

        def one(name):
            try:
                return look_into(s.captures / name, s.settings.band)
            except (OSError, ValueError, KeyError):
                return None

        def job():
            with ThreadPoolExecutor(2) as ex:
                return dict(zip(want, ex.map(one, want)))

        def done(found):
            if self.session is s:
                self.looked.update(found)
            QtCore.QTimer.singleShot(0, self._loaded)

        self.loader = Worker(job, self)
        self.loader.ok.connect(done)
        self.loader.start()

    def _loaded(self):
        self.loader.wait()
        if self.shown and self.tabs.checkedId() in (1, 2):
            self._draw()

    def _open_capture(self, side: str, *_):
        s = self.g.session
        d = s.results[self.shown]["data"]
        if side in d:
            self.win.load_path(s.captures / d[side]["capture"])
