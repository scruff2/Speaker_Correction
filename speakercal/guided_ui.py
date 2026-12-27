"""Guided session window: the steps on the left, what to do now in the middle, and what was found below it."""
from __future__ import annotations

import html
import tempfile
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from PySide6.QtSvgWidgets import QSvgWidget

from . import guided, mic_volume, panels, room_map
from .correct import log_grid
from .guided import FAIL, NOTE, PASS, SIDES, SPOTS, VERIFY_AT, WARN as WARNED, Session, Settings
from .graph_bar import GraphBar
from .mic_cal import find_calibrations
from .ui_common import BAD, CAPTURE_DIR, CH1, CH2, DIM, GOOD, GRID_FG, WARN, JobRunner, freq_plot

ROOT = CAPTURE_DIR.parent
SIM_PANELS, SIM_PLACING_CM = 0.4, 1.5  # what simulated panels leave of the reflections; how exactly a simulated microphone is placed
LOOK = {PASS: ("✓", GOOD), WARNED: ("!", WARN), FAIL: ("✗", BAD), NOTE: ("·", GRID_FG), "skipped": ("–", DIM), "old": ("↻", WARN), "": ("○", DIM)}
SIDE_COLOUR = {"Left": CH1, "Right": CH2}


class SeatMap(QtWidgets.QWidget):
    """The seat from above, speakers towards the top: where the microphone goes now, and where it has been."""

    def __init__(self):
        super().__init__()
        self.setFixedSize(230, 230)
        self.now, self.done = None, ()

    def show_place(self, now, done):
        self.now, self.done = now, done
        self.update()

    def paintEvent(self, _event):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        w, h, k = self.width(), self.height(), 2.1  # px per cm
        cx, cy = w / 2, h / 2 + 14

        def at(place):
            return QtCore.QPointF(cx + k * place[0], cy - k * place[1])

        p.setPen(QtGui.QPen(QtGui.QColor("#2a323b"), 1))
        p.setBrush(QtGui.QColor("#0f1317"))
        p.drawRoundedRect(0, 0, w - 1, h - 1, 6, 6)
        p.setPen(QtGui.QColor(GRID_FG))
        p.drawText(QtCore.QRectF(0, 4, w, 16), QtCore.Qt.AlignCenter, "↑ to the speakers")
        p.drawText(QtCore.QRectF(0, h - 20, w, 16), QtCore.Qt.AlignCenter, "10 cm   (↑ ↓ height, cm)")
        p.drawLine(QtCore.QPointF(cx - 5 * k, h - 22), QtCore.QPointF(cx + 5 * k, h - 22))
        p.setPen(QtGui.QPen(QtGui.QColor("#3a4550"), 1, QtCore.Qt.DashLine))
        p.setBrush(QtCore.Qt.NoBrush)
        p.drawEllipse(at((0, 0)), 9 * k, 11 * k)  # a head
        for i, place in enumerate((*[s[0] for s in SPOTS], VERIFY_AT)):
            here, was = self.now == i, i in self.done
            if i == len(SPOTS) and not here:
                continue
            p.setPen(QtGui.QPen(QtGui.QColor(CH1 if here else GOOD if was else "#6b7a88"), 2))
            p.setBrush(QtGui.QColor(CH1) if here else QtGui.QColor("#0f1317"))
            p.drawEllipse(at(place), 9, 9)
            p.setPen(QtGui.QColor("#0f1317" if here else GOOD if was else GRID_FG))
            c = at(place)
            p.drawText(QtCore.QRectF(c.x() - 10, c.y() - 10, 20, 20), QtCore.Qt.AlignCenter, str(i + 1) if i < len(SPOTS) else "V")
            if place[2]:  # its height against the first place
                p.setPen(QtGui.QColor(GRID_FG))
                p.drawText(QtCore.QRectF(c.x() - 30, c.y() + 9, 60, 15), QtCore.Qt.AlignCenter, f"{'↑' if place[2] > 0 else '↓'} {abs(place[2])}")
        p.end()


class GuidedWindow(QtWidgets.QDialog, JobRunner):
    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.session: Session | None = None
        self.key = "setup"
        self.stop = False
        self._temp = None
        self.setWindowTitle("Guided session")
        self.setWindowFlag(QtCore.Qt.WindowMaximizeButtonHint, True)
        lay = QtWidgets.QHBoxLayout(self)

        left = QtWidgets.QVBoxLayout()
        self.list = QtWidgets.QListWidget()
        self.list.setStyleSheet("QListWidget { font-size: 14px; } QListWidget::item { padding: 3px 6px; } "
                                "QListWidget::item:selected { background: #2c3742; }")
        self.list.currentRowChanged.connect(self._chosen)
        left.addWidget(self.list, 1)
        self.lbl_session = QtWidgets.QLabel("")
        self.lbl_session.setWordWrap(True)
        self.lbl_session.setStyleSheet(f"color: {DIM};")
        left.addWidget(self.lbl_session)
        self.btn_new = QtWidgets.QPushButton("New session")
        self.btn_new.setToolTip("Starts from the beginning with Sweep mode's present settings. The session on screen stays saved.")
        self.btn_open = QtWidgets.QPushButton("Open an earlier session ...")
        self.btn_sim = QtWidgets.QPushButton("Try it simulated  (no sound)")
        self.btn_sim.setToolTip("A session with simulated speakers in a simulated room, to see how it goes.\nWhat it makes is kept apart from the real corrections.")
        self.btn_compare = QtWidgets.QPushButton("Compare with another ...")
        self.btn_compare.setToolTip("What changed in the room between this session and another, for example before and after panels,\nand whether the change is more than chance.")
        for b in (self.btn_new, self.btn_open, self.btn_compare, self.btn_sim):
            b.setAutoDefault(False)
            left.addWidget(b)
        side = QtWidgets.QWidget()
        side.setLayout(left)
        side.setFixedWidth(260)
        lay.addWidget(side)

        right = QtWidgets.QVBoxLayout()
        top = QtWidgets.QHBoxLayout()
        words = QtWidgets.QVBoxLayout()
        self.lbl_title = QtWidgets.QLabel("")
        self.lbl_title.setStyleSheet("font-size: 20px; font-weight: 600;")
        self.lbl_do = QtWidgets.QLabel("")
        self.lbl_do.setStyleSheet("font-size: 15px;")
        self.lbl_sound = QtWidgets.QLabel("")
        self.lbl_sound.setStyleSheet(f"font-size: 13px; color: {GRID_FG};")
        for lab in (self.lbl_title, self.lbl_do, self.lbl_sound):
            lab.setWordWrap(True)
            lab.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            words.addWidget(lab)
        self.loud_row = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(self.loud_row)
        row.setContentsMargins(0, 4, 0, 0)
        row.addWidget(QtWidgets.QLabel("Distortion test, loudest level"))
        self.sp_loud = QtWidgets.QDoubleSpinBox(minimum=-40, maximum=guided.MAX_SWEEP_DBFS, value=-26, decimals=0, suffix=" dBFS")
        self.sp_loud.setToolTip(f"The quieter two are 3 and 6 dB below it. It cannot be set above {guided.MAX_SWEEP_DBFS:.0f} dBFS.\n"
                                "The correction holds best up to the level it was measured at.")
        row.addWidget(self.sp_loud)
        row.addWidget(QtWidgets.QLabel("volume turned up for it by"))
        self.sp_raise = QtWidgets.QDoubleSpinBox(minimum=0, maximum=guided.MAX_RAISE_DB, value=10, decimals=0, suffix=" dB")
        self.sp_raise.setToolTip("Songs peak near 0 dBFS and the test does not, so at listening volume it moves the speaker less than music does.\n"
                                 "The steps say when to turn the volume up by this much and when to turn it back. 0: leave it alone.")
        row.addWidget(self.sp_raise)
        self.btn_level = QtWidgets.QPushButton("Level check ...")
        self.btn_level.setAutoDefault(False)
        self.btn_level.clicked.connect(win.open_level)
        row.addWidget(self.btn_level)
        row.addStretch(1)
        words.addWidget(self.loud_row)
        self.room_box = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(self.room_box)
        grid.setContentsMargins(0, 4, 0, 0)
        self.sp_room = {}
        for i, (key, title, lo, hi, tip) in enumerate((
                ("forward", "Seat to the speakers", 50, 1000, "Straight forward from the middle of your head (the microphone's first place) to the line through both speakers"),
                ("left", "Middle line to the left speaker", 0, 600, "From the line straight ahead of the seat to the middle of the left speaker"),
                ("right", "Middle line to the right speaker", 0, 600, "From the line straight ahead of the seat to the middle of the right speaker"),
                ("ear", "Floor to ear height", 30, 250, "How high the microphone's first place is above the floor"),
                ("low", "Floor to the speaker's lower end", 0, 250, "Of the part that makes the sound"),
                ("high", "Floor to the speaker's upper end", 1, 300, "Of the part that makes the sound. Over 50 cm from end to end counts as a tall speaker"))):
            lab, box = QtWidgets.QLabel(title), QtWidgets.QDoubleSpinBox(minimum=lo, maximum=hi, decimals=0, suffix=" cm")
            lab.setToolTip(tip)
            box.setToolTip(tip)
            box.valueChanged.connect(self._room_chosen)
            grid.addWidget(lab, i % 3, 2 * (i // 3))
            grid.addWidget(box, i % 3, 2 * (i // 3) + 1)
            self.sp_room[key] = box
        grid.setColumnStretch(4, 1)
        words.addWidget(self.room_box)
        words.addStretch(1)
        top.addLayout(words, 1)
        self.map = SeatMap()
        top.addWidget(self.map, 0, QtCore.Qt.AlignTop)
        right.addLayout(top)

        row = QtWidgets.QHBoxLayout()
        self.btn_run = QtWidgets.QPushButton("")
        self.btn_run.setObjectName("run")
        self.btn_run.setStyleSheet("font-size: 15px; padding: 9px 22px;")
        self.btn_stop = QtWidgets.QPushButton("Stop after this sound")
        self.btn_stop.setEnabled(False)
        self.btn_skip = QtWidgets.QPushButton("Skip")
        self.btn_next = QtWidgets.QPushButton("Next step")
        self.btn_report = QtWidgets.QPushButton("Report")
        self.btn_report.setToolTip("Writes the before-and-after report from what has been measured so far, and opens it in the browser.")
        for b in (self.btn_run, self.btn_stop, self.btn_skip, self.btn_next):
            b.setAutoDefault(False)
            row.addWidget(b)
        row.addStretch(1)
        self.btn_report.setAutoDefault(False)
        row.addWidget(self.btn_report)
        right.addLayout(row)
        self.lbl_status = QtWidgets.QLabel("")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setMinimumHeight(22)
        right.addWidget(self.lbl_status)
        self.lbl_found = QtWidgets.QLabel("")
        self.lbl_found.setWordWrap(True)
        self.lbl_found.setTextFormat(QtCore.Qt.RichText)
        self.lbl_found.setStyleSheet("font-size: 13px;")
        right.addWidget(self.lbl_found)
        self.plot = freq_plot("level (dB)")
        right.addWidget(self.plot, 1)
        self.graphs = GraphBar(lambda: f"{self.session.step(self.key).title}, {'simulated session' if self.session.simulated else 'session of ' + self.session.created}")
        self.graphs.add(self.plot)
        right.addWidget(self.graphs)
        self.curves: list = []
        self.room = QSvgWidget()
        self.room.renderer().setAspectRatioMode(QtCore.Qt.KeepAspectRatio)
        right.addWidget(self.room, 2)
        self.lbl_key = QtWidgets.QLabel("")
        self.lbl_key.setTextFormat(QtCore.Qt.RichText)
        right.addWidget(self.lbl_key)
        self.filler = QtWidgets.QWidget()  # keeps the text at the top while there is no plot
        right.addWidget(self.filler, 1)
        lay.addLayout(right, 1)

        self.btn_run.clicked.connect(self.run_step)
        self.btn_stop.clicked.connect(self._stop)
        self.btn_skip.clicked.connect(self._skip)
        self.btn_next.clicked.connect(self._next)
        self.btn_report.clicked.connect(self.make_report)
        self.btn_compare.clicked.connect(self._compare_dialog)
        self.btn_new.clicked.connect(lambda: self.begin())
        self.btn_sim.clicked.connect(lambda: self.begin(simulated=True))
        self.btn_open.clicked.connect(self._open_dialog)
        self.sp_loud.valueChanged.connect(self._loudness_chosen)
        self.sp_raise.valueChanged.connect(self._loudness_chosen)
        self.setMinimumSize(900, 640)
        self.resize(1100, 780)

        earlier = guided.list_sessions(ROOT)
        if earlier:
            try:
                self.open_session(Session.load(earlier[0]))
            except (OSError, ValueError, KeyError, TypeError):
                earlier = []
        if not earlier:
            self.begin()

    # ------------------------------------------------------------- sessions
    def settings(self) -> Settings:
        """Sweep mode's controls as they stand."""
        sw = self.win.sweep
        return Settings(sw._spec(), sw._band(), float(sw.sp_boost.value()), sw.target(), sw.chk_dips.isChecked(), float(self.sp_loud.value()),
                        float(self.sp_raise.value()))

    def begin(self, simulated: bool = False):
        """A new session. It is written to disk when its first step is done. Once a simulated session has been measured
        at the seat, the next one has absorbing panels in it, so that there is something to compare."""
        if self.busy():
            return
        try:
            s = self.settings()
        except ValueError as err:
            self.say(f"Sweep mode's settings: {err}", BAD)
            return
        if simulated and self._temp is None:
            self._temp = tempfile.TemporaryDirectory(prefix="speakercal_", ignore_cleanup_errors=True)  # goes when the app closes
        new = Session.new(Path(self._temp.name) if simulated else ROOT, s, simulated)
        if simulated:
            new.equipment = {"simulated": True, "panels": SIM_PANELS if self._others(new) else 1.0}
        self.open_session(new)

    def _others(self, s: Session) -> list[Session]:
        """The sessions `s` could be compared with, newest first."""
        out = []
        for p in guided.list_sessions(s.folder.parent.parent, s.simulated):
            try:
                o = Session.load(p)
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if o.folder != s.folder and len(o.spots()) >= panels.LEAST_PLACES:
                out.append(o)
        return out

    def _compare_dialog(self):
        if self.busy():
            return
        others = self._others(self.session)
        if not others:
            self.say("There is no other session with sweeps from the seat to compare this one with.", DIM)
            return
        names = [f"{k + 1}.   {o.created}   {len(o.spots())} places" for k, o in enumerate(others)]
        name, ok = QtWidgets.QInputDialog.getItem(self, "Compare the room", "Compare this session with", names, 0, False)
        if ok:
            self.compare_with(others[names.index(name)])

    def compare_with(self, other: Session, show: bool = True):
        """Writes the comparison of the two, the earlier one as before, and opens it."""
        a, b = panels.order(self.session, other)
        if why := panels.why_not(a, b):
            self.say(why, WARN)
            return None
        try:
            path = panels.write(a, b)
        except (OSError, ValueError) as err:
            self.say(f"The comparison could not be written: {err}", BAD)
            return None
        self.say(f"{panels.in_words(panels.compare(a, b))[0]} All of it: {path}", GOOD)
        if show:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path)))
        return path

    def open_session(self, s: Session):
        self.session = s
        for box, value in ((self.sp_loud, s.settings.loudest_dbfs), (self.sp_raise, s.settings.raise_db)):
            box.blockSignals(True)
            box.setValue(value)
            box.blockSignals(False)
        for key, box in self.sp_room.items():
            box.blockSignals(True)
            box.setValue(getattr(s.room, key))
            box.blockSignals(False)
        left = [x.key for x in s.steps if s.status(x.key) in ("", FAIL, "old")]
        self.key = left[0] if left else s.steps[-1].key
        self.say("")
        self.refresh()

    def _open_dialog(self):
        if self.busy():
            return
        found = guided.list_sessions(ROOT)
        if not found:
            self.say("There are no earlier sessions.", DIM)
            return
        names, all_ = [], []
        for p in found:
            try:
                s = Session.load(p)
            except (OSError, ValueError, KeyError, TypeError):
                continue
            all_.append(s)
            names.append(f"{s.created}   {s.equipment.get('out', '')}   {sum(s.usable(x.key) for x in s.steps)} of {len(s.steps)} steps")
        name, ok = QtWidgets.QInputDialog.getItem(self, "Open an earlier session", "Session", names, 0, False)
        if ok:
            self.open_session(all_[names.index(name)])

    def _loudness_chosen(self, _value: float):
        s = self.session
        if s is not None and not any(s.usable(f"close_{side.lower()}") for side in SIDES):
            s.settings.loudest_dbfs, s.settings.raise_db = float(self.sp_loud.value()), float(self.sp_raise.value())
            s.steps = guided.steps(s.settings)

    def _room_chosen(self, _value: float):
        s = self.session
        if s is None:
            return
        s.room = replace(s.room, **{k: float(b.value()) for k, b in self.sp_room.items()})
        if "walls" in s.results and s.results["walls"]["data"].get("room") != asdict(s.room):
            s.results["walls"]["old"] = True
            self.refresh()
        self.say("")

    # ---------------------------------------------------------------- display
    def _chosen(self, row: int):
        if row >= 0 and self.session is not None:
            self.key = self.session.steps[row].key
            if not self.busy():
                self.say("")
            self._show_step()

    def refresh(self):
        s = self.session
        self.list.blockSignals(True)
        self.list.clear()
        for step in s.steps:
            mark, colour = LOOK[s.status(step.key)]
            it = QtWidgets.QListWidgetItem(f"{mark}  {step.title}")
            it.setForeground(QtGui.QColor(colour if s.status(step.key) else "#d6dde4"))
            self.list.addItem(it)
        self.list.setCurrentRow([x.key for x in s.steps].index(self.key))
        self.list.blockSignals(False)
        about = ("Simulated session, panels on the walls: no sound" if s.equipment.get("panels", 1.0) < 1.0 else "Simulated session: no sound") if s.simulated else f"Session of {s.created}"
        self.lbl_session.setText(f"{about}\nBand {s.settings.band[0]:.0f} to {s.settings.band[1]:.0f} Hz, sweeps at "
                                 f"{s.settings.sweep.level_dbfs:.0f} dBFS, boost up to {s.settings.max_boost_db:.0f} dB")
        self.lbl_session.setStyleSheet(f"color: {WARN if s.simulated else DIM};")
        self._show_step()

    def _show_step(self):
        s, step = self.session, self.session.step(self.key)
        result, status, idle = s.results.get(self.key, {}), s.status(self.key), not self.busy()
        self.lbl_title.setText(step.title)
        self.lbl_do.setText(step.do)
        self.lbl_sound.setText("No sound." if not step.sound else ("Simulated, no sound. Really: " if s.simulated else "You will hear: ") + step.sound)
        self.loud_row.setVisible(self.key == "setup")
        self.room_box.setVisible(self.key == "walls")
        self.room_box.setEnabled(idle)
        for box in (self.sp_loud, self.sp_raise):
            box.setEnabled(idle and not any(s.usable(f"close_{side.lower()}") for side in SIDES))
        place = int(self.key[5:]) - 1 if self.key.startswith("spot_") else len(SPOTS) if self.key == "verify" else 0 if self.key == "clock" else None
        self.map.setVisible(place is not None)
        self.map.show_place(place, [int(k[5:]) - 1 for k in s.spots()])
        again = status in (PASS, WARNED, FAIL, "old")
        verb = {"setup": "Check the equipment", "correct": "Make the corrections", "walls": "Find the reflections"}.get(self.key, "Start")
        self.btn_run.setText((("Do it again" if verb == "Start" else f"{verb} again") if again else verb) + ("  (plays sound)" if step.sound and not s.simulated else ""))
        why = s.why_not(self.key)
        for b in (self.btn_new, self.btn_open, self.btn_sim):
            b.setEnabled(idle)
        self.btn_compare.setEnabled(idle and len(s.spots()) >= panels.LEAST_PLACES)
        self.btn_run.setEnabled(idle and not why)
        self.btn_skip.setEnabled(idle and status == "" and self.key not in ("setup", "correct", "verify", "walls"))
        self.btn_next.setEnabled(idle and self.key != s.steps[-1].key)
        self.btn_report.setEnabled(idle and any(s.usable(k) for k in ("close_left", "close_right", "spot_1", "correct", "verify")))
        lines = [f"<span style='color:{LOOK[k][1]}'><b>{LOOK[k][0]}</b>&nbsp; {html.escape(text)}</span>" for k, text in result.get("lines", [])]
        if status == "old":
            lines.insert(0, f"<span style='color:{WARN}'><b>↻</b>&nbsp; Something this step rests on was measured again: do it again.</span>")
        if why:
            lines.insert(0, f"<span style='color:{WARN}'>{why}</span>")
        self.lbl_found.setText("<br>".join(lines))
        self._draw(result.get("data", {}))

    def _draw(self, d: dict):
        """The step's curves, if it has any."""
        p = self.plot.getPlotItem()
        for c in self.curves:
            p.removeItem(c)
        self.curves = []
        key, curves, what, y, x = [], [], "level (dB)", (-20, 15), (30.0, 18000.0)

        def add(f, values, colour, name="", width=2, dash=False):
            curves.append(1)
            style = QtCore.Qt.DashLine if dash else QtCore.Qt.SolidLine
            self.curves.append(p.plot(np.asarray(f, dtype=np.float64), guided._floats(values), pen=pg.mkPen(colour, width=width, style=style),
                                      connect="finite", name=name.replace(" (dashed)", "") or None))
            if name:
                key.append(f"<span style='color:{colour}'>{name}</span>")

        if self.key.startswith("close_") and d.get("hd"):
            what, y, x = "relative to the tone (dB)", (-80, 0), (33.0, 1100.0)
            for n, colour, name in (("2", CH2, "2nd harmonic"), ("3", CH1, "3rd harmonic")):
                add(d["f"], d["hd"][n][-1], colour, name)
                if d["after"]:
                    add(d["f"], d["after"][n], colour, f"{name}, corrected (dashed)", dash=True)
            add(d["f"], d["noise"], DIM, "noise", 1)
        elif self.key.startswith("spot_"):
            for side in SIDES:
                if side in d:
                    add(log_grid(), d[side]["curve"], SIDE_COLOUR[side], side)
        elif self.key in ("correct", "verify"):
            first, second, names = ("average", "gain", ("average of the places", "correction gain")) if self.key == "correct" else (
                "corrected", "plain", ("corrected", "before"))
            for side in SIDES:
                if side in d:
                    add(log_grid(), d[side][first], SIDE_COLOUR[side], f"{side}, {names[0]}")
                    add(log_grid(), d[side][second], SIDE_COLOUR[side], f"{side}, {names[1]} (dashed)", 1, True)
        self.plot.setVisible(bool(curves))
        self.graphs.setVisible(bool(curves))
        self.lbl_key.setVisible(bool(curves))
        surfaces = bool(d.get("surfaces"))
        self.room.setVisible(surfaces)
        if surfaces:
            self.room.load(QtCore.QByteArray(room_map.draw(d, room_map.SCREEN).encode("utf-8")))
            self.room.renderer().setAspectRatioMode(QtCore.Qt.KeepAspectRatio)
            key = [f"<span style='color:{SIDE_COLOUR[v]}'>{v} speaker</span>" for v in SIDES] + [
                f"<span style='color:{GOOD}'>where a panel 60 cm wide would act</span>", f"<span style='color:{GRID_FG}'>dashed, ?: not confirmed</span>"]
            self.lbl_key.setText(" &nbsp; ".join(key))
            self.lbl_key.setVisible(True)
        self.filler.setVisible(not curves and not surfaces)
        if curves:
            p.setLabel("left", what)
            p.setYRange(*y, padding=0)
            p.setXRange(np.log10(x[0]), np.log10(x[1]), padding=0)
            self.lbl_key.setText(" &nbsp; ".join(key))
            self.graphs.fresh()

    # ------------------------------------------------------------------- work
    def equipment(self) -> dict:
        """What is connected and how it is set, as check_setup wants it."""
        win = self.win
        if self.session.simulated:
            return {"simulated": True, "panels": self.session.equipment.get("panels", 1.0)}
        out, inp = win.cb_out.currentData(), win.cb_in.currentData()
        volume = mic_volume.read_or_none(inp.name) if inp is not None else None
        scale = win.spl_scale()
        return {"out": out.name if out is not None else "", "in": inp.name if inp is not None else "", "exclusive": win.chk_excl.isChecked(),
                "angles": sorted({c.angle for c in find_calibrations()}), "volume": volume.to_info() if volume else None,
                "scale": scale.to_info() if scale else None, "pilot": self.session.settings.sweep.pilot_hz > 0}

    def _mic_info(self, angle: int) -> dict:
        """A run's info on the microphone, with the calibration file that holds for this step's angle."""
        cals, chosen = find_calibrations(), self.win.mic_cal()
        fits = [c for c in cals if c.angle == angle]
        same = [c for c in fits if chosen is not None and c.serial == chosen.serial]
        if not fits:
            raise ValueError(f"the microphone's {angle}-degree calibration file was not found")
        return self.win.mic_info((same or fits)[0])

    def _rig(self):
        win = self.win
        if self.session.simulated:
            s = self.session
            return guided.SimRig(s.equipment.get("panels", 1.0), SIM_PLACING_CM, int(s.folder.name.replace("_", "")))
        infos = {a: self._mic_info(a) for a in (0, 90)}  # read here: the job runs on another thread
        return guided.Rig(win.cb_out.currentData(), win.cb_in.currentData(), win.chk_excl.isChecked(), infos.__getitem__)

    def run_step(self):
        s, key, win = self.session, self.key, self.win
        if self.busy():
            return
        if (win.worker is not None and win.worker.isRunning()) or win.study_running():
            self.say("A measurement is running on the front panel: wait for it to finish", WARN)
            return
        now = self.equipment()
        if key == "setup":
            if s.usable("setup") and len(s.results) > 1 and (why := guided.equipment_changed(s, now)):
                self.say(why, BAD)
                return
            out = guided.check_setup(now)
            s.equipment = now
            self._finished(key, out)
            return
        level = win.level_window
        if level is not None and level.loop is not None:
            self.say("Level check is still playing: press STOP there first", WARN)
            return
        if why := s.why_not(key) or guided.equipment_changed(s, now):
            self.say(why, BAD)
            return
        try:
            rig = self._rig()
        except ValueError as err:
            self.say(str(err), BAD)
            return
        self.stop = False
        self.start_job(lambda: guided.run_step(s, rig, key, self.worker.progress.emit, lambda: self.stop), "Starting ...",
                       lambda out: self._finished(key, out))
        self.btn_stop.setEnabled(bool(s.step(key).sound))
        self.worker.finished.connect(self._idle)
        self._show_step()

    def _idle(self):
        self.btn_stop.setEnabled(False)
        self._show_step()

    def _finished(self, key: str, out):
        try:
            self.session.record(key, out)
        except OSError as err:
            self.say(f"The session could not be saved: {err}", BAD)
            return
        text = {PASS: "Done. Go on to the next step.", WARNED: "Done, with something to look at below.",
                FAIL: "This has to be put right first, then do the step again."}[out.status]
        if key == self.session.steps[-1].key and out.status != FAIL:
            text = "All done. Press Report for the before-and-after report."
        self.say(text, LOOK[out.status][1])
        self.refresh()

    def _stop(self):
        self.stop = True
        self.btn_stop.setEnabled(False)
        self.say("Stopping after this sound ...", WARN)

    def _skip(self):
        self.session.skip(self.key)
        self._next()

    def _next(self):
        keys = [x.key for x in self.session.steps]
        self.key = keys[min(keys.index(self.key) + 1, len(keys) - 1)]
        self.say("")
        self.refresh()

    def make_report(self, show: bool = True):
        from . import report

        try:
            path = report.write(self.session)
        except OSError as err:
            self.say(f"The report could not be written: {err}", BAD)
            return None
        self.say(f"Report written: {path}", GOOD)
        if show:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path)))
        return path

    def closeEvent(self, event):
        if self.busy():
            self.stop = True
            self.say("Closing after this sound ...", WARN)
            self.worker.finished.connect(self.close)
            event.ignore()
            return
        super().closeEvent(event)

    def reject(self):  # Escape closes like the close box: not in the middle of a step
        self.close()
