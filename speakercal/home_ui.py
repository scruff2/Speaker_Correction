"""The strip at the top of the window, and the Home, Set up, Place and Listen pages.

They show what the window (`scope_ui.ScopeWindow`) and its guided session
hold, and keep nothing themselves. Measure and Correct are in `measure_ui.py`.
"""
from __future__ import annotations

import html

from PySide6 import QtCore, QtWidgets

from . import journey
from .guided import FAIL, PASS, WARN as WARNED
from .setup_state import Item, ready
from .ui_common import BAD, DIM, GOOD, GRID_FG, WARN

COLOUR = {PASS: GOOD, WARNED: WARN, FAIL: BAD}
MARK = {journey.DONE: ("✓", GOOD), journey.NOW: ("▶", "#ffffff"), journey.PROBLEM: ("!", BAD), journey.TODO: ("○", DIM)}
BIG = "font-size: 20px; font-weight: 600;"
CARD = "#card { background: #10151a; border: 1px solid #2a323b; border-radius: 6px; } #card QLabel, #card QCheckBox, #card QWidget#row { background: transparent; }"


def label(text: str = "", style: str = "", rich: bool = False) -> QtWidgets.QLabel:
    lab = QtWidgets.QLabel(text)
    lab.setWordWrap(True)
    lab.setStyleSheet(style)
    if rich:
        lab.setTextFormat(QtCore.Qt.RichText)
    return lab


def button(text: str, job, tip: str = "", main: bool = False) -> QtWidgets.QPushButton:
    b = QtWidgets.QPushButton(text)
    if main:
        b.setObjectName("run")
        b.setStyleSheet("font-size: 15px; padding: 9px 22px;")
    b.setToolTip(tip)
    b.setAutoDefault(False)
    b.clicked.connect(lambda: job())
    return b


class Strip(QtWidgets.QWidget):
    """What is connected and how it stands, on every page."""

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.setObjectName("strip")
        self.setAttribute(QtCore.Qt.WA_StyledBackground, True)
        self.setStyleSheet("#strip { background: #0b0e11; border-bottom: 1px solid #2a323b; } #strip QPushButton { border: none; background: transparent; "
                           "text-align: left; padding: 2px 4px; } #strip QPushButton:hover { background: #222a33; } #strip QLabel { background: transparent; }")
        self.lay = QtWidgets.QHBoxLayout(self)
        self.lay.setContentsMargins(10, 3, 10, 3)
        self.lay.setSpacing(18)
        self.parts: dict[str, tuple] = {}
        for key in ("out", "mic", "volume", "mode"):
            b = QtWidgets.QPushButton()
            b.setFocusPolicy(QtCore.Qt.NoFocus)
            inner = QtWidgets.QHBoxLayout(b)
            inner.setContentsMargins(4, 0, 4, 0)
            lab = QtWidgets.QLabel()
            lab.setTextFormat(QtCore.Qt.RichText)
            lab.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
            inner.addWidget(lab)
            b.clicked.connect(win.open_level if key == "volume" else lambda: win.show_page("setup"))
            self.lay.addWidget(b)
            self.parts[key] = (b, lab)
        self.lay.addStretch(1)
        self.lbl_session = QtWidgets.QLabel()
        self.lay.addWidget(self.lbl_session)

    def show_items(self, items: list[Item], session, real: bool):
        """`real`: the page that is open works with the real devices, whatever the session."""
        sim = session.simulated and not real
        for i in items:
            b, lab = self.parts[i.key]
            b.setVisible(not sim)
            value = f"<b>{html.escape(i.value)}</b>&nbsp; " if i.value else ""
            lab.setText(f"<span style='color:{GRID_FG}'>{i.title}</span>&nbsp; {value}<span style='color:{COLOUR[i.status]}'>{html.escape(i.short)}</span>")
            b.setMinimumWidth(lab.sizeHint().width() + 10)
            b.setToolTip(i.text)
        self.lbl_session.setText("SIMULATED SESSION: nothing is played, nothing real is changed" if sim else
                                 "The session is simulated, but what is started HERE plays for real" if session.simulated else f"Session of {session.created}")
        self.lbl_session.setStyleSheet(f"color: {WARN if session.simulated else DIM};")


class RowButton(QtWidgets.QPushButton):
    """One job on the Home page."""

    def __init__(self, job):
        super().__init__()
        self.setStyleSheet("QPushButton { background: transparent; border: none; border-bottom: 1px solid #2a323b; border-radius: 0; } "
                           "QPushButton:hover, QPushButton:focus { background: #1b2229; } QLabel { background: transparent; }")
        self.setMinimumHeight(52)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(10, 0, 10, 0)
        self.mark, self.title, self.text = (QtWidgets.QLabel() for _ in range(3))
        self.mark.setFixedWidth(26)
        self.title.setFixedWidth(110)
        self.title.setStyleSheet("font-size: 15px; font-weight: 600;")
        for lab in (self.mark, self.title, self.text):
            lab.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
            lay.addWidget(lab, 1 if lab is self.text else 0)
        self.clicked.connect(lambda: job())

    def show_row(self, r: journey.Row):
        mark, colour = MARK[r.state]
        self.mark.setText(mark)
        self.mark.setStyleSheet(f"font-size: 16px; color: {colour};")
        self.title.setText(r.title)
        self.text.setText(r.text)
        self.text.setStyleSheet(f"font-size: 13px; color: {BAD if r.state == journey.PROBLEM else GRID_FG};")
        self.setAccessibleName(f"{r.title}: {r.text}")


class HomePage(QtWidgets.QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(28, 22, 28, 18)
        top = QtWidgets.QHBoxLayout()
        words = QtWidgets.QVBoxLayout()
        self.lbl_title = label(style=BIG)
        self.lbl_next = label(style=f"font-size: 14px; color: {GRID_FG};")
        words.addWidget(self.lbl_title)
        words.addWidget(self.lbl_next)
        top.addLayout(words, 1)
        self.btn_go = button("Continue", win.go_on, "Goes to the next thing to do. It plays nothing by itself.", main=True)
        top.addWidget(self.btn_go)
        outer.addLayout(top)
        outer.addSpacing(14)
        self.rows = {key: RowButton(lambda key=key: win.show_page(key)) for key in ("setup", "place", "measure", "correct", "listen")}
        for r in self.rows.values():
            outer.addWidget(r)
        outer.addSpacing(16)
        row = QtWidgets.QHBoxLayout()
        self.btn_new = button("New session", win.new_session, "Starts again at the clock check. The present session is kept.")
        self.btn_open = button("Open an earlier one...", lambda: win.guided._open_dialog(), "Take up a session of another day.")
        self.btn_report = button("Report", lambda: win.guided.make_report(), "Everything measured in this session, before and after, as a page for your browser.")
        self.btn_sim = button("", win.toggle_simulation, "Every step with simulated speakers in a simulated room, to see how it goes.\nWhat it makes is kept apart from the real corrections.")
        for b in (self.btn_new, self.btn_open, self.btn_report, self.btn_sim):
            row.addWidget(b)
        row.addStretch(1)
        outer.addLayout(row)
        self.lbl_status = label()
        outer.addWidget(self.lbl_status)
        outer.addStretch(1)

    def refresh(self):
        win, g = self.win, self.win.guided
        s = g.session
        for r in journey.rows(s, win.setup_items, win.placed, win.listening()):
            self.rows[r.key].show_row(r)
        out = next((i.value for i in win.setup_items if i.key == "out"), "")
        self.lbl_title.setText("Simulated speakers in a simulated room" if s.simulated else f"Speakers on {out}" if out and out != "none" else "Your speakers")
        self.lbl_next.setText("Next: " + win.next_text())
        idle = not g.busy()
        for b in (self.btn_new, self.btn_open, self.btn_sim):
            b.setEnabled(idle)
        self.btn_report.setEnabled(idle and any(s.usable(k) for k in ("close_left", "close_right", "spot_1", "correct", "verify")))
        self.btn_sim.setText("Leave the simulation" if s.simulated else "Try it simulated  (no sound)")
        text, colour = g.said
        self.lbl_status.setText(text)
        self.lbl_status.setStyleSheet(f"color: {colour};")


class SetupPage(QtWidgets.QWidget):
    """The front panel's device boxes again, each with what is right or wrong about it."""

    def __init__(self, win):
        super().__init__()
        self.win = win
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(28, 22, 28, 18)
        outer.addWidget(label("Set up", BIG))
        outer.addWidget(label("Remembered for next time. A device that is missing is reported, never replaced by another.", f"color: {GRID_FG};"))
        outer.addSpacing(8)
        card = QtWidgets.QFrame(objectName="card")
        card.setStyleSheet(CARD)
        card.setMaximumWidth(900)
        grid = QtWidgets.QGridLayout(card)
        grid.setContentsMargins(16, 12, 16, 12)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(1, 1)
        self.boxes, self.notes = {}, {}
        for name, source in (("out", win.cb_out), ("mic", win.cb_in), ("cal", win.cb_cal)):
            box = QtWidgets.QComboBox()
            box.setModel(source.model())  # one list: what is found by Look again appears in both
            box.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            box.setMinimumContentsLength(30)
            box.setPlaceholderText("not connected")
            self.boxes[name] = box
        self.boxes["cal"].setToolTip(win.cb_cal.toolTip())
        self.boxes["out"].activated.connect(lambda k: self._chosen(win.cb_out, k))
        self.boxes["mic"].activated.connect(lambda k: self._chosen(win.cb_in, k))
        self.boxes["cal"].activated.connect(self._cal_chosen)
        self.btn_level = button("Level check...", win.open_level, win.btn_level.toolTip())
        self.chk_excl = QtWidgets.QCheckBox("Exclusive: straight to the device, past the Windows mixer")
        self.chk_excl.clicked.connect(self._path_chosen)
        r = 0
        for key, title, widget in (("out", "Speakers", self.boxes["out"]), ("mic", "Microphone", self.boxes["mic"]), ("", "Calibration", self.boxes["cal"]),
                                   ("volume", "Volume", self.btn_level), ("mode", "Path", self.chk_excl)):
            name = QtWidgets.QLabel(title)
            name.setStyleSheet("font-weight: 600;")
            name.setFixedWidth(100)
            grid.addWidget(name, r, 0)
            grid.addWidget(widget, r, 1, QtCore.Qt.AlignLeft if key == "volume" else QtCore.Qt.Alignment())
            r += 1
            if key:
                self.notes[key] = label()
                grid.addWidget(self.notes[key], r, 1)
                r += 1
        outer.addWidget(card)
        row = QtWidgets.QHBoxLayout()
        self.btn_use = button("", self.use, main=True)
        self.btn_again = button("Look again", win.look_again, "Finds devices that were switched on or plugged in since.")
        row.addWidget(self.btn_use)
        row.addWidget(self.btn_again)
        row.addStretch(1)
        outer.addLayout(row)
        self.lbl_status = label()
        outer.addWidget(self.lbl_status)
        outer.addStretch(1)

    def _chosen(self, source, k: int):
        source.setCurrentIndex(k)
        self.win.chosen_by_hand()

    def _cal_chosen(self, k: int):
        self.win.cb_cal.setCurrentIndex(k)
        self.win._cal_chosen(k)
        self.win.refresh_setup()

    def _path_chosen(self, on: bool):
        self.win.chk_excl.setChecked(on)
        self.win.chosen_by_hand()

    def use(self):
        """Takes what is chosen as the setup and, if nothing is wrong with it, goes on."""
        self.win.chosen_by_hand()
        if ready(self.win.setup_items):
            self.win.go_on()
        else:
            self.lbl_status.setText("What is marked in red has to be put right first.")
            self.lbl_status.setStyleSheet(f"color: {BAD};")

    def refresh(self):
        win = self.win
        for name, source in (("out", win.cb_out), ("mic", win.cb_in), ("cal", win.cb_cal)):
            self.boxes[name].setCurrentIndex(source.currentIndex())
        self.chk_excl.setChecked(win.chk_excl.isChecked())
        for i in win.setup_items:
            lab = self.notes[i.key]
            lab.setText(f"{'✓' if i.status == PASS else '!' if i.status == WARNED else '✗'}  {i.text}")
            lab.setStyleSheet(f"color: {COLOUR[i.status]};")
        good = ready(win.setup_items)
        self.btn_use.setText("Go on" if good else "Use these")
        idle = not win.measuring()
        for w in (*self.boxes.values(), self.chk_excl, self.btn_again, self.btn_level):
            w.setEnabled(idle)
        self.lbl_status.setText("" if idle else "A measurement is running.")
        self.lbl_status.setStyleSheet(f"color: {DIM};")


class PlacePage(QtWidgets.QWidget):
    """The Live response window, held inside this page."""

    def __init__(self, win):
        super().__init__()
        self.win = win
        self.lay = QtWidgets.QVBoxLayout(self)
        self.lay.setContentsMargins(12, 12, 12, 8)
        row = QtWidgets.QHBoxLayout()
        words = QtWidgets.QVBoxLayout()
        words.addWidget(label("Where the speakers stand best", BIG))
        self.lbl = label(style=f"font-size: 13px; color: {GRID_FG};")
        words.addWidget(self.lbl)
        row.addLayout(words, 1)
        self.btn_on = button("", win.place_done, main=True)
        row.addWidget(self.btn_on)
        self.lay.addLayout(row)
        self.live = None

    def hold(self, live):
        """Takes the window in as a part of the page. Leaving the page hides it, which stops its noise."""
        live.setAttribute(QtCore.Qt.WA_Moved)  # a dialog would otherwise centre itself
        self.lay.addWidget(live, 1)
        self.live = live
        live.running.connect(lambda _: self.refresh())

    def refresh(self):
        win, placed = self.win, self.win.placed
        self.lbl.setText(f"Kept so far: {journey.placed_text(placed)}." if placed.get("speakers") else
                         "Move a speaker, keep each position, and compare how even the bass is. A position can cure a dip that a correction cannot.")
        self.btn_on.setText("Go on to Measure" if placed else "Skip: they stay where they are")
        name = "run" if placed.get("speakers") else ""  # green once there is something to go on with
        if self.btn_on.objectName() != name:
            self.btn_on.setObjectName(name)
            self.btn_on.setStyleSheet("font-size: 15px; padding: 9px 22px;" if name else "font-size: 13px;")
        if self.live is not None:
            self.live.btn_run.setEnabled(not win.guided.session.simulated or self.live.loop is not None)


class ListenPage(QtWidgets.QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(28, 22, 28, 18)
        outer.addWidget(label("Listen", BIG))
        self.lbl_now = label(style="font-size: 14px;")
        outer.addWidget(self.lbl_now)
        outer.addSpacing(8)
        self.lbl_how = label(style=f"font-size: 13px; color: {GRID_FG};", rich=True)
        outer.addWidget(self.lbl_how)
        outer.addSpacing(8)
        row = QtWidgets.QHBoxLayout()
        self.btn_live = button("Live correction...", win.open_live, "The switch between corrected and uncorrected sound.")
        self.btn_songs = button("Correct songs...", lambda: win.music.open_batch(), "Corrected copies of songs, and the export for Equalizer APO.")
        self.btn_view = button("View corrections...", lambda: win.music.open_viewer())
        for b in (self.btn_live, self.btn_songs, self.btn_view):
            row.addWidget(b)
        row.addStretch(1)
        outer.addLayout(row)
        outer.addStretch(1)

    def refresh(self):
        s = self.win.guided.session
        files = [s.data("correct")[side]["file"] for side in journey.SIDES] if s.usable("correct") and not s.simulated else []
        self.lbl_now.setText(f"Now: {self.win.listening()}.")
        self.lbl_how.setText(
            "This is a simulated session: its corrections are not for real speakers." if s.simulated else
            (f"This session's corrections are <b>{'</b> and <b>'.join(html.escape(f) for f in files)}</b>.<br><br>" if files else "")
            + "<b>For everything Windows plays:</b> open Correct songs, choose the two corrections, press Export for Equalizer APO, and follow the steps it shows. "
              "Then Live correction switches it on and off while music plays.<br><b>For songs as files:</b> Correct songs writes corrected copies.")
