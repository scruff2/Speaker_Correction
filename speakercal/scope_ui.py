"""The main window: a page for each job, and the oscilloscope-style front panel under Instruments.

    python -m speakercal.scope_ui
    python -m speakercal.scope_ui --mode sweep                          (start in Instruments)
    python -m speakercal.scope_ui --load captures/sync_....npz
    python -m speakercal.scope_ui --load <file> --screenshot out.png   (render and exit)

Pages
-----
Home, Set up, Place, Measure, Correct, Listen   `home_ui.py` and `measure_ui.py`, on one guided session
Instruments                                     the three modes, built here, in `music_ui.py` and in `sweep_ui.py`

Traces of the clock-synchronization test
----------------------------------------
CH1 (yellow)  signal sent to the output device, playback timebase
CH2 (cyan)    microphone recording, re-timed onto the playback timebase
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets
from scipy.signal import resample

from . import journey, setup_state, ui_common
from .graph_bar import GraphBar, page
from .names import name_fields
from .session import SyncReport, analyze, load_capture, save_capture, schedule_params
from .signals import MarkerSpec, build_sync_schedule, lin_to_db

from .ui_common import (  # noqa: F401  (STYLE and friends are re-exported for the tools)
    BAD, BG, CAPTURE_DIR, CH1, CH2, CH3, DIM, GOOD, GRID_FG, STYLE, WARN, Worker, fmt_time,
    scrollable, set_log_freq_ticks,
)

MODES = ("Clock synchronization", "Music run", "Sweep")
PAGES = (("home", "Home"), ("setup", "Set up"), ("place", "Place"), ("measure", "Measure"), ("correct", "Correct"), ("listen", "Listen"),
         ("instruments", "Instruments"))
NAV_STYLE = """
#nav { background: #0b0e11; border-right: 1px solid #2a323b; }
#nav QPushButton { background: transparent; border: none; border-radius: 4px; text-align: left; padding: 8px 10px; font-size: 13px; color: #9aa4ae; }
#nav QPushButton:hover { background: #1b2229; }
#nav QPushButton:checked { background: #22303c; color: #ffffff; font-weight: 600; }
"""


class ScopeWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("speakercal")
        self.resize(1500, 900)
        self.report: SyncReport | None = None
        self.worker: Worker | None = None
        self.pages: dict[str, QtWidgets.QWidget] = {}
        self.setup_items: list = []
        self.placed_simulated: dict = {}
        self.previous_simulated: dict = {}
        self._pair: tuple = ((), None)
        self.busy_widgets: list[QtWidgets.QWidget] = []

        left = self._build_controls()
        self.sync_plots = self._build_plots()
        self.plot_stack = QtWidgets.QStackedWidget()
        self.plot_stack.addWidget(self.sync_page)
        self.meas_stack = QtWidgets.QStackedWidget()
        self.meas_stack.addWidget(self._build_measurements())

        from .music_ui import MusicPanel

        self.music = MusicPanel(self)
        self.ctrl_stack.addWidget(self.music.controls)
        # Long device names must not widen the control column past its panel:
        # the boxes show as much of the name as fits and the list shows it all.
        for cb in left.findChildren(QtWidgets.QComboBox):
            cb.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(8)
        self._left = left
        self._left_area = left.findChild(QtWidgets.QScrollArea)
        self.plot_stack.addWidget(self.music.page)
        self.meas_stack.addWidget(self.music.meas_widget)

        from .sweep_ui import SweepPanel

        self.sweep = SweepPanel(self)
        self.ctrl_stack.addWidget(self.sweep.controls)
        self.plot_stack.addWidget(self.sweep.page)
        self.meas_stack.addWidget(self.sweep.meas_widget)

        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        split.addWidget(left)
        split.addWidget(self.plot_stack)
        self._meas_area = scrollable(self.meas_stack)
        self._meas_area.setMinimumWidth(320)
        split.addWidget(self._meas_area)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setStretchFactor(2, 0)
        split.setCollapsible(1, False)
        split.setSizes([300, 880, 320])
        self.split = split
        # The two windows that are not tied to a measurement, reachable from every mode.
        tools = self.menuBar().addMenu("&Tools")
        self.act_batch = tools.addAction("&Correct songs...")
        self.act_batch.setShortcut("Ctrl+B")
        self.act_batch.setStatusTip("Write corrected copies of several songs, each channel through its speaker's correction")
        self.act_batch.triggered.connect(lambda: self.music.open_batch())
        self.act_view = tools.addAction("&View corrections...")
        self.act_view.triggered.connect(lambda: self.music.open_viewer())
        self.act_compare = tools.addAction("Co&mpare measurements...")
        self.act_compare.triggered.connect(lambda: self.open_study("compare"))
        self.act_decay = tools.addAction("&Decay...")
        self.act_decay.triggered.connect(lambda: self.open_study("decay"))
        self.act_distortion = tools.addAction("D&istortion test...")
        self.act_distortion.triggered.connect(lambda: self.open_study("distortion"))
        self.study: dict = {}
        self.act_level = tools.addAction("L&evel check...")
        self.act_level.setShortcut("Ctrl+K")
        self.act_level.setStatusTip("Play a steady noise and watch the microphone's level, to set the volume before a measurement")
        self.act_level.triggered.connect(self.open_level)
        self.act_response = tools.addAction("Live &response...")
        self.act_response.setShortcut("Ctrl+R")
        self.act_response.setStatusTip("The frequency response redrawn while a speaker is moved, to find where it stands best")
        self.act_response.triggered.connect(lambda: self.open_study("response"))
        self.act_guided = tools.addAction("&Guided session...")
        self.act_guided.setShortcut("Ctrl+G")
        self.act_guided.setStatusTip("The whole measurement of both speakers, step by step, with a before-and-after report")
        self.act_guided.triggered.connect(lambda: self.open_study("guided"))
        tools.addSeparator()
        self.act_live = tools.addAction("&Live correction...")
        self.act_live.setShortcut("Ctrl+L")
        self.act_live.setStatusTip("Switch the correction installed in Equalizer APO on and off while music plays")
        self.act_live.triggered.connect(self.open_live)
        self.live_window = None
        self.busy_widgets += [self.btn_run, self.btn_sim, self.btn_load, self.cb_mode]
        self._refresh_devices()
        self._build_pages()

    # ----------------------------------------------------------------- pages
    def _build_pages(self):
        from .home_ui import HomePage, PlacePage, SetupPage, Strip
        from .listen_ui import ListenPage
        from .measure_ui import StepsPage

        self.guided = self._study("guided")  # holds the session; its own window stays closed until it is asked for
        self.strip = Strip(self)
        self.stack = QtWidgets.QStackedWidget()
        self.pages = {"home": HomePage(self), "setup": SetupPage(self), "place": PlacePage(self), "measure": StepsPage(self, "measure"),
                      "correct": StepsPage(self, "correct"), "listen": ListenPage(self), "instruments": self.split}
        nav = QtWidgets.QWidget(objectName="nav")
        nav.setAttribute(QtCore.Qt.WA_StyledBackground, True)
        nav.setStyleSheet(NAV_STYLE)
        nav.setFixedWidth(124)
        nl = QtWidgets.QVBoxLayout(nav)
        nl.setContentsMargins(6, 10, 6, 10)
        nl.setSpacing(2)
        self.nav: dict[str, QtWidgets.QPushButton] = {}
        for k, (key, title) in enumerate(PAGES):
            if key == "instruments":
                nl.addStretch(1)
            b = QtWidgets.QPushButton(title)
            b.setCheckable(True)
            b.setAutoExclusive(True)
            b.setShortcut(f"Ctrl+{k + 1}")
            b.setToolTip(f"Ctrl+{k + 1}")
            b.clicked.connect(lambda _=False, key=key: self.show_page(key))
            self.nav[key] = b
            nl.addWidget(b)
            self.stack.addWidget(self.pages[key])
        self.nav["home"].setChecked(True)
        whole = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(whole)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.strip)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(0)
        row.addWidget(nav)
        row.addWidget(self.stack, 1)
        lay.addLayout(row, 1)
        self.setCentralWidget(whole)
        for cb in (self.cb_out, self.cb_in):
            cb.activated.connect(lambda _: self.chosen_by_hand())
        self.chk_excl.clicked.connect(lambda _: self.chosen_by_hand())
        for cb in (self.cb_out, self.cb_in, self.cb_cal):
            cb.currentIndexChanged.connect(lambda _: self.refresh_setup())
        self.guided.changed.connect(self.refresh_page)
        self.refresh_setup()
        name_fields(self)

    def page_name(self) -> str:
        return next(key for key, w in self.pages.items() if w is self.stack.currentWidget())

    def show_page(self, key: str):
        if key == "place" and self.pages["place"].live is None:
            self.pages["place"].hold(self._study("response"))
        self.nav[key].setChecked(True)
        self.stack.setCurrentWidget(self.pages[key])
        if key == "place":
            self.pages["place"].live.show()
        self.refresh_setup()

    def refresh_page(self):
        """The strip, and the page that is open."""
        self.strip.show_items(self.setup_items, self.guided.session, self.page_name() in ("setup", "instruments"))
        w = self.stack.currentWidget()
        if w is not self.split:
            w.refresh()

    # ----------------------------------------------------------------- setup
    def remember(self, key: str, value) -> None:
        """Other windows keep their own entries in the same file: those are left as they are."""
        from .batch import load_settings, save_settings

        save_settings(self.cal_settings, {**load_settings(self.cal_settings), key: value})

    def remembered(self, key: str) -> dict:
        from .batch import load_settings

        v = load_settings(self.cal_settings).get(key)
        return v if isinstance(v, dict) else {}

    def refresh_setup(self):
        """Looks at what is connected and chosen, and shows it."""
        if not self.pages:
            return
        from . import mic_volume

        mic, cal = self.cb_in.currentText(), self.mic_cal()
        volume = mic_volume.read_or_none(mic) if mic else None
        self.setup_items = setup_state.judge(self.cb_out.currentText(), mic, cal.title if cal else "", self.chk_excl.isChecked(), self.remembered("setup"),
                                             bool(volume and volume.muted), self.remembered("volume"))
        self.refresh_page()

    def chosen_by_hand(self):
        """The devices now chosen are the ones to start with next time. A missing one is not forgotten."""
        was = self.remembered("setup")
        self.remember("setup", {"out": self.cb_out.currentText() or was.get("out", ""), "in": self.cb_in.currentText() or was.get("in", ""),
                                "exclusive": self.chk_excl.isChecked()})
        self.refresh_setup()

    def look_again(self):
        """For a device switched on or plugged in after the program was started."""
        from .audio_io import rescan

        level = self.level_window
        live = self.study.get("response")
        if self.measuring() or (level is not None and level.loop is not None) or (live is not None and live.loop is not None):
            self.guided.say("Something is playing: wait for it to finish, or stop it, and look again.", WARN)
            return
        try:
            rescan()
        except Exception as err:
            self.guided.say(f"Windows' audio devices could not be read: {err}", BAD)
            return
        self._refresh_devices()
        self.refresh_setup()

    def volume_set(self, kind: str, text: str, loud: str):
        """What the Level check found when it was stopped."""
        self.remember("volume", {"when": datetime.now().strftime("%Y-%m-%d %H:%M"), "out": self.cb_out.currentText(), "kind": kind, "text": text, "loud": loud})
        self.refresh_setup()

    def measuring(self) -> bool:
        return (self.worker is not None and self.worker.isRunning()) or self.study_running()

    # ------------------------------------------------------------ the journey
    @property
    def placed(self) -> dict:
        """What came of placing the speakers: {} if it was not done, else "skipped" or the best and the first bass unevenness."""
        return self.placed_simulated if self.guided.session.simulated else self.remembered("placed")

    def _set_placed(self, value: dict):
        if self.guided.session.simulated:
            self.placed_simulated = value
        else:
            self.remember("placed", value)

    def position_kept(self, positions):
        """The live response has one more position. The simulated ones count in a simulated session only."""
        found: dict = {}
        for p in positions:
            if p.simulated == self.guided.session.simulated:
                found.setdefault(p.speaker, []).append(p.response.score())
        speakers = {side: {"first": round(v[0].uneven_db, 2), "best": round(min(s.uneven_db for s in v), 2)} for side, v in
                    ((side, [s for s in scores if s is not None]) for side, scores in found.items()) if v}
        if speakers:
            self._set_placed({"when": datetime.now().strftime("%Y-%m-%d %H:%M"), "speakers": speakers})
            self.refresh_page()

    def place_done(self):
        if not self.placed:
            self._set_placed({"when": datetime.now().strftime("%Y-%m-%d %H:%M"), "skipped": True})
        self.show_page("measure")

    def next_job(self) -> str:
        return journey.next_job(self.guided.session, self.setup_items, self.placed)

    def next_text(self) -> str:
        s, job = self.guided.session, self.next_job()
        if job == "measure" and (key := journey.next_of(s, journey.MEASURE)):
            step = s.step(key)
            t = step.seconds
            return f"{step.title[0].lower()}{step.title[1:]}, about {f'{t:.0f} s' if t < 90 else f'{t / 60:.0f} minutes'} of sound"
        if job == "listen":
            mine = self.listen_now().mine
            return ("that was all of it; leave the simulation for the real thing" if s.simulated else "listen, with the correction and without it") if mine else \
                "install the correction and listen"
        return {"setup": "set up what you measure with", "place": "find where the speakers stand best",
                "correct": "check the corrections, before and after" if s.usable("correct") else "make the corrections"}.get(job, "")

    def go_on(self):
        self.show_page(self.next_job())

    def new_session(self):
        self.guided.begin(simulated=self.guided.session.simulated)
        self.refresh_page()

    def toggle_simulation(self):
        """Into a simulated session, or back to the real one that was open before."""
        g = self.guided
        if g.busy():
            return
        if g.session.simulated:
            g.open_latest()
        else:
            self.placed_simulated, self.previous_simulated = {}, {}
            g.begin(simulated=True)
        live = self.study.get("response")
        if live is not None:
            live.stop()
        self.refresh_setup()

    def make_corrections(self):
        self.show_page("correct")
        self.pages["correct"].run("correct")

    def open_reflections(self):
        g = self.guided
        g.key = "walls"
        g.refresh()
        self.open_study("guided")

    # ---------------------------------------------------------------- listening
    def apo_dir(self) -> Path | None:
        """Equalizer APO's config folder. Simulated sessions have a pretend one among their own files."""
        from .apo_install import pretend_folder
        from .apo_live import find_config_dir

        s = self.guided.session
        if not s.simulated:
            return find_config_dir()
        return pretend_folder(s.folder.parent.parent)

    def session_pair(self) -> tuple | None:
        """The session's two corrections. Read again only when their files change."""
        from .correct import Correction

        s = self.guided.session
        if not s.usable("correct"):
            return None
        paths = [s.corrections / s.data("correct")[side]["file"] for side in journey.SIDES]
        try:
            key = tuple((str(p), p.stat().st_mtime_ns) for p in paths)
            if key != self._pair[0]:
                self._pair = (key, tuple(Correction.load(p) for p in paths))
        except (OSError, ValueError, KeyError):
            return None
        return self._pair[1]

    def listen_now(self):
        """How the correction stands for the speakers this session measured, or for the chosen ones before it has."""
        from . import apo_install
        from .mic_volume import playing_to

        s = self.guided.session
        pair = self.session_pair()
        if s.simulated:
            device = "Speakers (Simulated speakers)"
            return apo_install.look(self.apo_dir(), device, pair, True, device)
        # The session's own speakers: its correction is not for others that happen to be chosen now.
        device = (s.equipment.get("out") if pair else "") or self.cb_out.currentText() or self.remembered("setup").get("out", "")
        return apo_install.look(self.apo_dir(), device, pair, apo_install.attached(device) if device else None, playing_to())

    def previous_of(self, device: str) -> str:
        """The correction these speakers had before the present one."""
        kept = self.previous_simulated if self.guided.session.simulated else self.remembered("previous")
        return kept.get(setup_state.plain(device), "")

    def remember_previous(self, device: str, stem: str):
        if self.guided.session.simulated:
            self.previous_simulated = {setup_state.plain(device): stem}
        else:
            self.remember("previous", {**self.remembered("previous"), setup_state.plain(device): stem})

    def listening(self) -> str:
        """The same in a few words, for Home."""
        try:
            now = self.listen_now()
        except OSError:
            return "Equalizer APO's settings could not be read"
        if now.folder is None:
            return "Equalizer APO is not installed: songs can be corrected as files"
        if now.live is None:
            return "ready to be installed" if self.session_pair() else "no correction installed"
        name = f"this session's correction, {now.live.stem}," if now.mine else now.live.stem
        return f"{name} is {'on' if now.on else 'switched to uncorrected'}" + ("; Equalizer APO is not attached to these speakers" if now.attached is False else "")

    def open_level(self):
        """The level check: a steady noise and a live meter, on the devices chosen here."""
        if (self.worker is not None and self.worker.isRunning()) or self.study_running():
            self._status("A measurement is running: wait for it to finish", WARN)
            if not self.guided.busy():  # its own messages tell how far it is
                self.guided.say("Something is playing: stop it, or wait for it to finish, before the level check.", WARN)
            return
        from .level_ui import LevelCheckWindow

        if self.level_window is None:
            self.level_window = LevelCheckWindow(self)
        self.level_window.show()
        self.level_window.raise_()
        self.level_window.activateWindow()

    def _study(self, which: str):
        """The windows that look further into sweeps: compare, decay, distortion. Each is kept once it has been made."""
        if which not in self.study:
            if which == "compare":
                from .compare_ui import CompareWindow as Window
            elif which == "decay":
                from .decay_ui import DecayWindow as Window
            elif which == "response":
                from .live_response_ui import LiveResponseWindow as Window
            elif which == "guided":
                from .guided_ui import GuidedWindow as Window
            else:
                from .distortion_ui import DistortionWindow as Window
            self.study[which] = Window(self)
            name_fields(self.study[which])
        return self.study[which]

    def open_study(self, which: str):
        """Shows one of them. The live response is a part of the Place page."""
        if which == "response":
            self.show_page("place")
            return self.study["response"]
        w = self._study(which)
        if which in ("compare", "decay") and self.sweep.report is not None and not w.traces:
            w.add_from_screen()
        w.show()
        w.raise_()
        w.activateWindow()
        return w

    def study_running(self) -> bool:
        """Whether one of those windows is measuring just now: the devices are then taken."""
        return any(which in self.study and self.study[which].busy() for which in ("distortion", "guided", "response"))

    def closeEvent(self, event):
        if self.guided.busy():  # not in the middle of a sound: it closes by itself after this one
            self.guided.stop = True
            self.guided.say("Closing after this sound ...", WARN)
            self.guided.worker.finished.connect(self.close)
            event.ignore()
            return
        for key in ("measure", "correct"):
            if self.pages[key].loader is not None:
                self.pages[key].loader.wait()
        if "response" in self.study:
            self.study["response"].close()  # it may be playing its noise
        super().closeEvent(event)

    def open_live(self):
        """The switch for the correction installed in Equalizer APO. It is a window of its own, not owned
        by this one, so it stays up when the front panel is minimised."""
        from .apo_live_ui import LiveCorrectionWindow

        if self.live_window is None:
            self.live_window = LiveCorrectionWindow(ui_common.SETTINGS)
        self.live_window.show()
        self.live_window.raise_()
        self.live_window.activateWindow()

    def showEvent(self, event):
        super().showEvent(event)
        # Widths are only final once the style sheet has been applied, which
        # happens when the window is shown.
        QtCore.QTimer.singleShot(0, self._fit_side_panels)

    def _fit_side_panels(self) -> None:
        """Make each side panel wide enough for its widest page plus its scroll bar."""
        for holder, area in ((self._left, self._left_area), (self._meas_area, self._meas_area)):
            inner = area.widget()
            inner.ensurePolished()
            need = inner.minimumSizeHint().width() + area.verticalScrollBar().sizeHint().width() + 8
            holder.setMinimumWidth(max(holder.minimumWidth(), need))

    def set_mode(self, index: int) -> None:
        """0 = clock synchronization, 1 = music run, 2 = sweep."""
        if self.cb_mode.currentIndex() != index:
            self.cb_mode.setCurrentIndex(index)
        for stack in (self.ctrl_stack, self.plot_stack, self.meas_stack):
            stack.setCurrentIndex(index)
        if self.pages:
            self.show_page("instruments")

    # ---------------------------------------------------------------- panels
    def _build_controls(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)

        mode = QtWidgets.QGroupBox("Mode")
        ml = QtWidgets.QVBoxLayout(mode)
        self.cb_mode = QtWidgets.QComboBox()
        self.cb_mode.addItems(MODES)
        self.cb_mode.currentIndexChanged.connect(self.set_mode)
        ml.addWidget(self.cb_mode)
        lay.addWidget(mode)

        dev = QtWidgets.QGroupBox("Devices")
        f = QtWidgets.QFormLayout(dev)
        self.cb_out = QtWidgets.QComboBox()
        self.cb_in = QtWidgets.QComboBox()
        self.cb_chan = QtWidgets.QComboBox()
        self.cb_chan.addItems(["Left (0)", "Right (1)"])
        self.chk_excl = QtWidgets.QCheckBox("WASAPI exclusive")
        self.chk_excl.setChecked(True)
        f.addRow("Output", self.cb_out)
        f.addRow("Channel", self.cb_chan)
        f.addRow("Input", self.cb_in)
        self.cb_cal = QtWidgets.QComboBox()
        self.cb_cal.setToolTip(
            "The calibration file of the microphone on Input. Its curve is taken out of every sweep and music\n"
            "run, so that what is measured is the sound and not the microphone. The clock check does not use it.\n"
            "0 deg: the file for the microphone pointed at the speaker. 90 deg: for the microphone pointed at\n"
            "the ceiling. Use the one that matches how the microphone stands.\n"
            "Files are looked for in the Microphone folder; Browse... takes one from anywhere.")
        f.addRow("Mic cal", self.cb_cal)
        f.addRow("", self.chk_excl)
        self.btn_level = QtWidgets.QPushButton("Level check...")
        self.btn_level.setToolTip(
            "Plays a steady noise on Output and shows the microphone's level live, until stopped: for setting\n"
            "the volume of the amplifier or speaker before a measurement. It says what a sweep at the same\n"
            "level would achieve.")
        self.btn_level.clicked.connect(self.open_level)
        f.addRow("", self.btn_level)
        self.level_window = None
        lay.addWidget(dev)
        self.cal_settings = ui_common.SETTINGS
        self._cal_busy = False
        self.cb_in.currentIndexChanged.connect(lambda _: self._pick_cal_for_input())
        self.cb_cal.activated.connect(self._cal_chosen)

        # Mode-specific controls live in a stack; page 0 is the clock test.
        self.ctrl_stack = QtWidgets.QStackedWidget()
        page = QtWidgets.QWidget()
        pl = QtWidgets.QVBoxLayout(page)
        pl.setContentsMargins(0, 0, 0, 0)
        self.ctrl_stack.addWidget(page)
        lay.addWidget(self.ctrl_stack)

        sig = QtWidgets.QGroupBox("Stimulus")
        f = QtWidgets.QFormLayout(sig)
        self.sp_fs = QtWidgets.QComboBox()
        self.sp_fs.addItems(["48000", "44100", "96000"])
        self.sp_n = QtWidgets.QSpinBox(minimum=3, maximum=600, value=12)
        self.sp_int = QtWidgets.QDoubleSpinBox(minimum=0.6, maximum=10.0, value=1.0, singleStep=0.2, suffix=" s")
        self.sp_tone = QtWidgets.QDoubleSpinBox(minimum=50, maximum=10000, value=997, decimals=0, suffix=" Hz")
        self.sp_tlev = QtWidgets.QDoubleSpinBox(minimum=-60, maximum=-3, value=-20, decimals=0, suffix=" dBFS")
        self.sp_mlev = QtWidgets.QDoubleSpinBox(minimum=-60, maximum=-3, value=-12, decimals=0, suffix=" dBFS")
        f.addRow("Sample rate", self.sp_fs)
        f.addRow("Markers", self.sp_n)
        f.addRow("Marker spacing", self.sp_int)
        f.addRow("Tone", self.sp_tone)
        f.addRow("Tone level", self.sp_tlev)
        f.addRow("Marker level", self.sp_mlev)
        pl.addWidget(sig)

        acq = QtWidgets.QGroupBox("Acquire")
        v = QtWidgets.QVBoxLayout(acq)
        self.btn_run = QtWidgets.QPushButton("SINGLE  (play and record)")
        self.btn_run.setObjectName("run")
        self.btn_sim = QtWidgets.QPushButton("Simulated chain")
        self.btn_load = QtWidgets.QPushButton("Load capture...")
        self.sp_ppm = QtWidgets.QDoubleSpinBox(minimum=-500, maximum=500, value=35, decimals=1, suffix=" ppm")
        v.addWidget(self.btn_run)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.btn_sim)
        row.addWidget(self.sp_ppm)
        v.addLayout(row)
        v.addWidget(self.btn_load)
        pl.addWidget(acq)

        view = QtWidgets.QGroupBox("Display")
        f = QtWidgets.QFormLayout(view)
        self.cb_map = QtWidgets.QComboBox()
        self.cb_map.addItems(["CH2: linear clock fit", "CH2: piecewise through markers", "CH2: offset only (no drift fix)"])
        self.chk_auto = QtWidgets.QCheckBox("Auto-scale CH2 to CH1")
        self.chk_auto.setChecked(True)
        f.addRow(self.cb_map)
        f.addRow(self.chk_auto)
        pl.addWidget(view)
        pl.addStretch(1)

        lay.addStretch(1)
        self.lbl_status = QtWidgets.QLabel("Idle")
        self.lbl_status.setObjectName("status")
        self.lbl_status.setWordWrap(True)

        # The controls scroll if the window is too short for them; the status
        # line stays outside the scroll area so it is always visible.
        outer = QtWidgets.QWidget()
        ol = QtWidgets.QVBoxLayout(outer)
        ol.setContentsMargins(0, 0, 0, 6)
        ol.addWidget(scrollable(w), 1)
        outer.setMinimumWidth(300)
        self.lbl_status.setContentsMargins(10, 0, 6, 0)
        ol.addWidget(self.lbl_status)

        self.btn_run.clicked.connect(self.run_capture)
        self.btn_sim.clicked.connect(self.run_sim)
        self.btn_load.clicked.connect(self.load_dialog)
        self.cb_map.currentIndexChanged.connect(lambda _: self._draw_waveform())
        self.chk_auto.toggled.connect(lambda _: self._draw_waveform())
        return outer

    def _build_plots(self) -> QtWidgets.QWidget:
        pg.setConfigOptions(antialias=True, background=BG, foreground=GRID_FG)
        glw = pg.GraphicsLayoutWidget()
        glw.ci.layout.setRowStretchFactor(0, 5)
        glw.ci.layout.setRowStretchFactor(1, 4)
        glw.ci.layout.setRowStretchFactor(2, 4)

        def plot(row, col, title, xl, yl, colspan=1):
            p = glw.addPlot(row=row, col=col, colspan=colspan)
            p.setTitle(title, color="#d6dde4", size="10pt")
            p.setLabel("bottom", xl)
            p.setLabel("left", yl)
            p.showGrid(x=True, y=True, alpha=0.25)
            # Keep the stated unit; no automatic "x0.001" rescaling of the axis.
            for side in ("left", "bottom"):
                p.getAxis(side).enableAutoSIPrefix(False)
            return p

        self.p_wave = plot(0, 0, "", "time on playback clock (s)", "amplitude (FS)", colspan=2)
        self.p_wave.setDownsampling(auto=True, mode="peak")
        self.p_wave.setClipToView(True)
        self.c_ch1 = self.p_wave.plot(pen=pg.mkPen(CH1, width=1), name="CH1 played")
        self.c_ch2 = self.p_wave.plot(pen=pg.mkPen(CH2, width=1), name="CH2 recorded")
        self.cur_a = pg.InfiniteLine(angle=90, movable=True, pen=pg.mkPen("#ffffff", style=QtCore.Qt.DashLine),
                                     label="A", labelOpts={"position": 0.95, "color": "#ffffff"})
        self.cur_b = pg.InfiniteLine(angle=90, movable=True, pen=pg.mkPen("#ff8ad8", style=QtCore.Qt.DashLine),
                                     label="B", labelOpts={"position": 0.95, "color": "#ff8ad8"})
        for c in (self.cur_a, self.cur_b):
            self.p_wave.addItem(c)
            c.sigPositionChanged.connect(self._update_cursors)
        self.marker_ticks: list[pg.InfiniteLine] = []

        self.p_res = plot(1, 0, "Marker timing residual", "time (s)", "residual (us)")
        self.c_res = self.p_res.plot(pen=pg.mkPen(CH2, width=1), symbol="o", symbolSize=6, symbolBrush=CH2, symbolPen=None,
                                     name="residual")
        self.p_res.addLine(y=0, pen=pg.mkPen(DIM))
        self.bad_regions: list[pg.LinearRegionItem] = []

        self.p_ph = plot(1, 1, "Tone phase vs time", "time (s)", "phase (deg)")
        self.p_ph.addLegend(offset=(-8, 8), labelTextSize="8pt")
        self.c_ph0 = self.p_ph.plot(pen=pg.mkPen(DIM, width=1, style=QtCore.Qt.DashLine), symbol="x", symbolSize=6,
                                    symbolPen=DIM, name="offset only")
        self.c_ph1 = self.p_ph.plot(pen=pg.mkPen(CH2, width=1), symbol="o", symbolSize=5, symbolBrush=CH2,
                                    symbolPen=None, name="linear fit")
        self.c_ph2 = self.p_ph.plot(pen=pg.mkPen(CH3, width=1), symbol="t", symbolSize=6, symbolBrush=CH3,
                                    symbolPen=None, name="piecewise")

        self.p_eye = plot(2, 0, "Marker overlay (spread = jitter)",
                          "time from marker centre (us)", "amplitude (FS)")
        self.eye_curves: list[pg.PlotDataItem] = []

        self.p_fft = plot(2, 1, "Spectrum, first tone segment", "frequency (Hz)", "level (dBFS)")
        self.p_fft.setLogMode(x=True, y=False)
        set_log_freq_ticks(self.p_fft)
        self.c_fft = self.p_fft.plot(pen=pg.mkPen(CH2, width=1), name="CH2")

        def about():
            info = self.report.info if self.report else {}
            saved = info.get("saved_to") or info.get("loaded_from")
            return Path(saved).stem if saved else info.get("source", "")

        self.graphs = GraphBar(about)
        self.graphs.add(self.p_wave, "Traces", x="s", y="", digits=4, view=glw, cursors=(self.cur_a, self.cur_b))
        self.graphs.add(self.p_res, "Timing residual", x="s", y="us", digits=2, view=glw)
        self.graphs.add(self.p_ph, "Tone phase", x="s", y="deg", digits=2, view=glw)
        self.graphs.add(self.p_eye, "Marker overlay", x="us", y="", digits=4, view=glw)
        self.graphs.add(self.p_fft, "Spectrum", y="dBFS", view=glw)
        self.sync_page = page(glw, self.graphs)
        return glw

    def _build_measurements(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)

        self.meas: dict[str, QtWidgets.QLabel] = {}

        def group(title, rows):
            g = QtWidgets.QGroupBox(title)
            f = QtWidgets.QFormLayout(g)
            f.setLabelAlignment(QtCore.Qt.AlignLeft)
            for key, label in rows:
                v = QtWidgets.QLabel("--")
                v.setObjectName("value")
                v.setAlignment(QtCore.Qt.AlignRight)
                v.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
                self.meas[key] = v
                f.addRow(label, v)
            lay.addWidget(g)

        group("Clock", [
            ("drift", "Drift (rec vs play)"),
            ("offset", "Start offset"),
            ("resid", "Residual rms / pk"),
            ("disc", "Discontinuities"),
            ("markers", "Markers found"),
            ("snr", "Marker SNR min / med"),
        ])
        group("Stream integrity", [
            ("integ", "Audio intact"),
            ("match", "Marker match min / med"),
            ("jump", "Tone jumps med / max"),
            ("wobble", "Tone wobble, max (room)"),
        ])
        self.meas["integ"].setToolTip("Whether the audio that was sent arrived intact. Timing alone cannot tell:\n"
                                      "a stream that loses buffers can still give perfect timing figures.\n"
                                      "PASS needs a median marker match of 0.90 or more and median tone jumps of 10 % or less.")
        self.meas["match"].setToolTip("How closely each recorded marker resembles the others, 1 = identical.\n"
                                      "A stream that loses buffers damages each marker differently.")
        self.meas["jump"].setToolTip("Change of the tone's amplitude and phase between steps 10 ms apart, after the\n"
                                     "room has settled. An intact stream changes smoothly; lost or repeated buffers jump.")
        self.meas["wobble"].setToolTip("Total variation of the tone within a segment, slow changes included.\n"
                                       "Not a stream fault: above 10 % something in the room was probably moving.")
        group("Tone phase span", [
            ("ph0", "Offset only"),
            ("ph1", "Linear fit"),
            ("ph2", "Piecewise"),
        ])
        group("Levels", [
            ("peak", "CH2 peak"),
            ("noise", "CH2 noise floor"),
            ("tone", "CH2 tone level"),
            ("clip", "Clipping"),
        ])
        group("Streams", [
            ("fs", "fs play / rec"),
            ("mode", "Mode out / in"),
            ("flags", "Over / underruns"),
            ("src", "Source"),
        ])
        group("Cursors (CH timebase)", [
            ("ca", "A"),
            ("cb", "B"),
            ("dt", "dt"),
            ("inv", "1/dt"),
        ])
        lay.addStretch(1)
        return w

    # --------------------------------------------------------------- devices
    def _refresh_devices(self):
        try:
            from .audio_io import list_devices

            devs = list_devices()
        except Exception as err:
            self._status(f"Audio devices unavailable: {err}", BAD)
            devs = []
        self.devices = devs
        self.cb_out.clear()
        self.cb_in.clear()
        for d in devs:
            if d.max_out > 0:
                self.cb_out.addItem(d.name, d)
            if d.max_in > 0:
                self.cb_in.addItem(d.name, d)
        # What was chosen by hand last time. One of these that is missing leaves its box empty: another in its place would go unnoticed.
        # The first time: Windows' own playback device, and the measurement microphone, else the stand-in used before it arrived.
        from .apo_live_ui import default_output_name

        was = self.remembered("setup")
        names = [[cb.itemText(i) for i in range(cb.count())] for cb in (self.cb_out, self.cb_in)]
        self.cb_out.setCurrentIndex(setup_state.choose(names[0], was.get("out", ""), default=default_output_name()))
        umik = next((v for v in names[1] if "umik" in v.lower()), "")
        self.cb_in.setCurrentIndex(setup_state.choose(names[1], umik or was.get("in", ""), ("umik", "fifine")))
        if "exclusive" in was:
            self.chk_excl.setChecked(bool(was["exclusive"]))
        self._fill_calibrations()

    # ------------------------------------------------------------------ microphone calibration
    def _fill_calibrations(self, extra=None):
        """List the calibration files found, then choose the one that goes with the input device."""
        from .mic_cal import find_calibrations

        self._cal_busy = True
        self.cb_cal.clear()
        self.cb_cal.addItem("None (uncalibrated)", None)
        cals = find_calibrations()
        if extra is not None and all(Path(c.path) != Path(extra.path) for c in cals):
            cals.append(extra)
        for c in cals:
            self.cb_cal.addItem(c.title, c)
            self.cb_cal.setItemData(self.cb_cal.count() - 1, c.path, QtCore.Qt.ToolTipRole)
        self.cb_cal.addItem("Browse...", "browse")
        self._cal_busy = False
        self._pick_cal_for_input()

    def _pick_cal_for_input(self):
        """The calibration last used with this input device; failing that a UMIK's 0-degree file, else none."""
        if self._cal_busy or self.cb_cal.count() == 0:
            return
        from .batch import load_settings
        from .mic_cal import default_for_device

        name = self.cb_in.currentText()
        cals = [self.cb_cal.itemData(i) for i in range(self.cb_cal.count())]
        by_name = load_settings(self.cal_settings).get("mic_cal", {})
        known = setup_state.find(name, list(by_name)) if name else None  # also from another USB port
        remembered = None if known is None else list(by_name.values())[known]
        index = 0
        if remembered is not None:
            index = next((i for i, c in enumerate(cals) if hasattr(c, "path") and Path(c.path) == Path(remembered)), 0)
        else:
            want = default_for_device(name, [c for c in cals if hasattr(c, "path")])
            index = 0 if want is None else next(
                (i for i, c in enumerate(cals) if hasattr(c, "path") and Path(c.path) == Path(want.path)), 0)
        self.cb_cal.setCurrentIndex(index)

    def _cal_chosen(self, index: int):
        from .batch import load_settings, save_settings
        from .mic_cal import load_calibration

        if self.cb_cal.itemData(index) == "browse":
            from .mic_cal import MIC_DIR

            start = str(MIC_DIR if MIC_DIR.is_dir() else CAPTURE_DIR.parent)
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Microphone calibration file", start,
                                                            "Calibration files (*.txt *.cal *.csv *.frd);;All files (*)")
            if not path:
                self._pick_cal_for_input()
                return
            try:
                cal = load_calibration(Path(path))
            except ValueError as err:
                self._status(f"Mic cal: {err}", BAD)
                self._pick_cal_for_input()
                return
            self._cal_busy = True
            self._fill_calibrations(extra=cal)
            self._cal_busy = False
            index = next(i for i in range(self.cb_cal.count())
                         if hasattr(self.cb_cal.itemData(i), "path") and Path(self.cb_cal.itemData(i).path) == Path(path))
            self.cb_cal.setCurrentIndex(index)
        cal = self.cb_cal.itemData(index)
        settings = load_settings(self.cal_settings)
        settings.setdefault("mic_cal", {})[self.cb_in.currentText()] = cal.path if hasattr(cal, "path") else ""
        save_settings(self.cal_settings, settings)

    def mic_cal(self):
        """The calibration chosen for the next run, or None."""
        cal = self.cb_cal.currentData()
        return cal if hasattr(cal, "to_info") else None

    def spl_scale(self, mic=None):
        """What the microphone's level stands for in dB SPL at its present volume in Windows, or None."""
        from .batch import load_settings
        from .spl import for_device

        mic = mic or self.mic_cal()
        return for_device(self.cb_in.currentText(), mic.sens_db if mic else None, self.chk_excl.isChecked(),
                          load_settings(self.cal_settings))

    def mic_info(self, mic=None) -> dict:
        """What a run's info keeps about the microphone: its calibration (the chosen one, or `mic`) and its dB SPL scale."""
        from . import mic_cal, spl

        mic = mic or self.mic_cal()
        scale = self.spl_scale(mic)
        return {**({mic_cal.INFO_KEY: mic.to_info()} if mic is not None else {}),
                **({spl.INFO_KEY: scale.to_info()} if scale is not None else {})}

    # ------------------------------------------------------------------ jobs
    def _stimulus(self):
        spec = MarkerSpec(level_dbfs=self.sp_mlev.value())
        fs = int(self.sp_fs.currentText())
        kw = dict(n_markers=self.sp_n.value(), interval=self.sp_int.value(),
                  tone_hz=self.sp_tone.value(), tone_level_dbfs=self.sp_tlev.value())
        sched = build_sync_schedule(fs=fs, marker_spec=spec, **kw)
        params = schedule_params(fs, kw["n_markers"], kw["interval"], kw["tone_hz"], kw["tone_level_dbfs"], spec)
        return sched, params

    def _start(self, job, message, on_ok=None):
        """Run `job` on a worker thread; `on_ok` receives its result on the GUI thread."""
        if self.worker is not None and self.worker.isRunning():
            return
        if self.study_running():
            self._status("Another window is measuring: wait for it to finish", WARN)
            return
        for b in self.busy_widgets:
            b.setEnabled(False)
        self._status(message, WARN)
        self.worker = Worker(job, self)
        self.worker.ok.connect(on_ok or self._on_report)
        self.worker.failed.connect(self._on_fail)
        self.worker.progress.connect(lambda text: self._status(text, WARN))
        self.worker.finished.connect(lambda: [b.setEnabled(True) for b in self.busy_widgets])
        self.worker.start()

    def run_capture(self):
        out_dev, in_dev = self.cb_out.currentData(), self.cb_in.currentData()
        if out_dev is None or in_dev is None:
            self._status("Select an output and an input device", BAD)
            return
        try:
            sched, params = self._stimulus()
        except ValueError as err:
            self._status(f"Stimulus: {err}", BAD)
            return
        chan = self.cb_chan.currentIndex()
        excl = self.chk_excl.isChecked()

        def job():
            from .audio_io import play_record

            fs_rec = int(in_dev.default_fs)
            cap = play_record(out_dev, in_dev, sched.samples, sched.fs, fs_rec, out_channel=chan, prefer_exclusive=excl)
            info = {"source": "hardware", "out_device": cap.out_device, "in_device": cap.in_device,
                    "out_mode": cap.out_mode, "in_mode": cap.in_mode, "stream_flags": cap.flags(), "events": cap.events}
            rep = analyze(sched, cap.rec, fs_rec, info)
            rep.info["saved_to"] = str(save_capture(CAPTURE_DIR, params, cap.rec, fs_rec, rep.summary(), info))
            return rep

        self._start(job, f"ACQUIRING  {sched.duration:.1f} s ...")

    def run_sim(self):
        try:
            sched, params = self._stimulus()
        except ValueError as err:
            self._status(f"Stimulus: {err}", BAD)
            return
        ppm = self.sp_ppm.value()

        def job():
            from .sim import simulate_chain

            rec, truth = simulate_chain(sched.samples, sched.fs, sched.fs, ppm=ppm)
            return analyze(sched, rec, sched.fs, {"source": f"simulation, {ppm:+.1f} ppm"})

        self._start(job, "Simulating ...")

    def load_dialog(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load capture", str(CAPTURE_DIR), "Captures (*.npz)")
        if path:
            self.load_path(Path(path))

    def load_path(self, path: Path, blocking: bool = False):
        """Open a saved capture of either kind and switch to the matching mode."""
        with np.load(path, allow_pickle=False) as d:
            is_music = "music" in d.files
            is_sweep = "sweep_spec" in d.files
            if "match_spec" in d.files:
                self._status(f"{path.name} is a song match, which speakercal no longer reads", BAD)
                return
            if "distortion_spec" in d.files:
                self._status(f"{path.name} is a distortion test: it is made and read with the distortion command", BAD)
                return
        if is_sweep:
            self.set_mode(2)
            self.sweep.load_path(path, blocking)
            return
        if is_music:
            self.set_mode(1)
            self.music.load_path(path, blocking)
            return
        self.set_mode(0)
        if blocking:
            self._on_report(load_capture(path))
        else:
            self._start(lambda: load_capture(path), f"Loading {path.name} ...")

    # --------------------------------------------------------------- display
    def _status(self, text, color=GRID_FG):
        self.lbl_status.setText(text)
        self.lbl_status.setStyleSheet(f"color: {color};")

    def _on_fail(self, message):
        self._status(message, BAD)

    def _set(self, key, text, color=None):
        lab = self.meas[key]
        lab.setText(text)
        lab.setStyleSheet(f"color: {color};" if color else "")

    def _on_report(self, rep: SyncReport):
        self.report = rep
        # The readouts are about to hold real values, which can be wider than the placeholders were.
        QtCore.QTimer.singleShot(0, self._fit_side_panels)
        s = rep.summary()
        c = rep.clock
        info = rep.info

        resid_color = GOOD if s["resid_rms_us"] < 5 else (WARN if s["resid_rms_us"] < 20 else BAD)
        self._set("drift", f"{s['drift_ppm']:+.2f} ppm")
        self._set("offset", f"{s['start_offset_ms']:.3f} ms")
        self._set("resid", f"{s['resid_rms_us']:.2f} / {s['resid_peak_us']:.2f} us", resid_color)
        sizes = s.get("discontinuity_samples", [])
        self._set("disc", str(s["discontinuities"]) + (f"  ({', '.join(f'{v:+.1f}' for v in sizes)} samples)" if sizes else ""),
                  GOOD if s["discontinuities"] == 0 else BAD)
        found_all = s["markers_found"] == s["markers_total"]
        self._set("markers", f"{s['markers_found']} / {s['markers_total']}", GOOD if found_all else BAD)
        self._set("snr", f"{s['marker_snr_db_min']:.1f} / {s['marker_snr_db_median']:.1f} dB")
        integ = rep.integrity
        if integ is None or integ.ok is None:
            self._set("integ", "not measurable", WARN)
        else:
            self._set("integ", "PASS" if integ.ok else "FAIL", GOOD if integ.ok else BAD)
        if integ is not None and np.isfinite(integ.match_min):
            note = "" if integ.staggered else "  (not staggered)"
            # A single low marker with a good median is one disturbed marker, not a stream fault.
            colour = BAD if not integ.match_ok else (GOOD if integ.match_min >= 0.9 else WARN)
            self._set("match", f"{integ.match_min:.3f} / {integ.match_median:.3f}{note}", colour)
        else:
            self._set("match", "-")
        if integ is not None and np.isfinite(integ.jump_median):
            self._set("jump", f"{min(integ.jump_median, 999.0):.1f} / {min(integ.jump_max, 999.0):.1f} %",
                      GOOD if integ.jump_ok else BAD)
            self._set("wobble", f"{min(integ.wobble_max, 999.0):.1f} %", None if integ.room_still else WARN)
        else:
            self._set("jump", "tone too short", WARN)
            self._set("wobble", "tone too short", WARN)
        self._set("ph0", f"{s['phase_span_before_deg']:.2f} deg")
        self._set("ph1", f"{s['phase_span_after_deg']:.2f} deg")
        self._set("ph2", f"{s['phase_span_after_piecewise_deg']:.2f} deg")
        self._set("peak", f"{s['rec_peak_dbfs']:.1f} dBFS")
        self._set("noise", f"{s['rec_noise_dbfs']:.1f} dBFS")
        self._set("tone", f"{float(np.median(rep.tone_level_dbfs)):.2f} dBFS")
        self._set("clip", "CLIPPED" if s["clipped"] else "none", BAD if s["clipped"] else GOOD)
        self._set("fs", f"{s['fs_play_hz']} / {s['fs_rec_hz']} Hz")
        self._set("mode", f"{info.get('out_mode', '-')} / {info.get('in_mode', '-')}",
                  WARN if "shared" in (info.get("out_mode"), info.get("in_mode")) else None)
        fl = info.get("stream_flags")
        if fl:
            n = fl["input_overflow"] + fl["output_underflow"] + fl["other"]
            self._set("flags", f"{fl['input_overflow']} / {fl['output_underflow']}", GOOD if n == 0 else BAD)
        else:
            self._set("flags", "-")
        src = info.get("source", "-")
        if "loaded_from" in info:
            src = f"{src} (file)"
        self._set("src", src)

        t_m = rep.hits.t_play
        # residual
        self.c_res.setData(t_m, c.resid_s * 1e6)
        for r in self.bad_regions:
            self.p_res.removeItem(r)
        self.bad_regions = []
        for k in c.bad_intervals:
            reg = pg.LinearRegionItem([t_m[k], t_m[k + 1]], movable=False, brush=pg.mkBrush(255, 90, 90, 60))
            self.p_res.addItem(reg)
            self.bad_regions.append(reg)
        # phase
        self.c_ph0.setData(rep.tone_t, rep.phase_before_deg)
        self.c_ph1.setData(rep.tone_t, rep.phase_after_deg)
        self.c_ph2.setData(rep.tone_t, rep.phase_after_pw_deg)

        self._draw_eye()
        self._draw_fft()
        self._draw_waveform(reset_view=True)

        if len(t_m) >= 2:
            self.cur_a.setValue(t_m[0])
            self.cur_b.setValue(t_m[1])
        self._update_cursors()
        self.graphs.fresh()
        saved = info.get("saved_to") or info.get("loaded_from") or ""
        self._status("Done" + (f"\n{Path(saved).name}" if saved else ""), GOOD)

    def _draw_waveform(self, reset_view: bool = False):
        rep = self.report
        if rep is None:
            return
        fs = rep.schedule.fs
        ch1 = rep.schedule.samples
        mode = self.cb_map.currentIndex()
        ch2 = (rep.aligned, rep.aligned_pw, rep.naive)[mode]
        gain = 1.0
        if self.chk_auto.isChecked():
            p2 = float(np.max(np.abs(ch2))) or 1.0
            gain = float(np.max(np.abs(ch1))) / p2
        t = np.arange(len(ch1)) / fs
        self.c_ch1.setData(t, ch1)
        self.c_ch2.setData(t, ch2 * gain)
        label = ("linear clock fit", "piecewise", "offset only")[mode]
        self.p_wave.setTitle(
            f"<span style='color:{CH1}'>CH1 played</span> &nbsp; "
            f"<span style='color:{CH2}'>CH2 recorded ({label}) x{gain:.2f}, {lin_to_db(gain):+.1f} dB</span>",
            size="10pt")
        for tick in self.marker_ticks:
            self.p_wave.removeItem(tick)
        self.marker_ticks = []
        for tm in rep.hits.t_play:
            tick = pg.InfiniteLine(pos=tm, angle=90, movable=False, pen=pg.mkPen("#3b4650", width=1))
            tick.setZValue(-10)
            self.p_wave.addItem(tick)
            self.marker_ticks.append(tick)
        if reset_view:
            self.p_wave.enableAutoRange()

    def _draw_eye(self):
        rep = self.report
        for c in self.eye_curves:
            self.p_eye.removeItem(c)
        self.eye_curves = []
        fs = rep.schedule.fs
        m_len = len(rep.schedule.marker)
        half, up = 48, 16
        for k, start in enumerate(rep.schedule.marker_starts()):
            if not rep.hits.ok[k]:
                continue
            centre = start + m_len // 2
            seg = rep.aligned[centre - half : centre + half]
            if len(seg) < 2 * half:
                continue
            fine = resample(seg, len(seg) * up)
            t_us = (np.arange(len(fine)) / up - half) / fs * 1e6
            keep = np.abs(t_us) <= 400.0
            bad = np.isfinite(rep.clock.resid_s[k]) and abs(rep.clock.resid_s[k]) > 3 * max(rep.clock.resid_rms_s, 1e-9)
            pen = pg.mkPen(BAD if bad else CH2, width=1)
            pen.setColor(QtGui.QColor(pen.color().red(), pen.color().green(), pen.color().blue(), 150))
            self.eye_curves.append(self.p_eye.plot(t_us[keep], fine[keep], pen=pen))

    def _draw_fft(self):
        rep = self.report
        tones = rep.schedule.tone_segments()
        if not tones:
            return
        seg = tones[0]
        fs = rep.schedule.fs
        trim = int(0.02 * fs)
        x = rep.aligned[seg.start + trim : seg.start + seg.length - trim]
        if len(x) < 1024:
            return
        w = np.hanning(len(x))
        spec = np.abs(np.fft.rfft(x * w)) * 2.0 / np.sum(w)
        f = np.fft.rfftfreq(len(x), 1.0 / fs)
        keep = f >= 20.0
        self.c_fft.setData(f[keep], lin_to_db(spec[keep], 1e-9))

    def _update_cursors(self):
        a, b = self.cur_a.value(), self.cur_b.value()
        dt = b - a
        self._set("ca", fmt_time(a))
        self._set("cb", fmt_time(b))
        self._set("dt", fmt_time(dt))
        self._set("inv", f"{1.0 / abs(dt):.3f} Hz" if dt else "--")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="speakercal.scope_ui")
    ap.add_argument("--load", type=Path, help="capture file to open (clock or music; the mode follows the file)")
    ap.add_argument("--mode", choices=("clock", "music", "sweep"), help="start in Instruments, in this mode")
    ap.add_argument("--page", choices=[key for key, _ in PAGES], help="page to start on")
    ap.add_argument("--size", type=int, nargs=2, metavar=("W", "H"), help="window size in logical pixels")
    ap.add_argument("--screenshot", type=Path, help="render the window to this PNG and exit")
    ap.add_argument("--zoom", type=float, nargs=2, metavar=("T0", "T1"), help="waveform time range for the screenshot")
    ap.add_argument("--lower", choices=("coherence", "sweep"),
                    help="music mode: what the lower-left plot shows (sweep = residual vs model length)")
    args = ap.parse_args(argv)

    if sys.platform == "win32":
        # Give the program its own identity on the taskbar. Without this Windows groups
        # the window under the Python interpreter and shows Python's icon.
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("speakercal.frontpanel")
        except Exception:
            pass
    app = QtWidgets.QApplication(sys.argv[:1])
    icon_file = Path(__file__).with_name("speakercal.ico")
    if icon_file.exists():
        app.setWindowIcon(QtGui.QIcon(str(icon_file)))
    app.setStyleSheet(STYLE)
    if not args.screenshot:
        from . import single

        if single.held(single.AI):  # both would write the same session
            QtWidgets.QMessageBox.information(None, "speakercal", "An AI assistant is measuring just now. Open this again when it is done.")
            return 1
        app.holding = single.hold(single.WINDOW)  # for as long as the program runs
    win = ScopeWindow()
    if args.size:
        win.resize(args.size[0], args.size[1])
    else:
        # Fit the window to the screen it opens on, so nothing starts off-screen.
        screen = app.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            w = min(1500, int(avail.width() * 0.96))
            h = min(900, int(avail.height() * 0.92))
            win.resize(w, h)
            win.move(avail.x() + (avail.width() - w) // 2, avail.y() + (avail.height() - h) // 2)
    if args.mode:
        win.set_mode({"clock": 0, "music": 1, "sweep": 2}[args.mode])
    if args.page:
        win.show_page(args.page)
    if args.lower:
        win.music.cb_lower.setCurrentIndex(1 if args.lower == "sweep" else 0)
    if args.load:
        win.load_path(args.load, blocking=True)
    if args.zoom:
        target = win.music.p_wave if win.cb_mode.currentIndex() == 1 else win.p_wave
        target.setXRange(args.zoom[0], args.zoom[1], padding=0)
    win.show()
    if args.screenshot:
        for _ in range(6):
            app.processEvents()
        win.grab().save(str(args.screenshot))
        rc = 0
    else:
        rc = app.exec()
    # Tear the window down while the application object still exists.
    win.close()
    win.deleteLater()
    app.processEvents()
    return rc


if __name__ == "__main__":
    sys.exit(main())
