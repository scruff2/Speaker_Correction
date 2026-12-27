"""The Listen page: put this session's corrections into Equalizer APO, and switch them in and out while music plays.

The work is in `apo_install.py` and `apo_live.py`. A simulated session gets a
config folder of its own, so that every button works and nothing real changes.
"""
from __future__ import annotations

import html

from PySide6 import QtCore, QtGui, QtWidgets

from . import apo_install, journey
from .apo_live import BYPASS, OFF, ON, set_state
from .apo_live_ui import _BUTTON
from .home_ui import BIG, CARD, button, label
from .setup_state import nice, plain
from .ui_common import BAD, DIM, GOOD, GRID_FG, WARN

LOOK = {ON: ("CORRECTED", "#1d4d2b", "#2f7a45", "#e8ffe8"), BYPASS: ("UNCORRECTED, same loudness", "#4d3a12", "#a8791c", "#fff1cf"),
        OFF: ("UNCORRECTED", "#33262a", "#8a4a4a", "#ffdede"), "": ("NO CORRECTION INSTALLED", "#171c21", "#2a323b", "#5c6670")}


class ListenPage(QtWidgets.QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.now: apo_install.Now | None = None
        self.said = ("", DIM)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(28, 22, 28, 18)
        outer.addWidget(label("Listen", BIG))
        self.lbl_about = label(style=f"font-size: 14px; color: {GRID_FG};")
        outer.addWidget(self.lbl_about)
        outer.addSpacing(8)

        self.btn = QtWidgets.QPushButton()
        self.btn.setObjectName("live")
        self.btn.setToolTip("Switches between the corrected and the uncorrected sound, both at the same loudness. Space does the same.")
        self.btn.setFocusPolicy(QtCore.Qt.NoFocus)  # Space belongs to the shortcut: one key press must switch once
        self.btn.clicked.connect(self.toggle)
        self.btn.setMaximumWidth(900)
        outer.addWidget(self.btn)
        self.lbl_live = label(style="font-size: 13px;", rich=True)
        outer.addWidget(self.lbl_live)
        self.lbl_warn = label(style=f"font-size: 13px; color: {WARN};")
        outer.addWidget(self.lbl_warn)
        outer.addSpacing(6)

        self.card = QtWidgets.QFrame(objectName="card")
        self.card.setStyleSheet(CARD)
        self.card.setMaximumWidth(900)
        cl = QtWidgets.QVBoxLayout(self.card)
        cl.setContentsMargins(16, 12, 16, 12)
        self.lbl_title = label(style="font-size: 15px; font-weight: 600;")
        cl.addWidget(self.lbl_title)
        self.lbl_mine = label(style="font-size: 13px;", rich=True)
        cl.addWidget(self.lbl_mine)
        row = QtWidgets.QHBoxLayout()
        self.btn_install = button("Install and switch on...", self.install, "Shows what will be changed, and asks first.", main=True)
        self.btn_back = button("", self.go_back, "The correction that was used before this one. It is still there, and nothing is lost by changing.")
        row.addWidget(self.btn_install)
        row.addWidget(self.btn_back)
        row.addStretch(1)
        cl.addLayout(row)
        outer.addWidget(self.card)
        self.lbl_status = label()
        outer.addWidget(self.lbl_status)
        outer.addSpacing(8)
        self.lbl_notes = label("Play the original songs, not the corrected copies, or they are corrected twice. A player that uses exclusive mode goes "
                               "around Equalizer APO and is not corrected.", f"color: {DIM};")
        outer.addWidget(self.lbl_notes)
        row = QtWidgets.QHBoxLayout()
        self.btn_live = button("Small switch window...", win.open_live, "The same switch in a small window that stays on top of a player or a browser,\n"
                               "with a list of every correction that is installed.")
        self.btn_songs = button("Correct songs...", lambda: win.music.open_batch(), "Corrected copies of songs, also with the distortion correction.")
        self.btn_view = button("View corrections...", lambda: win.music.open_viewer())
        for b in (self.btn_live, self.btn_songs, self.btn_view):
            row.addWidget(b)
        row.addStretch(1)
        outer.addLayout(row)
        outer.addStretch(1)

        QtGui.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key_Space), self, activated=self.toggle, context=QtCore.Qt.WidgetWithChildrenShortcut)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.timer = QtCore.QTimer(self, interval=1000)  # the switch window and Equalizer APO's own editor change it as well
        self.timer.timeout.connect(self._look)

    def showEvent(self, event):
        super().showEvent(event)
        self.said = ("", DIM)
        self.setFocus()
        self.timer.start()

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)

    def _look(self):
        if self.win.listen_now() != self.now:
            self.win.refresh_page()

    # ---------------------------------------------------------------- doing it
    def _do(self, job, done: str):
        """Changes Equalizer APO's files. What goes wrong is told, not raised."""
        try:
            st = job()
        except (OSError, ValueError) as err:
            self.said = (f"Not changed: {err}", BAD)
        else:
            self.said = (done.format(st.stem) + " Equalizer APO takes it up within about a second.", GOOD)
        self.win.refresh_page()

    def toggle(self):
        now = self.win.listen_now()
        if now.live is None:
            return
        to = BYPASS if now.on else ON
        self._do(lambda: set_state(now.folder, to, now.live.stem), "Switched to {}." if to == ON else "Uncorrected now, as loud as with the correction.")

    def install(self):
        win, now, pair = self.win, self.win.listen_now(), self.win.session_pair()
        if now.folder is None or pair is None:
            return
        try:
            p = apo_install.plan(now.folder, now.device, *pair)
        except (OSError, ValueError) as err:
            self.said = (f"Not changed: {err}", BAD)
            win.refresh_page()
            return
        if not self.sure(apo_install.in_words(p, now.device)):
            return
        self._do(lambda: apo_install.install(now.folder, *pair, p), "{} is installed and on.")
        if self.said[1] == GOOD and p.replaces:
            win.remember_previous(now.device, p.replaces[0].stem)
            win.refresh_page()

    def go_back(self):
        now = self.win.listen_now()
        stem = self.win.previous_of(now.device)
        if now.live is None or not stem:
            return
        was = now.live.stem
        self._do(lambda: apo_install.go_back(now.folder, stem), "{} is on again.")
        if self.said[1] == GOOD:
            self.win.remember_previous(now.device, was)
            self.win.refresh_page()

    def sure(self, text: str) -> bool:
        box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Question, "Install the correction", text, parent=self)
        yes = box.addButton("Install and switch on", QtWidgets.QMessageBox.AcceptRole)
        box.setDefaultButton(box.addButton(QtWidgets.QMessageBox.Cancel))
        box.exec()
        return box.clickedButton() is yes

    # ---------------------------------------------------------------- display
    def refresh(self):
        win, s = self.win, self.win.guided.session
        now = self.now = win.listen_now()
        name = nice(now.device) if now.device else ""
        self.lbl_about.setText((f"What Windows plays through the {name}, with the correction and without it." if name else "Choose your speakers on the Set up page.")
                               + (" Equalizer APO is a pretend one here." if s.simulated else ""))
        text, fill, edge, colour = LOOK[now.live.state if now.live else ""]
        self.btn.setText(text)
        self.btn.setEnabled(now.live is not None)
        self.btn.setStyleSheet(_BUTTON.format(fill=fill, edge=edge, text=colour))
        self.lbl_live.setText("" if now.live is None else f"<b>{html.escape(now.live.stem)}</b>" + (", from this session" if now.mine else "")
                              + f"<span style='color:{DIM}'> &nbsp; headroom {now.live.headroom_db:+.1f} dB &nbsp; press Space to compare</span>")
        self.lbl_live.setVisible(now.live is not None)
        warn = apo_install.warnings(now)
        self.lbl_warn.setText("\n".join(f"!  {t}" for t in warn))
        self.lbl_warn.setVisible(bool(warn))
        self._show_mine(s, now)
        back = win.previous_of(now.device)
        self.btn_back.setText(f"Go back to {back}")
        self.btn_back.setVisible(now.live is not None and apo_install.still_there(now.folder, back, now.device))
        for b in (self.btn_live, self.btn_songs, self.btn_view):
            b.setEnabled(not s.simulated)
        self.lbl_status.setText(self.said[0])
        self.lbl_status.setStyleSheet(f"color: {self.said[1]};")
        self.lbl_status.setVisible(bool(self.said[0]))

    def _show_mine(self, s, now):
        pair = self.win.session_pair()
        lines = []
        if pair is None:
            lines.append("None made yet. Measure and Correct make it." if not s.usable("correct") else "Its files could not be read. Make the corrections again on the Correct page.")
        else:
            d, v = s.data("correct"), s.data("verify") if s.usable("verify") else {}
            for side in journey.SIDES:
                if v.get(side):
                    r = v[side]
                    lines.append(f"{side}: unevenness {r['before']:.1f} dB before, {r['after']:.1f} dB after, measured" if journey.helps(r) else
                                 f"<span style='color:{WARN}'>{side}: it does not help. Unevenness {r['before']:.1f} dB before, {r['after']:.1f} dB after, measured</span>")
                else:
                    lines.append(f"{side}: unevenness {d[side]['before']:.1f} dB before, {d[side]['fair']:.1f} dB expected")
            if not v:
                lines.append(f"<span style='color:{WARN}'>Not checked by measurement yet: Before and after, on the Correct page, does that.</span>")
            if any(d[side].get("distortion") for side in journey.SIDES):
                lines.append("Tone and bass only. Equalizer APO cannot take out distortion; Correct songs can.")
        self.lbl_mine.setText("<br>".join(lines))
        here = pair is not None and now.mine
        self.lbl_title.setText("This session's correction" + (": installed" if here else ""))
        self.btn_install.setVisible(pair is not None and not here)
        self.btn_install.setEnabled(now.folder is not None and bool(now.device))
