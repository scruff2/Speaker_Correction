"""Live correction: a switch for the correction installed in Equalizer APO.

A small window that can stay on top of a player or a browser. One large button
puts the correction on or takes it out, so the two can be compared by ear
while music plays. The work is in `apo_live.py`.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from .apo_live import ABSENT, BYPASS, OFF, ON, LiveState, find_config_dir, read_state, set_state
from .batch import load_settings, save_settings
from .ui_common import BAD, DIM, GOOD, WARN

_BUTTON = """
QPushButton#live {{ font-size: 20px; font-weight: 700; letter-spacing: 1px; min-height: 64px;
    border-radius: 6px; border: 2px solid {edge}; background: {fill}; color: {text}; }}
QPushButton#live:disabled {{ border-color: #2a323b; background: #171c21; color: #5c6670; }}
"""
_LOOK = {
    ON: ("CORRECTION ON", "#1d4d2b", "#2f7a45", "#e8ffe8"),
    BYPASS: ("BYPASSED", "#4d3a12", "#a8791c", "#fff1cf"),
    OFF: ("OFF", "#33262a", "#8a4a4a", "#ffdede"),
    ABSENT: ("NOTHING TO SWITCH", "#171c21", "#2a323b", "#5c6670"),
}


class LiveCorrectionWindow(QtWidgets.QDialog):
    """Has no parent window on purpose: a window owned by the front panel would be hidden with it
    when the front panel is minimised, and this one is meant to sit over a player or a browser."""

    def __init__(self, settings_path: Path | None = None, config_dir: Path | None = None):
        super().__init__(None)
        self.setWindowTitle("Live correction")
        self.setWindowFlag(QtCore.Qt.WindowContextHelpButtonHint, False)
        self.settings_path = settings_path
        self.config_dir = config_dir if config_dir is not None else find_config_dir()
        mine = load_settings(settings_path).get("live", {})
        self.state: LiveState = read_state(self.config_dir)
        self._switched = ""

        lay = QtWidgets.QVBoxLayout(self)
        self.btn = QtWidgets.QPushButton("")
        self.btn.setObjectName("live")
        self.btn.setToolTip("Switch between the corrected and the uncorrected sound. Space does the same.")
        # Space belongs to the shortcut below wherever the focus is, so the button takes no focus
        # and is not the dialog's Enter button: one key press must switch exactly once.
        self.btn.setFocusPolicy(QtCore.Qt.NoFocus)
        self.btn.setAutoDefault(False)
        self.btn.clicked.connect(self.toggle)
        lay.addWidget(self.btn)

        self.chk_level = QtWidgets.QCheckBox("Keep the loudness when the correction is out")
        self.chk_level.setChecked(bool(mine.get("match_level", True)))
        self.chk_level.setToolTip(
            "Ticked: without the correction the sound is turned down to the loudness of the corrected sound,\n"
            "so that the two differ in tone only. A louder sound is easily taken for a better one.\n"
            "Unticked: the correction is removed altogether, and the sound is louder by its headroom.")
        self.chk_level.toggled.connect(self._level_changed)
        lay.addWidget(self.chk_level)
        self.chk_top = QtWidgets.QCheckBox("Keep this window on top")
        self.chk_top.setChecked(bool(mine.get("on_top", True)))
        self.chk_top.toggled.connect(self._apply_on_top)
        lay.addWidget(self.chk_top)

        box = QtWidgets.QGroupBox("Installed in Equalizer APO")
        grid = QtWidgets.QGridLayout(box)
        self.val = {}
        for row, (key, title) in enumerate((("name", "Correction"), ("left", "Left speaker"), ("right", "Right speaker"),
                                            ("device", "Playback device"), ("level", "Level"))):
            lab = QtWidgets.QLabel(title)
            lab.setStyleSheet(f"color: {DIM};")
            v = QtWidgets.QLabel("")
            v.setObjectName("value")
            v.setWordWrap(True)
            v.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
            grid.addWidget(lab, row, 0)
            grid.addWidget(v, row, 1)
            self.val[key] = v
        grid.setColumnStretch(1, 1)
        lay.addWidget(box)

        self.lbl_note = QtWidgets.QLabel("")
        self.lbl_note.setWordWrap(True)
        self.lbl_note.setStyleSheet(f"color: {DIM};")
        lay.addWidget(self.lbl_note)
        self.lbl_status = QtWidgets.QLabel("")
        self.lbl_status.setObjectName("status")
        self.lbl_status.setWordWrap(True)
        lay.addWidget(self.lbl_status)
        lay.addStretch(1)

        QtGui.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key_Space), self, activated=self.toggle)
        # The file can be changed from outside, by Equalizer APO's own editor for one.
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self.refresh)
        self.setMinimumWidth(430)
        self.setWindowFlag(QtCore.Qt.WindowStaysOnTopHint, self.chk_top.isChecked())
        self._show_state()

    # ---- state
    def showEvent(self, event):
        super().showEvent(event)
        self.refresh()
        self.timer.start()

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)

    def refresh(self):
        new = read_state(self.config_dir)
        if new != self.state:
            self.state = new
            self._show_state()

    def out_state(self) -> str:
        """The state the correction goes to when it is switched out."""
        return BYPASS if self.chk_level.isChecked() else OFF

    def toggle(self):
        if self.state.state == ABSENT:
            return
        self.switch_to(self.out_state() if self.state.state == ON else ON)

    def switch_to(self, state: str):
        try:
            self.state = set_state(self.config_dir, state)
        except (OSError, ValueError) as err:
            self.state = read_state(self.config_dir)
            self._show_state()
            self._status(f"Could not switch: {err}", BAD)
            return
        self._switched = datetime.now().strftime("%H:%M:%S")
        self._show_state()

    def _level_changed(self, _):
        self._remember()
        if self.state.state in (BYPASS, OFF) and self.state.state != self.out_state():
            self.switch_to(self.out_state())
        else:
            self._show_state()

    # ---- display
    def _show_state(self):
        st = self.state
        text, fill, edge, colour = _LOOK[st.state]
        self.btn.setText(text)
        self.btn.setEnabled(st.state != ABSENT)
        self.btn.setStyleSheet(_BUTTON.format(fill=fill, edge=edge, text=colour))
        present = st.state != ABSENT
        self.chk_level.setEnabled(present)
        self.val["name"].setText(st.stem if present else "none")
        self.val["left"].setText(st.left or "-")
        self.val["right"].setText(st.right or "-")
        self.val["device"].setText((st.device or "every device Equalizer APO is on") if present else "-")
        if not present:
            self.val["level"].setText("-")
            self.chk_level.setText("Keep the loudness when the correction is out")
            self.lbl_note.setText("")
            self._status(st.problem + "\nExport a pair from Correct songs, copy its folder into Equalizer APO's config "
                         "folder and add its Include line to config.txt.", WARN)
            return
        self.chk_level.setText(f"Keep the loudness when the correction is out ({st.bypass_db:+.1f} dB)")
        level = {ON: f"{st.headroom_db:+.1f} dB headroom, then the correction",
                 BYPASS: f"{st.bypass_db:+.1f} dB, no filter (same loudness)",
                 OFF: f"0 dB, no filter ({-st.bypass_db:.1f} dB louder)"}[st.state]
        self.val["level"].setText(level)
        self.lbl_note.setText(
            "Acts on whatever plays through the Windows mixer: streaming, browsers, most players. A player in "
            "exclusive mode, and a speakercal run with WASAPI exclusive ticked, go around Equalizer APO and are "
            "not affected. The setting stays as it is when this window is closed.")
        if st.other_active:
            self._status(f"config.txt has {st.other_active} other active line{'s' if st.other_active != 1 else ''}; "
                         "they act whether the correction is on or not.", WARN)
        elif self._switched:
            self._status(f"Switched at {self._switched}. Equalizer APO takes up a change within about a second.", GOOD)
        else:
            self._status(f"{st.config}", DIM)

    def _status(self, text: str, colour: str):
        self.lbl_status.setText(text)
        self.lbl_status.setStyleSheet(f"color: {colour};")

    def _apply_on_top(self, on: bool):
        visible = self.isVisible()
        self.setWindowFlag(QtCore.Qt.WindowStaysOnTopHint, bool(on))
        if visible:
            self.show()  # changing a window flag hides the window
        self._remember()

    def _remember(self):
        if self.settings_path is None:
            return
        settings = load_settings(self.settings_path)
        settings["live"] = {"match_level": self.chk_level.isChecked(), "on_top": self.chk_top.isChecked()}
        save_settings(self.settings_path, settings)
