"""Live correction: a switch for the correction installed in Equalizer APO.

A small window that can stay on top of a player or a browser. One large button
puts the correction on or takes it out, so the two can be compared by ear
while music plays. The work is in `apo_live.py`.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

from .apo_live import ABSENT, BYPASS, OFF, ON, LiveState, available, find_config_dir, for_device, read_all, read_state, set_state, use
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


def default_output_name() -> str:
    """The playback device Windows is using now, as Windows names it. Empty if it cannot be told."""
    try:
        import sounddevice as sd

        for api in sd.query_hostapis():
            if "WASAPI" in api["name"] and api["default_output_device"] >= 0:
                return sd.query_devices(api["default_output_device"])["name"]
    except Exception:
        pass
    return ""


class LiveCorrectionWindow(QtWidgets.QDialog):
    """Has no parent window on purpose: a window owned by the front panel would be hidden with it
    when the front panel is minimised, and this one is meant to sit over a player or a browser."""

    def __init__(self, settings_path: Path | None = None, config_dir: Path | None = None, output_name: str | None = None):
        super().__init__(None)
        self.setWindowTitle("Live correction")
        self.setWindowFlag(QtCore.Qt.WindowContextHelpButtonHint, False)
        self.settings_path = settings_path
        self.config_dir = config_dir if config_dir is not None else find_config_dir()
        mine = load_settings(settings_path).get("live", {})
        # With a correction for each of several devices, start on the one for the device in use.
        every = read_all(self.config_dir)
        here = for_device(every, default_output_name() if output_name is None else output_name) if len(every) > 1 else None
        self.stem: str | None = here.stem if here else None
        self.state: LiveState = read_state(self.config_dir, self.stem)
        self._switched = ""  # what was last done here, and when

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
            if key == "name":
                v = QtWidgets.QComboBox()
                v.setFocusPolicy(QtCore.Qt.NoFocus)  # Space is the switch, wherever the focus is
                v.setMaxVisibleItems(20)
                v.setToolTip("Every correction in Equalizer APO's config folder.\n"
                             "Choosing one puts it in the place of the one now used for the same playback device.\n"
                             "The button switches the one chosen here; those for other devices stay as they are.")
                v.activated.connect(self._chosen)
            else:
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
        if self.stem is not None and self.stem not in [st.stem for st in read_all(self.config_dir)]:
            self.stem = None  # taken out of config.txt since
        new = read_state(self.config_dir, self.stem)
        shown = [self.val["name"].itemText(i) for i in range(self.val["name"].count())]
        if new != self.state or [st.stem for st in available(self.config_dir)] != shown:
            self.state = new
            self._show_state()

    def _chosen(self, _index: int):
        stem = self.val["name"].currentText()
        self._switched = ""
        try:
            self.state, replaced = use(self.config_dir, stem)
        except (OSError, ValueError) as err:
            self.state = read_state(self.config_dir, self.stem)
            self._show_state()
            self._status(f"Could not change to {stem}: {err}", BAD)
            return
        self.stem = stem
        if replaced:
            self._switched = f"{stem} took the place of {' and '.join(replaced)} at {datetime.now():%H:%M:%S}."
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
            self.state = set_state(self.config_dir, state, self.state.stem)
        except (OSError, ValueError) as err:
            self.state = read_state(self.config_dir, self.stem)
            self._show_state()
            self._status(f"Could not switch: {err}", BAD)
            return
        self._switched = f"Switched at {datetime.now():%H:%M:%S}."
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
        names = self.val["name"]
        names.clear()
        names.addItems([s.stem for s in available(self.config_dir)])
        names.setCurrentIndex(names.findText(st.stem) if present else -1)
        names.setEnabled(names.count() > (1 if present else 0))
        if present:
            self.stem = st.stem  # stay with it: switching it off must not move the window to another
        self.val["left"].setText(st.left or "-")
        self.val["right"].setText(st.right or "-")
        self.val["device"].setText((st.device or "every device Equalizer APO is on") if present else "-")
        if not present:
            self.val["level"].setText("-")
            self.chk_level.setText("Keep the loudness when the correction is out")
            self.lbl_note.setText("")
            if names.count():
                self._status(st.problem + "\nChoose one under Correction to have it brought in.", WARN)
                return
            self._status(st.problem + "\nExport a pair from Correct songs, copy its folder into Equalizer APO's config "
                         "folder and add its Include line to config.txt.", WARN)
            return
        self.chk_level.setText(f"Keep the loudness when the correction is out ({st.bypass_db:+.1f} dB)")
        level = {ON: f"{st.headroom_db:+.1f} dB headroom, then the correction",
                 BYPASS: f"{st.bypass_db:+.1f} dB, no filter (same loudness)",
                 OFF: f"0 dB, no filter ({-st.bypass_db:.1f} dB louder)"}[st.state]
        if st.delay_ms > 0:
            level += f"; plays {st.delay_ms:.0f} ms late" if st.state != OFF else f"; {st.delay_ms:.0f} ms sooner than when on"
        self.val["level"].setText(level)
        self.lbl_note.setText(
            "Acts on whatever plays through the Windows mixer: streaming, browsers, most players. A player in "
            "exclusive mode, and a speakercal run with WASAPI exclusive ticked, go around Equalizer APO and are "
            "not affected. The setting stays as it is when this window is closed.")
        if st.other_active:
            self._status(f"config.txt has {st.other_active} other active line{'s' if st.other_active != 1 else ''}; "
                         "they act whether the correction is on or not.", WARN)
        elif self._switched:
            self._status(f"{self._switched} Equalizer APO takes up a change within about a second.", GOOD)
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
