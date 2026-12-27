"""Level check window: a steady noise and a live meter, for setting the volume before a measurement.

Opened from the Devices group or the Tools menu. It uses the Output, Channel,
Input and WASAPI exclusive settings of the front panel, so the level it shows
is the level a measurement will meet. The work is in `level.py`; the streams
are `audio_io.LiveLoop`.
"""
from __future__ import annotations

from datetime import datetime

from PySide6 import QtCore, QtGui, QtWidgets

from . import mic_volume, spl
from .batch import load_settings, save_settings
from .level import BAND, HOT_PEAK_DBFS, MAX_LEVEL_DBFS, RAMP_S, ROOM_S, LevelMeter, Reading, band_noise, crest_db
from .ui_common import BAD, DIM, GOOD, GRID_FG, WARN

FS_PLAY = 48000
COLOUR = {"good": GOOD, "warn": WARN, "bad": BAD, "dim": DIM}
_BUTTON = """
QPushButton#level {{ font-size: 18px; font-weight: 700; letter-spacing: 1px; min-height: 52px;
    border-radius: 6px; border: 2px solid {edge}; background: {fill}; color: {text}; }}
"""


class Meter(QtWidgets.QWidget):
    """A horizontal level meter, -100 to 0 dBFS: the level as a bar, the room's noise and the peak as lines."""

    LO, HI = -100.0, 0.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(64)
        self.level = self.noise = self.peak = float("nan")
        self.colour = DIM

    def show_reading(self, r: Reading | None, colour: str):
        self.level, self.noise, self.peak = (r.level_dbfs, r.noise_dbfs, r.peak_dbfs) if r else (float("nan"),) * 3
        self.colour = colour
        self.update()

    def _x(self, db: float, w: int) -> float:
        return 10 + (w - 20) * (min(max(db, self.LO), self.HI) - self.LO) / (self.HI - self.LO)

    def paintEvent(self, _event):
        p = QtGui.QPainter(self)
        w, h = self.width(), self.height()
        top, bar = 6, h - 30
        p.fillRect(10, top, w - 20, bar, QtGui.QColor("#0f1317"))
        # where the microphone's peaks should not go
        hot = QtCore.QRectF(self._x(HOT_PEAK_DBFS, w), top, self._x(0.0, w) - self._x(HOT_PEAK_DBFS, w), bar)
        p.fillRect(hot, QtGui.QColor(255, 90, 90, 60))
        if self.level == self.level:
            p.fillRect(QtCore.QRectF(10, top + 6, self._x(self.level, w) - 10, bar - 12), QtGui.QColor(self.colour))
        for db, colour, label in ((self.noise, "#d6dde4", "room"), (self.peak, "#ffffff", "peak")):
            if db == db:
                x = self._x(db, w)
                p.setPen(QtGui.QPen(QtGui.QColor(colour), 2, QtCore.Qt.DashLine if label == "room" else QtCore.Qt.SolidLine))
                p.drawLine(QtCore.QPointF(x, top), QtCore.QPointF(x, top + bar))
        p.setPen(QtGui.QColor(GRID_FG))
        font = p.font()
        font.setPointSize(8)
        p.setFont(font)
        for db in range(int(self.LO), 1, 10):
            x = self._x(db, w)
            p.drawLine(QtCore.QPointF(x, top + bar), QtCore.QPointF(x, top + bar + 4))
            p.drawText(QtCore.QRectF(x - 20, top + bar + 5, 40, 16), QtCore.Qt.AlignHCenter, str(db))
        p.setPen(QtGui.QColor("#2a323b"))
        p.drawRect(10, top, w - 20, bar)
        p.end()


class LevelCheckWindow(QtWidgets.QDialog):
    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.setWindowTitle("Level check")
        self.setWindowFlag(QtCore.Qt.WindowContextHelpButtonHint, False)
        self.setModal(True)  # the devices are in use: no measurement can run beside it
        self.loop = None
        self.meter_logic: LevelMeter | None = None
        self.room_done = False
        self.scale: spl.SplScale | None = None
        self.room_a = float("nan")
        self.check: dict | None = None  # the loudness check under way

        lay = QtWidgets.QVBoxLayout(self)
        self.lbl_dev = QtWidgets.QLabel("")
        self.lbl_dev.setWordWrap(True)
        self.lbl_dev.setStyleSheet(f"color: {GRID_FG};")
        lay.addWidget(self.lbl_dev)

        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Level"))
        self.sp_level = QtWidgets.QDoubleSpinBox(minimum=-60, maximum=MAX_LEVEL_DBFS, value=MAX_LEVEL_DBFS, decimals=0,
                                                 suffix=" dBFS")
        self.sp_level.setToolTip(
            f"Peak level of the noise. It cannot be set above {MAX_LEVEL_DBFS:.0f} dBFS, the limit for a sweep, so the\n"
            "check is never louder than the sweep it stands in for. Set it to the level the sweep will be played at.")
        row.addWidget(self.sp_level)
        row.addWidget(QtWidgets.QLabel(f"noise, {BAND[0]:.0f} Hz to {BAND[1] / 1000:.0f} kHz"))
        row.addStretch(1)
        lay.addLayout(row)

        self.btn = QtWidgets.QPushButton("")
        self.btn.setObjectName("level")
        self.btn.setAutoDefault(False)
        self.btn.clicked.connect(self.toggle)
        lay.addWidget(self.btn)

        self.meter = Meter()
        lay.addWidget(self.meter)

        box = QtWidgets.QGroupBox("Microphone, in the band")
        grid = QtWidgets.QGridLayout(box)
        self.val = {}
        for r, (key, title) in enumerate((("level", "Level"), ("room", "Room alone"), ("over", "Over the room"),
                                          ("peak", "Peak, whole band"), ("sweep", "A sweep at this level"),
                                          ("loud", "Loudness, A-weighted"), ("roomloud", "Room alone, A-weighted"),
                                          ("scale", "Loudness scale"))):
            lab = QtWidgets.QLabel(title)
            lab.setStyleSheet(f"color: {DIM};")
            v = QtWidgets.QLabel("--")
            v.setObjectName("value")
            v.setAlignment(QtCore.Qt.AlignRight)
            grid.addWidget(lab, r, 0)
            grid.addWidget(v, r, 1)
            self.val[key] = v
        grid.setColumnStretch(1, 1)
        self.btn_scale = QtWidgets.QPushButton("Measure the loudness scale")
        self.btn_scale.setAutoDefault(False)
        self.btn_scale.setEnabled(False)
        self.btn_scale.setToolTip(
            "With the noise playing: turns the microphone's volume in Windows up to its maximum for about 3 seconds and\n"
            "back again. The calibration file's sensitivity holds at maximum, so this finds what the present setting is worth.\n"
            "The speaker gets no louder. The result is remembered for this microphone and setting.")
        self.btn_scale.clicked.connect(self.measure_scale)
        grid.addWidget(self.btn_scale, 8, 0, 1, 2)
        lay.addWidget(box)

        self.lbl_verdict = QtWidgets.QLabel("")
        self.lbl_verdict.setWordWrap(True)
        self.lbl_verdict.setMinimumHeight(40)
        self.lbl_verdict.setStyleSheet("font-size: 14px;")
        lay.addWidget(self.lbl_verdict)
        self.lbl_scale = QtWidgets.QLabel("")
        self.lbl_scale.setWordWrap(True)
        lay.addWidget(self.lbl_scale)
        note = QtWidgets.QLabel(
            "Start with the volume low. Press START: the room is listened to for a second, then the noise comes up. "
            "Set the volume on the amplifier or the speaker until the line above reads Good, then press STOP. "
            "Keep the microphone where it will be for the measurement.")
        note.setWordWrap(True)
        note.setStyleSheet(f"color: {DIM};")
        lay.addWidget(note)

        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self._tick)
        self.setMinimumWidth(520)
        self._idle()

    # ---- state
    def showEvent(self, event):
        super().showEvent(event)
        self._describe_devices()

    def _describe_devices(self):
        w = self.win
        out, mic = w.cb_out.currentText() or "none", w.cb_in.currentText() or "none"
        self.lbl_dev.setText(f"Output: {out}, {w.cb_chan.currentText()}    Input: {mic}    "
                             f"{'exclusive mode' if w.chk_excl.isChecked() else 'shared mode (through the Windows mixer)'}")

    def toggle(self):
        if self.loop is None:
            self.start()
        else:
            self.stop()

    def start(self):
        from .audio_io import LiveLoop

        w = self.win
        out_dev, in_dev = w.cb_out.currentData(), w.cb_in.currentData()
        if out_dev is None or in_dev is None:
            self._say("Select an output and an input device on the front panel first.", "bad")
            return
        try:
            noise = band_noise(FS_PLAY, level_dbfs=float(self.sp_level.value()))
            fs_rec = int(in_dev.default_fs)
            self.loop = LiveLoop(out_dev, in_dev, noise, FS_PLAY, fs_rec, out_channel=w.cb_chan.currentIndex(),
                                 prefer_exclusive=w.chk_excl.isChecked(), ramp_s=RAMP_S)
            self.loop.start()
        except Exception as err:  # a device that will not open is said in the window, not thrown at the user
            self.loop = None
            self._say(str(err), "bad")
            return
        self.meter_logic = LevelMeter(fs_rec, crest_db(noise))
        self.room_done = False
        self.last = None  # the last reading: how to take it, what it says, how loud
        self.scale = w.spl_scale()
        self.sp_level.setEnabled(False)
        self._button("STOP", "#4d1d1d", "#a03a3a", "#ffe3e3")
        self._say("Listening to the room...", "dim")
        self.timer.start()

    def stop(self):
        self.timer.stop()
        self._end_check()
        self.btn_scale.setEnabled(False)
        if self.loop is not None:
            loop, self.loop = self.loop, None
            loop.stop()
            if self.last is not None:
                self.win.volume_set(*self.last)
        self.sp_level.setEnabled(True)
        self._idle(keep=True)

    def _idle(self, keep: bool = False):
        self._button("START", "#1d4d2b", "#2f7a45", "#e8ffe8")
        if not keep:
            self.meter.show_reading(None, DIM)
            self._say("Not running.", "dim")

    def _tick(self):
        loop, m = self.loop, self.meter_logic
        if loop is None or m is None:
            return
        m.feed(loop.read())
        if not self.room_done and m.seconds >= ROOM_S:
            if m.reading().peak_dbfs <= -119.0:
                self.stop()
                self._say("The microphone is delivering digital silence. Check that it is not muted.", "bad")
                return
            m.mark_room()
            self.room_a = m.reading().a_dbfs
            if self.scale is not None and not spl.plausible(self.scale, m.reading().noise_dbfs):
                self.scale = None  # it would have the room quieter than the microphone can hear
            self.room_done = True
            loop.sound_on()
        r = m.reading()
        coming_up = self.room_done and loop.gain < 1.0
        if self.check is not None:
            self._step_check(r)
            return
        self.btn_scale.setEnabled(self.room_done and not coming_up and self._sensitivity() is not None)
        text, kind = ("The noise is coming up...", "dim") if coming_up else r.verdict()
        self._show(r, text, kind, final=self.room_done and not coming_up)

    def _show(self, r: Reading, text: str, kind: str, final: bool):
        def num(v, unit):
            return f"{v:.1f} {unit}" if v == v else "--"

        self.val["level"].setText(num(r.level_dbfs, "dBFS"))
        self.val["room"].setText(num(r.noise_dbfs, "dBFS"))
        self.val["peak"].setText(num(r.peak_dbfs, "dBFS"))
        self.val["over"].setText(num(r.over_noise_db, "dB") if final else "--")
        self.val["sweep"].setText(f"about {r.sweep_snr_db:.0f} dB over noise" if final and r.sweep_snr_db == r.sweep_snr_db else "--")
        self.val["sweep"].setStyleSheet(f"color: {COLOUR[kind]};" if final else "")
        s = self.scale
        self.val["loud"].setText(s.text(r.a_dbfs, "dB(A)") if s and final else "--")
        self.val["roomloud"].setText(s.text(self.room_a, "dB(A)") if s and self.room_done else "--")
        self.val["scale"].setText("not known" if s is None else (f"measured {s.created[:10]}" if s.measured else "from Windows' setting"))
        if final and kind != "dim":
            self.last = (kind, text, s.text(r.a_dbfs, "dB(A)") if s else "")
        self.meter.show_reading(r, COLOUR[kind] if final else DIM)
        self._say(text, kind)

    # ---- the loudness check
    def _sensitivity(self) -> float | None:
        mic = self.win.mic_cal()
        return mic.sens_db if mic is not None and "umik" in self.win.cb_in.currentText().lower() else None

    def measure_scale(self):
        """Read the noise at the present setting, at maximum, and at the present setting again."""
        name = self.win.cb_in.currentText()
        volume = mic_volume.read_or_none(name)
        if self.loop is None or volume is None or self._sensitivity() is None:
            self._say("The microphone's volume in Windows cannot be read, so the scale cannot be measured.", "bad")
            return
        if self.meter_logic.reading().over_noise_db < 15.0:
            self._say("Turn up first: the noise has to be 15 dB over the room for this.", "warn")
            return
        self.btn_scale.setEnabled(False)
        self.check = {"name": name, "volume": volume, "read": [], "changed": False}
        self._next_reading()

    def _next_reading(self):
        c = self.check
        k = len(c["read"])
        if k:  # 1: up to maximum; 2: back
            c["changed"] = True
            mic_volume.set_level(c["name"], c["volume"].max_db if k == 1 else c["volume"].level_db)
            c["changed"] = k == 1
        c["settle"], c["from"] = True, self.meter_logic.seconds
        self._say(f"Measuring the loudness scale, {k + 1} of 3. Keep still ...", "dim")

    def _step_check(self, r: Reading):
        c, m = self.check, self.meter_logic
        waited = m.seconds - c["from"]
        if c["settle"]:
            if waited >= 0.8:
                m.mark()
                c["settle"], c["from"] = False, m.seconds
            return
        if waited < 2.0:
            return
        try:
            if r.peak_dbfs >= -0.5:
                raise ValueError("the microphone overloads at its maximum volume: turn the speaker down by about 10 dB and try again")
            c["read"].append(m.since_mark_dbfs())
            if len(c["read"]) < 3:
                self._next_reading()
                return
            low, high, again = c["read"]
            if abs(again - low) > 0.7:
                raise ValueError("the sound changed while it was measured: keep everything still and try again")
            exclusive = self.win.chk_excl.isChecked()
            found = spl.from_check(self._sensitivity(), 0.5 * (low + again), high, c["volume"], exclusive,
                                   datetime.now().strftime("%Y-%m-%d %H:%M"))
            if not spl.plausible(found, m.reading().noise_dbfs):
                raise ValueError("the result would make this room quieter than the microphone can hear, so it is not used")
        except (ValueError, OSError, LookupError) as err:
            self._end_check()
            self._show_message(f"Loudness scale: {err}.", "bad")
            return
        self._end_check()
        self.scale = found
        settings = load_settings(self.win.cal_settings)
        settings.setdefault("loudness", {})[c["name"]] = found.to_info()
        save_settings(self.win.cal_settings, settings)
        self._show_message(f"Loudness scale measured: 0 dBFS is {found.offset_db:.0f} dB SPL at this microphone setting.", "good")

    def _show_message(self, text: str, kind: str):
        """Say something that is not overwritten by the next reading."""
        self.lbl_scale.setText(text)
        self.lbl_scale.setStyleSheet(f"color: {COLOUR[kind]};")

    def _end_check(self):
        """Finish or abandon the loudness check. The microphone's volume always goes back to what it was."""
        c, self.check = self.check, None
        if c is not None and c["changed"]:
            try:
                mic_volume.set_level(c["name"], c["volume"].level_db)
            except (OSError, LookupError):
                self._show_message(f"The microphone's volume in Windows could not be put back: set it to {c['volume'].percent:.0f} by hand.", "bad")

    def _say(self, text: str, kind: str):
        self.lbl_verdict.setText(text)
        self.lbl_verdict.setStyleSheet(f"font-size: 14px; color: {COLOUR[kind]};")

    def _button(self, text, fill, edge, colour):
        self.btn.setText(text)
        self.btn.setStyleSheet(_BUTTON.format(fill=fill, edge=edge, text=colour))

    def reject(self):  # Escape and the close box
        self.stop()
        super().reject()

    def closeEvent(self, event):
        self.stop()
        super().closeEvent(event)
