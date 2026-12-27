"""Live response window: the frequency response redrawn several times a second while a speaker or the microphone is moved.

Positions worth comparing are kept, each with its own curve, and the table
says how even the bass is at each. The calculation is in `live_response.py`;
the streams are `audio_io.LiveLoop`, as in the Level check.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from . import live_response as live
from .average_ui import SPOT_COLOURS
from .compare import SMOOTHING
from .graph_bar import GraphBar
from .level import HOT_PEAK_DBFS, MAX_LEVEL_DBFS, RAMP_S
from .live_response import KEEP_PERIODS, PERIOD_S, LiveResponse, Position
from .ui_common import BAD, DIM, GOOD, GRID_FG, WARN, freq_plot

FS_PLAY = 48000
NOW = "#ffffff"
STOP_STYLE = "background: #4d1d1d; border-color: #a03a3a;"
SPEAKERS = (("Left", (0,)), ("Right", (1,)), ("Both", (0, 1)))
ROOM_PERIODS = 2
DRAW_EVERY = 3  # ticks of 0.1 s
HEAD = ("Position", "Speaker", "Bass unevenness", "Deepest dip", "Bass level")
TIPS = ("Untick to hide its curve. Double-click to rename it.",
        "",
        "How far the bass strays from its own average, rms. Lower is better. The best of each speaker is in green,\nwith any within 0.3 dB of it: putting the microphone back a few centimetres off changes the figure by as much.",
        "The lowest point of the bass, against its average. A correction should not fill a dip that comes from the room; another position can.",
        "The average of the bass against that of 500 Hz to 4 kHz.")


class LiveResponseWindow(QtWidgets.QDialog):
    running = QtCore.Signal(bool)

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.setWindowTitle("Live response")
        self.setWindowFlag(QtCore.Qt.WindowMaximizeButtonHint, True)
        self.loop = None
        self.simulated = False
        self.logic: LiveResponse | None = None
        self.now: live.Response | None = None
        self.positions: list[Position] = []
        self.ready_at = self.keep_at = None  # in seconds of the recording
        self.ticks = self.made = 0

        lay = QtWidgets.QHBoxLayout(self)
        side = QtWidgets.QVBoxLayout()
        self.lbl_dev = QtWidgets.QLabel("")
        self.lbl_dev.setWordWrap(True)
        self.lbl_dev.setStyleSheet(f"color: {GRID_FG};")
        side.addWidget(self.lbl_dev)
        form = QtWidgets.QFormLayout()
        self.cb_speaker = QtWidgets.QComboBox()
        self.cb_speaker.addItems([n for n, _ in SPEAKERS])
        self.cb_speaker.setToolTip("Can be changed while the noise plays. Both: the same noise from the two of them, as bass in music mostly is.\n"
                                   "Judge the bass by that; in the treble the two cancel at some frequencies wherever they stand.")
        self.cb_speaker.currentIndexChanged.connect(self._speaker_changed)
        form.addRow("Speaker", self.cb_speaker)
        self.sp_level = QtWidgets.QDoubleSpinBox(minimum=-60, maximum=MAX_LEVEL_DBFS, value=MAX_LEVEL_DBFS, decimals=0, suffix=" dBFS")
        self.sp_level.setToolTip(f"Peak level of the noise. It cannot be set above {MAX_LEVEL_DBFS:.0f} dBFS, the limit for a sweep.")
        form.addRow("Level", self.sp_level)
        row = QtWidgets.QHBoxLayout()
        self.sp_lo = QtWidgets.QSpinBox(minimum=20, maximum=200, value=int(live.BASS[0]), suffix=" Hz", singleStep=5)
        self.sp_hi = QtWidgets.QSpinBox(minimum=100, maximum=1000, value=int(live.BASS[1]), suffix=" Hz", singleStep=10)
        for w in (self.sp_lo, QtWidgets.QLabel("to"), self.sp_hi):
            row.addWidget(w)
            if hasattr(w, "valueChanged"):
                w.setToolTip("Where the evenness is judged: the range in which position decides. Set the low end to the lowest the speaker plays well.")
                w.valueChanged.connect(lambda _: self._range_changed())
        form.addRow("Bass", row)
        side.addLayout(form)

        self.btn_run = QtWidgets.QPushButton("START  (plays sound)")
        self.btn_run.setObjectName("run")
        self.btn_run.clicked.connect(lambda: self.stop() if self.loop else self.start())
        self.btn_sim = QtWidgets.QPushButton("Simulated room  (no sound)")
        self.btn_sim.clicked.connect(lambda: self.start(simulated=True))
        self.sl_back = QtWidgets.QSlider(QtCore.Qt.Horizontal, minimum=0, maximum=80, value=0)
        self.sl_back.valueChanged.connect(self._moved_back)
        self.lbl_back = QtWidgets.QLabel("Simulated microphone: at the seat")
        for w in (self.btn_run, self.btn_sim, self.lbl_back, self.sl_back):
            side.addWidget(w)
        for w in (self.lbl_back, self.sl_back):
            w.setVisible(False)

        self.lbl_score = QtWidgets.QLabel("")
        self.lbl_score.setTextFormat(QtCore.Qt.RichText)
        self.lbl_score.setToolTip(TIPS[2])
        side.addSpacing(10)
        side.addWidget(self.lbl_score)
        self.btn_keep = QtWidgets.QPushButton("Keep this position  (Space)")
        self.btn_keep.setToolTip(f"Measures for {KEEP_PERIODS * PERIOD_S:.0f} s with nothing moving, and adds the curve to the table.")
        self.btn_keep.clicked.connect(self.keep)
        side.addWidget(self.btn_keep)
        QtGui.QShortcut(QtGui.QKeySequence(QtCore.Qt.Key_Space), self, activated=self.keep)
        self.lbl_status = QtWidgets.QLabel("")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setMinimumHeight(48)
        self.lbl_status.setAlignment(QtCore.Qt.AlignTop)
        side.addWidget(self.lbl_status)
        side.addStretch(1)
        note = QtWidgets.QLabel("Put the microphone where your head is when you listen, and leave it there. Press START with the volume low, and set it "
                                "until the dashed line is well below the curve. Then move a speaker, step away, and press Space. "
                                "Do the same at each position worth trying.")
        note.setWordWrap(True)
        note.setStyleSheet(f"color: {DIM};")
        side.addWidget(note)
        holder = QtWidgets.QWidget()
        holder.setLayout(side)
        holder.setFixedWidth(300)
        lay.addWidget(holder)

        right = QtWidgets.QVBoxLayout()
        self.plot = freq_plot("level (dB)", f"<span style='color:{NOW}'>now</span> &nbsp;<span style='color:{DIM}'>dashed: the room's noise</span>")
        self.region = pg.LinearRegionItem([np.log10(v) for v in live.BASS], movable=False, brush=pg.mkBrush(255, 255, 255, 14), pen=pg.mkPen(None))
        self.region.setZValue(-10)
        self.plot.addItem(self.region)
        self.c_noise = self.plot.plot(pen=pg.mkPen(DIM, width=1, style=QtCore.Qt.DashLine), connect="finite")
        self.c_now = self.plot.plot(pen=pg.mkPen(NOW, width=3), connect="finite", name="now")
        self.c_now.setZValue(10)
        self.plot.setYRange(-25, 15, padding=0)
        self.kept_curves: list = []
        right.addWidget(self.plot, 3)
        self.graphs = GraphBar(lambda: "Live response" + (", simulated room" if self.simulated else ""))
        self.graph = self.graphs.add(self.plot, smooth=(SMOOTHING, live.SCORE_FRACTION, lambda _: self.draw()))
        right.addWidget(self.graphs)
        self.table = QtWidgets.QTableWidget(0, len(HEAD))
        self.table.setHorizontalHeaderLabels(HEAD)
        for j, tip in enumerate(TIPS):
            self.table.horizontalHeaderItem(j).setToolTip(tip)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.itemChanged.connect(self._item_changed)
        right.addWidget(self.table, 1)
        row = QtWidgets.QHBoxLayout()
        self.btn_remove = QtWidgets.QPushButton("Remove the selected position")
        self.btn_remove.clicked.connect(self.remove)
        row.addWidget(self.btn_remove)
        row.addStretch(1)
        right.addLayout(row)
        lay.addLayout(right, 1)
        for b in self.findChildren(QtWidgets.QPushButton):
            b.setAutoDefault(False)

        self.timer = QtCore.QTimer(self, interval=100)
        self.timer.timeout.connect(self._tick)
        self.setMinimumSize(900, 600)
        self.resize(1150, 760)
        self.graphs.fresh()
        self._show_running()
        self._show_score()
        self.say("Not running.")

    def say(self, text: str, colour: str = DIM):
        self.lbl_status.setText(text)
        self.lbl_status.setStyleSheet(f"color: {colour};")

    def busy(self) -> bool:
        """Whether the devices are in use."""
        return self.loop is not None and not self.simulated

    # ---- running
    def showEvent(self, event):
        super().showEvent(event)
        self._describe_devices()

    def _describe_devices(self):
        w, mic = self.win, self.win.mic_cal()
        how = "exclusive mode" if w.chk_excl.isChecked() else "shared mode: through the Windows mixer, and any correction in Equalizer APO"
        self.lbl_dev.setText(f"Output: {w.cb_out.currentText() or 'none'}\nInput: {w.cb_in.currentText() or 'none'}\n"
                             f"Mic calibration: {mic.title if mic else 'none'}\n{how}")

    def start(self, simulated: bool = False):
        if self.loop is not None:
            self.stop()
        w = self.win
        noise = live.noise_period(FS_PLAY, float(self.sp_level.value()))
        channels = SPEAKERS[self.cb_speaker.currentIndex()][1]
        try:
            if simulated:
                loop, fs, mic = live.SimulatedRoom(noise, channels, self.sl_back.value()), FS_PLAY, None
            else:
                if (w.worker is not None and w.worker.isRunning()) or w.study_running():
                    raise RuntimeError("A measurement is running: wait for it to finish.")
                if w.level_window is not None and w.level_window.loop is not None:
                    raise RuntimeError("Level check is still playing: press STOP there first.")
                out_dev, in_dev = w.cb_out.currentData(), w.cb_in.currentData()
                if out_dev is None or in_dev is None:
                    raise RuntimeError("Select an output and an input device on the front panel first.")
                from .audio_io import LiveLoop

                fs, mic = int(in_dev.default_fs), w.mic_cal()
                loop = LiveLoop(out_dev, in_dev, noise, FS_PLAY, fs, out_channel=channels, prefer_exclusive=w.chk_excl.isChecked(), ramp_s=RAMP_S)
            loop.start()
        except Exception as err:  # a device that will not open is said in the window, not thrown at the user
            self.say(str(err), BAD)
            return
        self.loop, self.simulated = loop, simulated
        self.logic = LiveResponse(fs, noise, FS_PLAY, mic)
        self.now, self.ready_at, self.keep_at, self.ticks = None, None, None, 0
        self._describe_devices()
        self._show_running()
        self.say("Listening to the room ...")
        self.timer.start()

    def stop(self):
        self.timer.stop()
        if self.loop is not None:
            loop, self.loop = self.loop, None
            loop.stop()
            self.say("Stopped. The curves stay.")
        self.keep_at = None
        self._show_running()

    def _show_running(self):
        on = self.loop is not None
        self.btn_run.setText("STOP" if on else "START  (plays sound)")
        self.btn_run.setStyleSheet(STOP_STYLE if on else "")
        self.btn_sim.setEnabled(not on)
        self.sp_level.setEnabled(not on)
        for w in (self.lbl_back, self.sl_back):
            w.setVisible(on and self.simulated)
        self.btn_keep.setEnabled(on and self.now is not None and self.keep_at is None)
        self.running.emit(on)

    def _speaker_changed(self, k: int):
        """What is on screen is of the other speaker: take it away, and wait for a whole new period."""
        if self.loop is not None:
            self.loop.play_on(SPEAKERS[k][1])
            if self.ready_at is not None:
                self.ready_at = self.logic.seconds + PERIOD_S + 0.3
        self.now = self.keep_at = None
        for c in (self.c_now, self.c_noise):
            c.setData([], [])
        self._show_running()
        self.draw_now()

    def _moved_back(self, cm: int):
        self.lbl_back.setText(f"Simulated microphone: {cm} cm behind the seat" if cm else "Simulated microphone: at the seat")
        if self.loop is not None and self.simulated:
            self.loop.back_cm = float(cm)

    def _tick(self):
        loop, m = self.loop, self.logic
        if loop is None:
            return
        m.feed(loop.read())
        self.ticks += 1
        if m.noise is None:
            if m.periods >= ROOM_PERIODS:
                if m.peak_dbfs() <= -119.0:
                    self.stop()
                    self.say("The microphone is delivering digital silence. Check that it is not muted.", BAD)
                    return
                m.mark_room()
                loop.sound_on()
                self.say("The noise is coming up ...")
            return
        if self.ready_at is None:
            if loop.gain >= 1.0:
                self.ready_at = m.seconds + PERIOD_S + 0.3
            return
        if m.seconds < self.ready_at:
            return
        if self.keep_at is not None and m.seconds >= self.keep_at:
            self._keep_now()
        if self.ticks % DRAW_EVERY == 0:
            self.now = m.now()
            self._show_running()
            self.draw_now()
            self._judge()

    def _judge(self):
        """The line under the button, unless a measurement or its outcome is there."""
        if self.keep_at is not None:
            self.say(f"Measuring: keep still, {max(self.keep_at - self.logic.seconds, 0.0):.0f} s ...", WARN)
            return
        peak = self.logic.peak_dbfs()
        if peak >= -1.0:
            self.say(f"The microphone is clipping (peak {peak:.0f} dBFS): turn down.", BAD)
        elif peak >= HOT_PEAK_DBFS:
            self.say(f"Close to the microphone's limit (peak {peak:.0f} dBFS): go no higher.", WARN)
        elif self.ticks < self.quiet_until:
            return
        elif self.now.score(self.band()) is None:
            self.say("Too quiet for the bass to be judged over the room's noise: turn up, in small steps.", WARN)
        elif self.logic.moving():
            self.say("Changing ...", WARN)
        else:
            self.say("Steady.", GOOD)

    quiet_until = 0  # a message about a position is left standing until this tick

    # ---- positions
    def band(self) -> tuple[float, float]:
        return float(self.sp_lo.value()), float(max(self.sp_hi.value(), self.sp_lo.value() + 20))

    def keep(self):
        if self.btn_keep.isEnabled():
            self.keep_at = self.logic.seconds + KEEP_PERIODS * PERIOD_S
            self._show_running()

    def _keep_now(self):
        self.keep_at = None
        self.quiet_until = self.ticks + 40
        try:
            response = self.logic.steady()
            if response.score(self.band()) is None:
                raise ValueError("too quiet for the bass to be judged over the room's noise")
        except ValueError as err:
            self.say(f"Not kept: {err}.", BAD)
            return
        self.made += 1
        name = f"Position {self.made}" + (f", {self.sl_back.value()} cm back" if self.simulated else "")
        self.positions.append(Position(name, self.cb_speaker.currentText(), response, self.simulated))
        self.say(f"Kept as {name}.", GOOD)
        self.win.position_kept(self.positions)
        self._fill_table()
        self.draw()

    def remove(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        hidden = [k for k in range(len(self.positions)) if not self._ticked(k)]
        for k in rows:
            del self.positions[k]
            hidden = [h - (h > k) for h in hidden if h != k]
        self._fill_table(hidden)
        self.draw()

    def _ticked(self, k: int) -> bool:
        it = self.table.item(k, 0)
        return it is None or it.checkState() == QtCore.Qt.Checked

    @staticmethod
    def colour(k: int) -> str:
        return SPOT_COLOURS[k % len(SPOT_COLOURS)]

    def _fill_table(self, hidden=None):
        hidden = [k for k in range(len(self.positions)) if not self._ticked(k)] if hidden is None else hidden
        best = live.best_of(self.positions, self.band())
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.positions))
        for k, p in enumerate(self.positions):
            s = p.response.score(self.band())
            cells = (p.name, p.speaker, f"{s.uneven_db:.1f} dB" + ("  best" if k in best else "") if s else "too much noise",
                     f"{s.dip_db:.1f} dB at {s.dip_hz:.0f} Hz" if s else "-", f"{s.level_db:+.1f} dB" if s else "-")
            for j, text in enumerate(cells):
                it = QtWidgets.QTableWidgetItem(text)
                it.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
                if j == 0:
                    it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEditable)
                    it.setCheckState(QtCore.Qt.Unchecked if k in hidden else QtCore.Qt.Checked)
                    it.setForeground(QtGui.QColor(self.colour(k)))
                elif k in best and j == 2:
                    it.setForeground(QtGui.QColor(GOOD))
                self.table.setItem(k, j, it)
        self.table.blockSignals(False)
        self.btn_remove.setEnabled(bool(self.positions))
        self._show_score()

    def _item_changed(self, it):
        if it.column() == 0:
            self.positions[it.row()].name = it.text().strip() or self.positions[it.row()].name
            self.draw()
            self._show_score()

    def _range_changed(self):
        self.region.setRegion([np.log10(v) for v in self.band()])
        self._fill_table()

    # ---- display
    def draw(self):
        for c in self.kept_curves:
            self.plot.removeItem(c)
        self.kept_curves = []
        for k, p in enumerate(self.positions):
            if self._ticked(k):
                g, db, _ = p.response.curve(self.graph.smoothing)
                self.kept_curves.append(self.plot.plot(g, db, pen=pg.mkPen(self.colour(k), width=1.5), connect="finite", name=p.name))
        self.draw_now()

    def draw_now(self):
        if self.now is not None:
            g, db, noise = self.now.curve(self.graph.smoothing)
            self.c_now.setData(g, db)
            self.c_noise.setData(g, noise)
        self.graphs.show_values()
        self._show_score()

    def _show_score(self):
        """Large, to be read from beside the speaker."""
        s = self.now.score(self.band()) if self.now is not None else None
        same = [p for p in self.positions if p.speaker == self.cb_speaker.currentText() and p.simulated == self.simulated]
        scores = [(v.uneven_db, p.name) for p in same if (v := p.response.score(self.band()))]
        best = min(scores) if scores else None
        colour = "#f0f4f8" if s is None or best is None else GOOD if s.uneven_db <= best[0] + live.SAME_DB else WARN
        lo, hi = self.band()
        self.lbl_score.setText(
            f"<div style='color:{GRID_FG}'>Bass unevenness, {lo:.0f} to {hi:.0f} Hz</div>"
            f"<div style='font-size:40px; font-weight:600; color:{colour}'>{f'{s.uneven_db:.1f} dB' if s else '--'}</div>"
            + (f"<div style='color:{GRID_FG}'>best kept: {best[0]:.1f} dB</div>" if best else f"<div style='color:{DIM}'>none kept yet</div>"))

    # ---- the end
    def keyPressEvent(self, event):
        if event.key() == QtCore.Qt.Key_Escape and not self.isWindow():
            self.stop()  # as a part of the Place page there is no window to close, but quiet is what is wanted
        else:
            super().keyPressEvent(event)

    def hideEvent(self, event):
        if not event.spontaneous():  # closed, also with the front panel; minimised is spontaneous
            self.stop()
        super().hideEvent(event)
