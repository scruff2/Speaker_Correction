"""Correct songs: apply a left and a right correction to a list of songs.

A window of its own, opened from the Correction group of the front panel.
Each speaker has the correction that was measured for it, so the left channel
of every song goes through one and the right channel through the other. The
originals are never changed; corrected copies are written to one folder.

The work itself is in `batch.py`, shared with the command line.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from .batch import (Job, correct_songs, describe_format, find_songs, is_corrected_copy, load_settings, pick_pair, plan,
                    save_settings, song_info)
from .apo import RATES, device_pattern, export_apo, headroom_db, safe_name
from .correct import Correction, list_corrections
from .correction_view import fmt_freq, same_correction
from .graph_bar import GraphBar
from .ui_common import BAD, BG, CH1, CH2, DIM, GOOD, WARN, set_log_freq_ticks

F_LO, F_HI = 20.0, 20000.0
COL_SONG, COL_FORMAT, COL_RESULT = 0, 1, 2


class _Batch(QtCore.QThread):
    """Writes the corrected copies off the GUI thread, one song at a time."""

    row_started = QtCore.Signal(int)
    row_done = QtCore.Signal(int, object)

    def __init__(self, left: Correction, right: Correction, jobs: list[Job], parent=None, distortion=None, volume_db=0.0):
        super().__init__(parent)
        self.distortion, self.volume_db = distortion, volume_db
        self.left, self.right, self.jobs = left, right, jobs
        self.stop = False

    def run(self):
        correct_songs(self.left, self.right, self.jobs, on_start=self.row_started.emit, on_result=self.row_done.emit,
                      should_stop=lambda: self.stop, distortion=self.distortion, volume_db=self.volume_db)


class CorrectSongsDialog(QtWidgets.QDialog):
    def __init__(self, parent, correction_dir: Path, out_dir: Path, start_dir: Path | None = None,
                 settings_path: Path | None = None, device_names=()):
        super().__init__(parent)
        self.setWindowTitle("Correct songs")
        self.setWindowFlag(QtCore.Qt.WindowMaximizeButtonHint, True)
        self.setAcceptDrops(True)
        self.correction_dir = Path(correction_dir)
        self.settings_path = settings_path
        self.device_names = list(device_names)  # playback devices, as the front panel lists them
        self.apo_dir = Path(out_dir).parent / "equalizer_apo"
        self.settings = load_settings(settings_path)  # the setup the window was last used with
        remembered = Path(self.settings.get("songs_folder", "")) if self.settings.get("songs_folder") else None
        self.start_dir = Path(start_dir) if start_dir else remembered if remembered and remembered.is_dir() else Path.home() / "Music"
        out_dir = Path(self.settings.get("out_dir") or out_dir)
        self.corrections: list[Correction] = []
        self.songs: list[Path] = []
        self.infos: dict[Path, dict | None] = {}
        self.jobs: list[Job] = []
        self.results: dict[Path, dict] = {}  # results of the last run, kept until the song or the setup changes
        self.batch: _Batch | None = None
        self.curves: list = []

        lay = QtWidgets.QVBoxLayout(self)

        # ---- corrections
        box = QtWidgets.QGroupBox("Corrections")
        h = QtWidgets.QHBoxLayout(box)
        form = QtWidgets.QGridLayout()
        self.cmb = {}
        for row, (side, colour) in enumerate((("Left", CH1), ("Right", CH2))):
            lab = QtWidgets.QLabel(f"{side} speaker")
            lab.setStyleSheet(f"color: {colour}; font-weight: 600;")
            cmb = QtWidgets.QComboBox()
            cmb.setMinimumWidth(250)
            cmb.setToolTip(f"The correction every song's {side.lower()} channel goes through.")
            form.addWidget(lab, 2 * row, 0)
            form.addWidget(cmb, 2 * row + 1, 0)
            self.cmb[side] = cmb
        self.lbl_pair = QtWidgets.QLabel("")
        self.lbl_pair.setWordWrap(True)
        self.lbl_pair.setStyleSheet(f"color: {DIM};")
        form.addWidget(self.lbl_pair, 4, 0)
        self.btn_apo = QtWidgets.QPushButton("Export for Equalizer APO...")
        self.btn_apo.setToolTip("Write this pair as files for Equalizer APO, a system-wide equaliser for Windows.\n"
                                "It then corrects everything played to the device, streaming included, with no\n"
                                "corrected files.")
        form.addWidget(self.btn_apo, 5, 0)
        # What the speakers add of their own, taken out beforehand (Distortion test).
        self.models: list = []
        self.cmb_model = {}
        line = QtWidgets.QHBoxLayout()
        for side in ("Left", "Right"):
            cmb = QtWidgets.QComboBox()
            cmb.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            cmb.setMinimumContentsLength(6)
            cmb.setToolTip(f"The {side.lower()} speaker's distortion correction, from Tools > Distortion test. Choose both or neither.\n"
                           "It goes into the corrected copies only: Equalizer APO cannot do it.")
            line.addWidget(cmb, 1)
            self.cmb_model[side] = cmb
        form.addWidget(QtWidgets.QLabel("Distortion correction, left and right"), 6, 0)
        form.addLayout(line, 7, 0)
        line = QtWidgets.QHBoxLayout()
        self.sp_volume = QtWidgets.QDoubleSpinBox(minimum=-40, maximum=20, value=0, decimals=1, suffix=" dB")
        self.sp_volume.setToolTip("How far from its position in the distortion test the volume control will be when the songs are played.\n"
                                  "Distortion depends on how loud it is: the correction is right at one volume only.")
        line.addWidget(QtWidgets.QLabel("Volume against the test"))
        line.addWidget(self.sp_volume)
        form.addLayout(line, 8, 0)
        form.setRowStretch(9, 1)
        holder = QtWidgets.QWidget()
        holder.setLayout(form)
        holder.setMaximumWidth(330)
        h.addWidget(holder)
        right = QtWidgets.QVBoxLayout()
        self.plot = pg.PlotWidget(background=BG)
        p = self.plot.getPlotItem()
        p.setLogMode(x=True, y=False)
        set_log_freq_ticks(p)
        p.setLabel("bottom", "frequency (Hz)")
        p.setLabel("left", "gain (dB)")
        p.showGrid(x=True, y=True, alpha=0.25)
        for name in ("left", "bottom"):
            p.getAxis(name).enableAutoSIPrefix(False)
        p.setXRange(np.log10(F_LO), np.log10(F_HI), padding=0)
        p.addItem(pg.InfiniteLine(pos=0.0, angle=0, pen=pg.mkPen("#d6dde4", width=1)))
        self.cursor = pg.InfiniteLine(angle=90, pen=pg.mkPen("#ffffff", style=QtCore.Qt.DashLine))
        self.cursor.setVisible(False)
        p.addItem(self.cursor)
        self.plot.setMinimumHeight(170)
        right.addWidget(self.plot, 1)
        self.graphs = GraphBar(lambda: "Corrections chosen")
        self.graphs.add(self.plot)
        right.addWidget(self.graphs)
        self.readout = QtWidgets.QLabel("")
        self.readout.setObjectName("value")
        self.readout.setTextFormat(QtCore.Qt.RichText)
        right.addWidget(self.readout)
        h.addLayout(right, 1)
        lay.addWidget(box, 2)

        # ---- songs
        box = QtWidgets.QGroupBox("Songs")
        v = QtWidgets.QVBoxLayout(box)
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderLabels(["Song", "Format", "Result"])
        self.tree.setRootIsDecorated(False)
        self.tree.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.tree.setUniformRowHeights(True)
        self.tree.setMinimumHeight(150)
        self.tree.header().setStretchLastSection(True)
        self.tree.setColumnWidth(COL_SONG, 380)
        self.tree.setColumnWidth(COL_FORMAT, 210)
        v.addWidget(self.tree, 1)
        row = QtWidgets.QHBoxLayout()
        self.btn_files = QtWidgets.QPushButton("Add files...")
        self.btn_folder = QtWidgets.QPushButton("Add folder...")
        self.btn_folder.setToolTip("Add every WAV file at the top level of a folder.")
        self.btn_remove = QtWidgets.QPushButton("Remove selected")
        self.btn_clear = QtWidgets.QPushButton("Clear")
        for b in (self.btn_files, self.btn_folder, self.btn_remove, self.btn_clear):
            row.addWidget(b)
        hint = QtWidgets.QLabel("or drag WAV files and folders here from File Explorer")
        hint.setStyleSheet(f"color: {DIM};")
        row.addWidget(hint, 1)
        v.addLayout(row)
        lay.addWidget(box, 3)

        # ---- output
        box = QtWidgets.QGroupBox("Corrected copies")
        g = QtWidgets.QGridLayout(box)
        self.ed_dir = QtWidgets.QLineEdit(str(out_dir))
        self.btn_dir = QtWidgets.QPushButton("Browse...")
        self.ed_suffix = QtWidgets.QLineEdit(str(self.settings.get("suffix", "corrected")))
        self.ed_suffix.setToolTip("Goes in brackets after the song's name, so the copy cannot be mistaken for the original.")
        self.lbl_example = QtWidgets.QLabel("")
        self.lbl_example.setStyleSheet(f"color: {DIM};")
        g.addWidget(QtWidgets.QLabel("Folder"), 0, 0)
        g.addWidget(self.ed_dir, 0, 1)
        g.addWidget(self.btn_dir, 0, 2)
        g.addWidget(QtWidgets.QLabel("Name ending"), 1, 0)
        g.addWidget(self.ed_suffix, 1, 1)
        g.addWidget(self.lbl_example, 2, 1, 1, 2)
        g.setColumnStretch(1, 1)
        lay.addWidget(box)

        # ---- run
        row = QtWidgets.QHBoxLayout()
        self.lbl_status = QtWidgets.QLabel("")
        self.lbl_status.setObjectName("status")
        self.lbl_status.setWordWrap(True)
        row.addWidget(self.lbl_status, 1)
        self.btn_open = QtWidgets.QPushButton("Open folder")
        self.btn_open.setToolTip("Show the folder of corrected copies in File Explorer.")
        self.btn_start = QtWidgets.QPushButton("START")
        self.btn_start.setObjectName("run")
        self.btn_start.setMinimumWidth(110)
        self.btn_close = QtWidgets.QPushButton("Close")
        for b in (self.btn_open, self.btn_start, self.btn_close):
            row.addWidget(b)
        lay.addLayout(row)

        self.btn_apo.clicked.connect(self.open_apo_export)
        self.btn_files.clicked.connect(self._add_files_dialog)
        self.btn_folder.clicked.connect(self._add_folder_dialog)
        self.btn_remove.clicked.connect(self.remove_selected)
        self.btn_clear.clicked.connect(self.clear)
        self.btn_dir.clicked.connect(self._browse_dir)
        self.btn_open.clicked.connect(self._open_folder)
        self.btn_start.clicked.connect(self._start_or_stop)
        self.btn_close.clicked.connect(self.close)
        self.ed_dir.textChanged.connect(lambda _: self._setup_changed())
        self.ed_suffix.textChanged.connect(lambda _: self._setup_changed())
        for cmb in self.cmb.values():
            cmb.currentIndexChanged.connect(lambda _: self._pair_changed())
        for cmb in self.cmb_model.values():
            cmb.currentIndexChanged.connect(lambda _: self._setup_changed())
        self.sp_volume.valueChanged.connect(lambda _: self._setup_changed())
        self.tree.itemSelectionChanged.connect(self._update_buttons)
        self.proxy = pg.SignalProxy(p.scene().sigMouseMoved, rateLimit=30, slot=self._moved)

        self.setMinimumSize(880, 640)
        self.resize(980, 760)
        self.reload_corrections()

    # ---------------------------------------------------------- corrections
    def reload_corrections(self):
        """Read the corrections folder again, keeping the present choice where it still exists."""
        keep = {side: self.chosen(side) for side in self.cmb}
        self.corrections = list_corrections(self.correction_dir)
        left, right = pick_pair(self.corrections)
        first = {"Left": left, "Right": right}
        for side in first:  # the pair used last time, if its files are still there
            name = self.settings.get(side.lower())
            first[side] = next((c for c in self.corrections if name and Path(c.path).name == name), first[side])
        for side, cmb in self.cmb.items():
            cmb.blockSignals(True)
            cmb.clear()
            for c in self.corrections:
                cmb.addItem(c.title)
                cmb.setItemData(cmb.count() - 1, c.describe(), QtCore.Qt.ToolTipRole)
            want = keep[side] or first[side]
            k = next((i for i, c in enumerate(self.corrections) if same_correction(c, want)), -1) if want else -1
            cmb.setCurrentIndex(k)
            cmb.blockSignals(False)
        from .distortion import list_models

        picked = {side: self.chosen_model(side) for side in self.cmb_model}
        self.models = list_models(self.correction_dir)
        for side, cmb in self.cmb_model.items():
            cmb.blockSignals(True)
            cmb.clear()
            cmb.addItems(["none", *(m.title for m in self.models)])
            k = next((i for i, m in enumerate(self.models) if picked[side] and m.path == picked[side].path), -1)
            cmb.setCurrentIndex(k + 1)
            cmb.setEnabled(bool(self.models))
            cmb.blockSignals(False)
        self._pair_changed()

    def chosen_model(self, side: str):
        k = self.cmb_model[side].currentIndex() - 1
        return self.models[k] if 0 <= k < len(self.models) else None

    def distortion(self) -> list | None:
        """Both speakers' models, or None. Raises ValueError if only one is chosen."""
        pair = [self.chosen_model("Left"), self.chosen_model("Right")]
        if any(pair) and not all(pair):
            raise ValueError("Choose a distortion correction for both speakers, or for neither.")
        return pair if all(pair) else None

    def chosen(self, side: str) -> Correction | None:
        k = self.cmb[side].currentIndex()
        return self.corrections[k] if 0 <= k < len(self.corrections) else None

    def set_pair(self, left: Correction | None, right: Correction | None):
        for side, want in (("Left", left), ("Right", right)):
            k = next((i for i, c in enumerate(self.corrections) if same_correction(c, want)), -1) if want else -1
            self.cmb[side].setCurrentIndex(k)

    def pair_note(self) -> tuple[str, str]:
        """What to say under the two lists, and its colour."""
        left, right = self.chosen("Left"), self.chosen("Right")
        if not self.corrections:
            return "No saved corrections yet. Design one in Music run or Sweep mode first.", WARN
        if left is None or right is None:
            return "Choose a correction for each speaker.", WARN
        if same_correction(left, right):
            return "Both speakers have the same correction. That is right only if one measurement stands for both.", WARN
        lines = []
        for side, c in (("Left", left), ("Right", right)):
            inb = (c.f >= c.band[0]) & (c.f <= c.band[1])
            lines.append(f"{side}: {c.band[0]:.0f} Hz to {fmt_freq(c.band[1])}, "
                         f"{np.min(c.gain_db[inb]):+.1f} to {np.max(c.gain_db[inb]):+.1f} dB, from {c.source or 'an unknown run'}")
        return "\n".join(lines), DIM

    def _pair_changed(self):
        p = self.plot.getPlotItem()
        for c in self.curves:
            p.removeItem(c)
        self.curves = []
        lo, hi = -3.0, 3.0
        for side, colour in (("Left", CH1), ("Right", CH2)):
            c = self.chosen(side)
            if c is None:
                continue
            sel = (c.f >= F_LO) & (c.f <= F_HI)
            self.curves.append(p.plot(c.f[sel], c.gain_db[sel], pen=pg.mkPen(colour, width=2), name=side))
            self.curves[-1].setZValue(1 if side == "Left" else 0)
            lo, hi = min(lo, float(np.min(c.gain_db[sel]))), max(hi, float(np.max(c.gain_db[sel])))
        margin = max(1.0, 0.08 * (hi - lo))
        p.setYRange(lo - margin, hi + margin, padding=0)
        self.graphs.fresh()
        text, colour = self.pair_note()
        self.lbl_pair.setText(text)
        self.lbl_pair.setStyleSheet(f"color: {colour};")
        self.readout.setText(f"<span style='color:{CH1}'>Left</span> &nbsp; <span style='color:{CH2}'>Right</span>"
                             f" &nbsp; <span style='color:{DIM}'>move the pointer over the plot to read the gains</span>")
        self._setup_changed()

    def _moved(self, event):
        pos = event[0]
        if not self.plot.sceneBoundingRect().contains(pos):
            return
        x = self.plot.getPlotItem().vb.mapSceneToView(pos).x()
        hz = float(10.0 ** x)
        if not (F_LO <= hz <= F_HI):
            return
        self.cursor.setVisible(True)
        self.cursor.setValue(x)
        parts = []
        for side, colour in (("Left", CH1), ("Right", CH2)):
            c = self.chosen(side)
            if c is not None:
                parts.append(f"<span style='color:{colour}'>{side} {float(c.gain_at(np.array([hz]))[0]):+.1f} dB</span>")
        self.readout.setText(f"{fmt_freq(hz)} &nbsp; " + " &nbsp; ".join(parts))

    def open_apo_export(self):
        left, right = self.chosen("Left"), self.chosen("Right")
        if left is None or right is None:
            return
        apo = self.settings.get("apo", {}) if isinstance(self.settings.get("apo"), dict) else {}
        dlg = ApoExportDialog(self, left, right, self.device_names, Path(apo.get("out_dir") or self.apo_dir),
                              apo.get("name") or self._apo_name(), apo.get("device", ""))
        dlg.exec()
        self.apo_setup = dlg.setup()
        self.remember()

    def _apo_name(self) -> str:
        """A first name for the export: the name ending without its leading "corrected"."""
        s = self.ed_suffix.text().strip()
        s = s[len("corrected"):].lstrip(" ,") if s.lower().startswith("corrected") else s
        return s or "speakercal"

    # ---------------------------------------------------------------- songs
    def add_paths(self, paths) -> tuple[int, int]:
        """Add files and folders to the list. Returns (songs added, files left out)."""
        songs, left_out = find_songs(paths)
        new = [s for s in songs if s not in self.songs]
        for s in new:
            self.songs.append(s)
            self.infos[s] = song_info(s)
        self._rebuild()
        if new or left_out:
            bits = [f"{len(new)} added"]
            already = sum(1 for q in left_out if is_corrected_copy(q))
            if already:
                bits.append(f"{already} left out as already corrected")
            if len(left_out) - already:
                bits.append(f"{len(left_out) - already} left out as not WAV")
            self._say(", ".join(bits), DIM)
        return len(new), len(left_out)

    def remove_selected(self):
        gone = {self.tree.indexOfTopLevelItem(it) for it in self.tree.selectedItems()}
        self.songs = [s for k, s in enumerate(self.songs) if k not in gone]
        self._rebuild()

    def clear(self):
        self.songs = []
        self.results = {}
        self._rebuild()

    def _setup_changed(self):
        """The folder, the name ending or the pair changed: earlier results no longer describe what Start would do."""
        self.results = {}
        self._rebuild()

    def _rebuild(self):
        """Redraw the list from the songs and the present setup."""
        if not hasattr(self, "tree"):
            return
        out_dir = Path(self.ed_dir.text().strip() or ".")
        suffix = self.ed_suffix.text()
        self.jobs = plan(self.songs, out_dir, suffix)
        self.tree.clear()
        for job in self.jobs:
            it = QtWidgets.QTreeWidgetItem([job.song.name, describe_format(self.infos.get(job.song)), ""])
            it.setToolTip(COL_SONG, str(job.song))
            self.tree.addTopLevelItem(it)
            self._show_state(it, job, self.results.get(job.song))
        example = self.jobs[0].out.name if self.jobs else f"<song> ({suffix.strip()}).wav" if suffix.strip() else "<song>.wav"
        self.lbl_example.setText(f"for example: {example}")
        self._update_buttons()

    def _show_state(self, it: QtWidgets.QTreeWidgetItem, job: Job, result: dict | None, writing: bool = False):
        if writing:
            text, colour = "writing ...", CH2
        elif result is not None and result["ok"]:
            text, colour = f"written, {result['message']}", GOOD
        elif result is not None:
            text, colour = f"not written: {result['message']}", BAD
        elif job.problem:
            text, colour = f"cannot be written: {job.problem}", BAD
        elif job.exists:
            text, colour = "ready; replaces the copy already there", WARN
        else:
            text, colour = "ready", DIM
        it.setText(COL_RESULT, text)
        it.setToolTip(COL_RESULT, f"{text}\n{job.out}")
        it.setForeground(COL_RESULT, QtGui.QBrush(QtGui.QColor(colour)))

    def ready_jobs(self) -> list[int]:
        return [k for k, j in enumerate(self.jobs) if not j.problem]

    def _update_buttons(self):
        busy = self.batch is not None
        ok = self.chosen("Left") is not None and self.chosen("Right") is not None and bool(self.ready_jobs())
        self.btn_start.setText("STOP" if busy else "START")
        self.btn_start.setEnabled(busy or ok)
        for w in (self.btn_files, self.btn_folder, self.btn_clear, self.btn_dir, self.ed_dir, self.ed_suffix,
                  self.cmb["Left"], self.cmb["Right"]):
            w.setEnabled(not busy)
        for w in (*self.cmb_model.values(), self.sp_volume):
            w.setEnabled(not busy and bool(self.models))
        self.btn_apo.setEnabled(self.chosen("Left") is not None and self.chosen("Right") is not None)
        self.btn_remove.setEnabled(not busy and bool(self.tree.selectedItems()))
        self.btn_clear.setEnabled(not busy and bool(self.songs))

    # ------------------------------------------------------------ dialogs
    def _add_files_dialog(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Add songs", str(self.start_dir), "WAV audio (*.wav)")
        if paths:
            self.start_dir = Path(paths[0]).parent
            self.add_paths(paths)

    def _add_folder_dialog(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Add a folder of songs", str(self.start_dir))
        if path:
            self.start_dir = Path(path)
            added, left_out = self.add_paths([path])
            if not added and not left_out:
                self._say("That folder has no WAV files at its top level.", WARN)

    def _browse_dir(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder for the corrected copies", self.ed_dir.text())
        if path:
            self.ed_dir.setText(str(Path(path)))

    def _open_folder(self):
        folder = Path(self.ed_dir.text().strip() or ".")
        if not folder.is_dir():
            self._say("That folder does not exist yet. It is made when the first copy is written.", WARN)
            return
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(folder)))

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and self.batch is None:
            event.acceptProposedAction()

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls() and self.batch is None:
            event.acceptProposedAction()

    def dropEvent(self, event):
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if paths and self.batch is None:
            event.acceptProposedAction()
            self.add_paths(paths)

    # ------------------------------------------------------------------ run
    def _start_or_stop(self):
        if self.batch is not None:
            self.batch.stop = True
            self._say("Stopping after the song being written ...", WARN)
            self.btn_start.setEnabled(False)
            return
        self.start()

    def start(self) -> bool:
        left, right = self.chosen("Left"), self.chosen("Right")
        if left is None or right is None or not self.ready_jobs() or self.batch is not None:
            return False
        try:
            distortion = self.distortion()
        except ValueError as err:
            self._say(str(err), BAD)
            return False
        self.results = {}
        self._rebuild()
        self.remember()
        self.batch = _Batch(left, right, list(self.jobs), self, distortion, float(self.sp_volume.value()))
        self.batch.row_started.connect(self._row_started)
        self.batch.row_done.connect(self._row_done)
        self.batch.finished.connect(self._finished)
        self._update_buttons()
        self._say(f"Writing {len(self.ready_jobs())} corrected copies ...", CH2)
        self.batch.start()
        return True

    def _row_started(self, k: int):
        it = self.tree.topLevelItem(k)
        if not self.jobs[k].problem:
            self._show_state(it, self.jobs[k], None, writing=True)
            self.tree.scrollToItem(it)

    def _row_done(self, k: int, result: dict):
        job = self.jobs[k]
        if not job.problem:
            self.results[job.song] = result
        self._show_state(self.tree.topLevelItem(k), job, self.results.get(job.song))

    def _finished(self):
        stopped = self.batch.stop
        self.batch = None
        done = sum(1 for r in self.results.values() if r["ok"])
        failed = sum(1 for r in self.results.values() if not r["ok"]) + sum(1 for j in self.jobs if j.problem)
        left_over = len(self.jobs) - done - failed
        bits = [f"{done} written to {self.ed_dir.text().strip()}"]
        if failed:
            bits.append(f"{failed} not written")
        if stopped and left_over:
            bits.append(f"stopped with {left_over} to go")
        self._say(", ".join(bits), BAD if failed else WARN if stopped and left_over else GOOD)
        for job in self.jobs:  # a copy just written is now "already there" for the next run
            job.exists = job.out.exists()
        self._update_buttons()

    def _say(self, text: str, colour: str):
        self.lbl_status.setText(text)
        self.lbl_status.setStyleSheet(f"color: {colour};")

    def remember(self):
        """Keep the present setup for the next time the window is opened."""
        left, right = self.chosen("Left"), self.chosen("Right")
        # Other windows keep their own entries in the same file; those are left as they are.
        self.settings = {**load_settings(self.settings_path),
                         "left": Path(left.path).name if left and left.path else "",
                         "right": Path(right.path).name if right and right.path else "",
                         "suffix": self.ed_suffix.text().strip(), "out_dir": self.ed_dir.text().strip(),
                         "songs_folder": str(self.start_dir),
                         "apo": getattr(self, "apo_setup", None) or self.settings.get("apo", {})}
        save_settings(self.settings_path, self.settings)

    def closeEvent(self, event):
        if self.batch is not None:
            self.batch.stop = True
            self.batch.wait()
        self.remember()
        super().closeEvent(event)


ANY_DEVICE = "Any device Equalizer APO is installed on"


class ApoExportDialog(QtWidgets.QDialog):
    """Write the chosen pair as files for Equalizer APO, and say what to do with them."""

    def __init__(self, parent, left: Correction, right: Correction, device_names, out_dir: Path, name: str, device: str = ""):
        super().__init__(parent)
        self.setWindowTitle("Export for Equalizer APO")
        self.left, self.right = left, right
        self.info: dict | None = None
        lay = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel(
            "Equalizer APO is a free system-wide equaliser for Windows. With this pair loaded in it, everything played "
            "to the device in shared mode is corrected, streaming included, and no corrected files are needed. "
            "This writes the files it needs; installing it and pointing it at them is done by hand.")
        intro.setWordWrap(True)
        lay.addWidget(intro)
        pair = QtWidgets.QLabel(f"<span style='color:{CH1}'>Left: {left.title}</span><br>"
                                f"<span style='color:{CH2}'>Right: {right.title}</span>")
        pair.setTextFormat(QtCore.Qt.RichText)
        lay.addWidget(pair)

        g = QtWidgets.QGridLayout()
        self.ed_name = QtWidgets.QLineEdit(name)
        self.ed_name.setToolTip("Names the folder and the files. Letters, digits, hyphen and underscore are kept;\n"
                                "anything else becomes an underscore, so that the configuration cannot be misread.")
        self.cmb_device = QtWidgets.QComboBox()
        self.cmb_device.setEditable(True)
        self.cmb_device.addItem(ANY_DEVICE)
        for d in device_names:
            pat = device_pattern(d)
            if pat and self.cmb_device.findText(pat) < 0:
                self.cmb_device.addItem(pat)
        self.cmb_device.setCurrentText(device or ANY_DEVICE)
        self.cmb_device.setToolTip("Limits the correction to one playback device. The words must all appear in the device's\n"
                                   "name as Windows shows it. If they do not match, the correction is not applied and\n"
                                   "nothing says so. The list is editable.")
        self.ed_dir = QtWidgets.QLineEdit(str(out_dir))
        self.btn_dir = QtWidgets.QPushButton("Browse...")
        g.addWidget(QtWidgets.QLabel("Name"), 0, 0)
        g.addWidget(self.ed_name, 0, 1, 1, 2)
        g.addWidget(QtWidgets.QLabel("Device"), 1, 0)
        g.addWidget(self.cmb_device, 1, 1, 1, 2)
        g.addWidget(QtWidgets.QLabel("Folder"), 2, 0)
        g.addWidget(self.ed_dir, 2, 1)
        g.addWidget(self.btn_dir, 2, 2)
        g.setColumnStretch(1, 1)
        lay.addLayout(g)
        self.lbl_plan = QtWidgets.QLabel("")
        self.lbl_plan.setStyleSheet(f"color: {DIM};")
        self.lbl_plan.setWordWrap(True)
        lay.addWidget(self.lbl_plan)
        self.txt = QtWidgets.QLabel("")
        self.txt.setObjectName("value")
        self.txt.setWordWrap(True)
        self.txt.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        lay.addWidget(self.txt)
        lay.addStretch(1)

        row = QtWidgets.QHBoxLayout()
        row.addStretch(1)
        self.btn_open = QtWidgets.QPushButton("Open folder")
        self.btn_open.setEnabled(False)
        self.btn_export = QtWidgets.QPushButton("EXPORT")
        self.btn_export.setObjectName("run")
        self.btn_export.setMinimumWidth(110)
        self.btn_close = QtWidgets.QPushButton("Close")
        for b in (self.btn_open, self.btn_export, self.btn_close):
            row.addWidget(b)
        lay.addLayout(row)

        self.btn_dir.clicked.connect(self._browse)
        self.btn_open.clicked.connect(self._open)
        self.btn_export.clicked.connect(self.export)
        self.btn_close.clicked.connect(self.accept)
        self.ed_name.textChanged.connect(lambda _: self._plan())
        self.ed_dir.textChanged.connect(lambda _: self._plan())
        self.setMinimumWidth(780)
        self._plan()

    def device(self) -> str:
        text = self.cmb_device.currentText().strip()
        return "" if text == ANY_DEVICE else text

    def setup(self) -> dict:
        return {"name": self.ed_name.text().strip(), "device": self.device(), "out_dir": self.ed_dir.text().strip()}

    def _plan(self):
        stem = safe_name(self.ed_name.text())
        folder = Path(self.ed_dir.text().strip() or ".") / stem
        rates = ", ".join(f"{fs / 1000:g}" for fs in RATES)
        note = "  It exists: files of the same name are replaced." if folder.exists() else ""
        self.lbl_plan.setText(f"Writes {folder}{note}\nExact filter at {rates} kHz, graphic equaliser at any other rate. "
                              f"Headroom -{headroom_db(self.left, self.right):.1f} dB.")

    def _browse(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Folder for the export", self.ed_dir.text())
        if path:
            self.ed_dir.setText(str(Path(path)))

    def _open(self):
        if self.info is not None:
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(self.info["folder"])))

    def export(self) -> bool:
        try:
            self.info = export_apo(self.left, self.right, Path(self.ed_dir.text().strip() or "."), self.ed_name.text(),
                                   self.device())
        except OSError as err:
            self.txt.setText(f"Not written: {err}")
            self.txt.setStyleSheet(f"color: {BAD};")
            return False
        self.txt.setStyleSheet(f"color: {GOOD};")
        self.txt.setText(f"Written: {len(self.info['impulses']) + 3} files in {self.info['folder']}\n\n"
                         "1. Copy that folder into C:\\Program Files\\EqualizerAPO\\config\n"
                         f"2. In config.txt there, use the line:   {self.info['include']}\n\n"
                         "README.txt in the folder has the full steps and how to check the result.")
        self.btn_open.setEnabled(True)
        self._plan()
        return True
