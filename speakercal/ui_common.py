"""Colours, style sheet and helpers shared by the front-panel modules."""
from __future__ import annotations

from pathlib import Path

from PySide6 import QtCore

CAPTURE_DIR = Path(__file__).resolve().parent.parent / "captures"
SETTINGS = CAPTURE_DIR.parent / "correct_songs_settings.json"  # what every window remembers

BG = "#0b0e11"
PANEL = "#14181d"
GRID_FG = "#9aa4ae"
CH1 = "#ffd400"  # played
CH2 = "#00d8ff"  # recorded
CH3 = "#6ee06e"  # third trace in the clock view (piecewise)
RES = "#ff6ad5"  # residual in the music view
DIM = "#7a848e"
WARN = "#ffb020"
BAD = "#ff5a5a"
GOOD = "#6ee06e"

STYLE = f"""
QWidget {{ background: {PANEL}; color: #d6dde4; font-size: 12px; }}
QMainWindow, QSplitter {{ background: {BG}; }}
QGroupBox {{ border: 1px solid #2a323b; border-radius: 4px; margin-top: 14px; padding: 8px 6px 6px 6px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 4px; color: {GRID_FG}; }}
QPushButton {{ background: #222a33; border: 1px solid #3a4550; border-radius: 4px; padding: 6px 10px; }}
QPushButton:hover {{ border-color: #6b7a88; }}
QPushButton:disabled {{ color: #5c6670; }}
QPushButton#run {{ background: #1d4d2b; border-color: #2f7a45; font-weight: 600; }}
QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {{ background: #0f1317; border: 1px solid #2a323b; border-radius: 3px;
    padding: 2px 4px; min-height: 22px; }}
QPushButton {{ min-height: 20px; }}
QCheckBox {{ min-height: 20px; }}
QScrollArea {{ border: none; }}
QScrollBar:vertical {{ background: {PANEL}; width: 10px; margin: 0; }}
QScrollBar::handle:vertical {{ background: #3a4550; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QMenuBar {{ background: {BG}; border-bottom: 1px solid #2a323b; }}
QMenuBar::item {{ background: transparent; padding: 4px 10px; }}
QMenuBar::item:selected {{ background: #222a33; }}
QMenu {{ background: {PANEL}; border: 1px solid #3a4550; }}
QMenu::item {{ padding: 5px 28px 5px 14px; }}
QMenu::item:selected {{ background: #2c3742; }}
QTreeWidget, QListWidget {{ background: #0f1317; border: 1px solid #2a323b; border-radius: 3px; }}
QHeaderView::section {{ background: {PANEL}; color: {GRID_FG}; border: none; border-bottom: 1px solid #2a323b; padding: 4px 6px; }}
QLabel#value {{ font-family: Consolas, 'Cascadia Mono', monospace; font-size: 13px; color: #f0f4f8; }}
QLabel#status {{ font-family: Consolas, monospace; color: {GRID_FG}; }}
"""


class Worker(QtCore.QThread):
    """Runs one job off the GUI thread and reports the result or a message."""

    ok = QtCore.Signal(object)
    failed = QtCore.Signal(str)
    progress = QtCore.Signal(str)  # a job may emit this to update the status line while it runs

    def __init__(self, job, parent=None):
        super().__init__(parent)
        self._job = job

    def run(self):
        try:
            self.ok.emit(self._job())
        except Exception as err:  # surface every failure on the front panel
            friendly = getattr(err, "friendly", False)
            self.failed.emit(str(err) if friendly else f"{type(err).__name__}: {err}")


def scrollable(widget):
    """Wrap a panel so that on a short window it scrolls instead of squashing its controls."""
    from PySide6 import QtWidgets

    area = QtWidgets.QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QtWidgets.QFrame.NoFrame)
    area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
    area.setWidget(widget)
    return area


def set_log_freq_ticks(plot) -> None:
    """Readable ticks for a log-frequency axis: 100, 1k, 10k labelled, 2 and 5 steps marked."""
    import math

    major = [(math.log10(v), s) for v, s in ((10, "10"), (100, "100"), (1000, "1k"), (10000, "10k"))]
    minor = [(math.log10(v), s) for v, s in (
        (20, "20"), (50, "50"), (200, "200"), (500, "500"), (2000, "2k"), (5000, "5k"), (20000, "20k"))]
    plot.getAxis("bottom").setTicks([major, minor])


def mic_readout(info: dict) -> tuple[str, str | None]:
    """Text and colour for a run's Mic calibration readout.

    Amber when the measurement microphone was used without its file: the run
    is then no better than one made with an uncalibrated microphone.
    """
    from .mic_cal import mic_title

    title = mic_title(info)
    if title:
        return title, GOOD
    if "umik" in str(info.get("in_device", "")).lower():
        return "none: file not applied", WARN
    return "none", DIM


def fmt_time(seconds: float) -> str:
    a = abs(seconds)
    if a >= 1.0:
        return f"{seconds:.6f} s"
    if a >= 1e-3:
        return f"{seconds * 1e3:.4f} ms"
    return f"{seconds * 1e6:.2f} us"


def freq_plot(ylabel: str, title: str = ""):
    """A plot against frequency, 20 Hz to 20 kHz, in the front panel's style."""
    import math

    import pyqtgraph as pg

    w = pg.PlotWidget(background=BG)
    p = w.getPlotItem()
    p.setLogMode(x=True, y=False)
    set_log_freq_ticks(p)
    p.setLabel("bottom", "frequency (Hz)")
    p.setLabel("left", ylabel)
    p.showGrid(x=True, y=True, alpha=0.25)
    for side in ("left", "bottom"):
        p.getAxis(side).enableAutoSIPrefix(False)
    if title:
        p.setTitle(title, size="9pt")
    p.setXRange(math.log10(20.0), math.log10(20000.0), padding=0)
    return w


class JobRunner:
    """For a window with a status line (`lbl_status`) that runs one background job at a time."""

    worker = None

    def busy(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def say(self, text: str, colour: str = DIM):
        self.lbl_status.setText(text)
        self.lbl_status.setStyleSheet(f"color: {colour};")

    def start_job(self, job, message: str, on_ok, buttons=()) -> bool:
        if self.busy():
            return False
        for b in buttons:
            b.setEnabled(False)
        self.say(message, WARN)
        self.worker = Worker(job, self)
        self.worker.ok.connect(on_ok)
        self.worker.failed.connect(lambda text: self.say(text.removeprefix("ValueError: "), BAD))
        self.worker.progress.connect(lambda text: self.say(text, WARN))
        self.worker.finished.connect(lambda: [b.setEnabled(True) for b in buttons])
        self.worker.start()
        return True
