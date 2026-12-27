"""The bar under the graphs: cursors read the data, every zoom can be undone, limits, smoothing and pictures."""
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6 import QtCore, QtGui, QtTest  # noqa: E402

from speakercal import graph_bar as gb  # noqa: E402
from speakercal.ui_common import freq_plot  # noqa: E402

F = np.geomspace(20.0, 20000.0, 400)


@pytest.fixture
def two():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    plots = [freq_plot("level (dB)"), freq_plot("level (dB)")]
    asked = []
    bar = gb.GraphBar(lambda: "sweep <1>")
    bar.add(plots[0], "First", smooth=((("1/6 octave", 6), ("none", 0)), 6, asked.append))
    bar.add(plots[1], "Second")
    w = QtWidgets.QWidget()
    lay = QtWidgets.QVBoxLayout(w)
    for p in (*plots, bar):
        lay.addWidget(p)
    w.resize(900, 700)
    w.show()
    plots[0].plot(F, 10.0 * np.log2(F / 100.0), pen="#ff0000", name="slope")
    plots[0].plot(F, np.where(F > 1000, 5.0, np.nan), pen="#00ff00", name="half", connect="finite")
    plots[0].plot(F, np.zeros(400), pen="#0000ff")  # without a name: not in the table
    for p in plots:
        p.setYRange(-30, 15, padding=0)
    bar.fresh()
    app.processEvents()
    yield bar, plots, asked
    w.close()
    w.deleteLater()
    app.processEvents()


def test_reading_a_trace():
    x, y = np.array([1.0, 10.0, 100.0]), np.array([0.0, 10.0, np.nan])
    assert gb.value_at(x, y, 10.0) == 10.0 and gb.value_at(x, y, 1.0) == 0.0
    assert abs(gb.value_at(x, y, 10**0.5, log=True) - 5.0) < 1e-9 and abs(gb.value_at(x, y, 5.5) - 5.0) < 1e-9
    assert all(np.isnan(gb.value_at(x, y, at)) for at in (0.5, 50.0, 200.0)) and np.isnan(gb.value_at([], [], 1.0))
    assert gb.fmt_dx(100.0, 200.0, "Hz") == "100.0 Hz  (+1.000 oct)"
    assert gb.fmt_dx(1.0, 2.0, "ms") == "1.000 ms  (1.000 kHz)" and gb.fmt_dx(3.0, 3.0, "s") == "0.00 us"


def test_cursors_read_the_data_whatever_the_zoom(two):
    bar, plots, _ = two
    g = bar.active
    assert not bar.values.isVisible() and not g.lines[0].isVisible()
    bar.chk.click()
    assert bar.values.isVisible() and all(line.isVisible() for line in g.lines)
    g.put(0, 200.0)
    g.put(1, 1600.0)
    (name, colour, a, b), (_, _, c, d) = g.readings()
    assert (name, colour) == ("slope", "#ff0000") and abs(a - 10.0) < 0.01 and abs(b - 40.0) < 0.01
    assert np.isnan(c) and d == 5.0
    text = bar.values.text()
    assert "+3.000 oct" in text and "+30.0 dB" in text and "200.0 Hz" in text and "1.600 kHz" in text
    g.set_limits(190.0, 210.0, 0.0, 20.0)
    assert bar.values.text() == text
    # Switched on again elsewhere, they come into view.
    bar.chk.click()
    bar.chk.click()
    assert all(190.0 < v < 210.0 for v in g.positions())
    assert not bar.graphs[1].on


def test_every_zoom_can_be_undone(two):
    bar, plots, _ = two
    g = bar.active
    home = g.limits()
    assert not bar.btn_undo.isEnabled()
    g.set_limits(100.0, 1000.0, -10.0, 10.0)
    assert np.allclose(g.limits(), (100.0, 1000.0, -10.0, 10.0))
    # Several wheel steps in quick succession are one zoom.
    for _ in range(3):
        g.vb.scaleBy((0.8, 0.8))
        g.vb.sigRangeChangedManually.emit([True, True])
    QtTest.QTest.qWait(gb.SETTLE_MS + 100)
    assert g.limits()[0] > 100.0 and len(g.past) == 2
    bar.btn_undo.click()
    assert np.allclose(g.limits(), (100.0, 1000.0, -10.0, 10.0))
    bar.btn_fit.click()
    x0, x1, y0, y1 = g.limits()
    assert np.allclose((x0, x1), (20.0, 20000.0)) and y0 < 10 * np.log2(0.2) and y1 > 10 * np.log2(200.0)
    bar.btn_undo.click()
    bar.btn_undo.click()
    assert np.allclose(g.limits(), home) and not bar.btn_undo.isEnabled()
    g.set_limits(100.0, 1000.0, -10.0, 10.0)
    bar.btn_reset.click()
    assert np.allclose(g.limits(), home) and bar.btn_undo.isEnabled()
    bar.fresh()
    assert not bar.btn_undo.isEnabled()


def test_undo_gives_automatic_scaling_back(two):
    bar, plots, _ = two
    g = bar.active
    g.vb.enableAutoRange(y=True)
    bar.fresh()
    assert g.limits()[3] > 70.0
    g.set_limits(100.0, 1000.0, -10.0, 10.0)
    assert not g.vb.state["autoRange"][1]
    g.undo()
    assert g.vb.state["autoRange"][1] and g.limits()[3] > 70.0


def test_wrong_limits_are_refused(two):
    bar, _, _ = two
    d = gb.LimitsDialog(None, bar.active)
    before = bar.active.limits()
    for values, says in ((("a", "1", "0", "1"), "number"), (("100", "50", "0", "1"), "above its lower"), (("0", "50", "0", "1"), "logarithmic"),
                         (("nan", "50", "0", "1"), "number")):
        for box, v in zip(d.boxes, values):
            box.setText(v)
        d.apply()
        assert says in d.lbl.text() and bar.active.limits() == before
    for box, v in zip(d.boxes, ("50", "500", "-12,5", "0")):
        box.setText(v)
    d.apply()
    assert np.allclose(bar.active.limits(), (50.0, 500.0, -12.5, 0.0))


def test_the_graph_clicked_is_the_one_acted_on(two):
    bar, plots, asked = two
    assert bar.cb_graph.count() == 2 and bar.cb_smooth.isVisible()
    QtTest.QTest.mouseClick(plots[1].viewport(), QtCore.Qt.LeftButton, pos=plots[1].viewport().rect().center())
    assert bar.active is bar.graphs[1] and bar.cb_graph.currentText() == "Second" and not bar.cb_smooth.isVisible()
    bar.choose(bar.graphs[0])
    bar.cb_smooth.setCurrentIndex(1)
    bar.cb_smooth.activated.emit(1)
    assert asked == [0]
    bar.choose(bar.graphs[1])
    bar.choose(bar.graphs[0])
    assert bar.cb_smooth.currentText() == "none"


def test_keys(two):
    bar, plots, _ = two
    g = bar.active

    def press(key, mod=QtCore.Qt.NoModifier):
        QtTest.QTest.keyClick(plots[0], key, mod)

    press(QtCore.Qt.Key_C)
    assert g.on
    press(QtCore.Qt.Key_B)
    a, b = g.positions()
    press(QtCore.Qt.Key_Right)
    one = np.log(g.positions()[1] / b)
    press(QtCore.Qt.Key_Left)
    press(QtCore.Qt.Key_Right, QtCore.Qt.ShiftModifier)
    assert one > 0 and abs(np.log(g.positions()[1] / b) / one - 10.0) < 1e-6 and g.positions()[0] == a
    press(QtCore.Qt.Key_F)
    assert g.past
    press(QtCore.Qt.Key_Z, QtCore.Qt.ControlModifier)
    assert not g.past


def test_shared_cursors_move_together():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    plots = [freq_plot(""), freq_plot("")]
    bar = gb.GraphBar()
    for k, p in enumerate(plots):
        p.plot(F, np.full(400, float(k)), name="level")
        bar.add(p, f"n{k}", share="harmonics")
    bar.active.set_cursors(True)
    bar.active.put(0, 80.0)
    assert bar.graphs[1].on and abs(bar.graphs[1].positions()[0] - 80.0) < 1e-6
    bar.graphs[1].put(1, 160.0)
    assert abs(bar.graphs[0].positions()[1] - 160.0) < 1e-6
    app.processEvents()


def test_a_picture(two, tmp_path):
    bar, _, _ = two
    plain = bar.active.picture()
    bar.chk.click()
    img = bar.active.picture()
    assert img.height() > plain.height() and img.width() == plain.width() > 1200
    assert bar.save_picture(tmp_path / "p.png") and not QtGui.QImage(str(tmp_path / "p.png")).isNull()
    assert not bar.save_picture(tmp_path / "no such folder" / "p.png") and "could not" in bar.lbl_said.text()
    assert bar.picture_name().startswith("First sweep 1") and not set('<>:"/\\|?*') & set(bar.picture_name())
    gb.GraphBar.folder = None
