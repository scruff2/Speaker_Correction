"""Draw the application icon and save it as speakercal/speakercal.ico (and a PNG preview).

    python tools/make_icon.py

The picture is an instrument screen: a played trace and a recorded trace over a grid.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "speakercal"

BG, FRAME, GRID = "#0b0e11", "#2a323b", "#1d242b"
PLAYED, RECORDED = "#ffd400", "#00d8ff"


def draw(size: int) -> QtGui.QImage:
    img = QtGui.QImage(size, size, QtGui.QImage.Format_ARGB32)
    img.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(img)
    p.setRenderHint(QtGui.QPainter.Antialiasing, True)
    s = size / 256.0

    # The screen: a dark rounded square with a thin frame.
    body = QtCore.QRectF(12 * s, 12 * s, 232 * s, 232 * s)
    p.setPen(QtGui.QPen(QtGui.QColor(FRAME), 6 * s))
    p.setBrush(QtGui.QColor(BG))
    p.drawRoundedRect(body, 34 * s, 34 * s)

    # Grid.
    p.setPen(QtGui.QPen(QtGui.QColor(GRID), 2 * s))
    for k in range(1, 5):
        v = 12 * s + k * 232 * s / 5
        p.drawLine(QtCore.QPointF(v, 30 * s), QtCore.QPointF(v, 226 * s))
        p.drawLine(QtCore.QPointF(30 * s, v), QtCore.QPointF(226 * s, v))

    def trace(colour, amp, phase, width):
        path = QtGui.QPainterPath()
        n = 96
        for i in range(n + 1):
            x = 34 + 188 * i / n
            t = i / n
            # A burst: a few cycles under a smooth envelope.
            y = 128 - amp * math.sin(2 * math.pi * 2.6 * t + phase) * math.sin(math.pi * t) ** 1.5
            pt = QtCore.QPointF(x * s, y * s)
            path.moveTo(pt) if i == 0 else path.lineTo(pt)
        pen = QtGui.QPen(QtGui.QColor(colour), width * s)
        pen.setCapStyle(QtCore.Qt.RoundCap)
        pen.setJoinStyle(QtCore.Qt.RoundJoin)
        p.setPen(pen)
        p.setBrush(QtCore.Qt.NoBrush)
        p.drawPath(path)

    trace(PLAYED, 70, 0.0, 12)
    trace(RECORDED, 52, 0.55, 12)
    p.end()
    return img


def main() -> int:
    app = QtWidgets.QApplication(sys.argv[:1])  # noqa: F841  (painting text or paths needs an application)
    big = draw(256)
    big.save(str(OUT / "speakercal_icon.png"))
    ok = big.save(str(OUT / "speakercal.ico"), "ICO")
    print("icon written:", ok, OUT / "speakercal.ico")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
