"""Names for the fields of a window, for a program that reads the screen: a screen reader, or an AI assistant.

A button carries its own text. A number or a list does not, and is only known
by the label beside it, which such a program cannot match to it. Nothing that
is drawn changes.
"""
from __future__ import annotations

from PySide6 import QtWidgets

FIELDS = (QtWidgets.QComboBox, QtWidgets.QAbstractSpinBox, QtWidgets.QLineEdit, QtWidgets.QSlider, QtWidgets.QListWidget, QtWidgets.QTableWidget)


def name_fields(window: QtWidgets.QWidget) -> None:
    for w in (window, *window.findChildren(QtWidgets.QWidget)):
        if w.layout() is not None:
            _walk(w.layout(), "")
    for w in window.findChildren(QtWidgets.QWidget):  # what has no label: the first words of its tooltip, else the box it is in
        if _wants(w):
            w.setAccessibleName(w.toolTip().strip().split("\n")[0].split(". ")[0][:80] or _box(w) or type(w).__name__.removeprefix("Q").removesuffix("Widget"))


def _box(w) -> str:
    p = w.parentWidget()
    while p is not None and not isinstance(p, QtWidgets.QGroupBox):
        p = p.parentWidget()
    return p.title() if p is not None else ""


def _wants(w) -> bool:
    return isinstance(w, FIELDS) and not w.accessibleName() and w.objectName() != "qt_spinbox_lineedit" and not isinstance(w.parentWidget(), QtWidgets.QComboBox)


def _walk(lay, near: str) -> None:
    """Every field takes the text of the last label before it in its row, after that of the row itself."""
    if isinstance(lay, QtWidgets.QFormLayout):
        for r in range(lay.rowCount()):
            label, field = lay.itemAt(r, QtWidgets.QFormLayout.LabelRole), lay.itemAt(r, QtWidgets.QFormLayout.FieldRole)
            if field is not None:
                _item(field, _text(label) or near)
        return
    row, last = near, ""
    down = isinstance(lay, QtWidgets.QBoxLayout) and lay.direction() in (QtWidgets.QBoxLayout.TopToBottom, QtWidgets.QBoxLayout.BottomToTop)
    for i in range(lay.count()):
        item = lay.itemAt(i)
        if _text(item):
            last = "" if down else _text(item)  # a line above is a heading, not the name of what is under it
        else:
            _item(item, ", ".join(t for t in (row, last) if t))


def _item(item, name: str) -> None:
    w = item.widget()
    if w is not None and _wants(w):
        if name:
            w.setAccessibleName(name)
    elif w is not None and w.layout() is not None and not isinstance(w, QtWidgets.QStackedWidget):
        _walk(w.layout(), name)
    elif item.layout() is not None:
        _walk(item.layout(), name)


def _text(item) -> str:
    w = item.widget() if item is not None else None
    return w.text().strip().rstrip(":") if isinstance(w, QtWidgets.QLabel) and len(w.text()) < 60 and "<" not in w.text() else ""
