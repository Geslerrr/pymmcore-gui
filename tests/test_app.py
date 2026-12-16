from __future__ import annotations

import sys
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from pymmcore_widgets.device_properties._property_widget import FloatSpinBox
from pytest import MonkeyPatch

from pymmcore_gui import __main__, _app
from pymmcore_gui._qt.QtCore import QLocale, Qt
from pymmcore_gui._qt.QtWidgets import QApplication, QDoubleSpinBox

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pytestqt.qtbot import QtBot


@pytest.mark.order(0)
def test_main_app(monkeypatch: MonkeyPatch) -> None:
    with patch.object(
        _app.MMQApplication, "exec", lambda _: QApplication.processEvents()
    ):
        assert not QApplication.instance()
        monkeypatch.setattr(sys, "argv", ["mmgui"])
        with pytest.raises(SystemExit):
            __main__.main()

        assert QApplication.instance()
        assert isinstance(QApplication.instance(), _app.MMQApplication)
        assert hasattr(sys, "_original_excepthook_")
        for wdg in QApplication.topLevelWidgets():
            wdg.close()


@pytest.fixture
def polish_system(qapp: QApplication) -> Iterator[None]:
    """Start the app on a system that uses a decimal comma."""
    before = QLocale()
    QLocale.setDefault(QLocale("pl_PL"))
    _app._use_decimal_point()
    yield
    QLocale.setDefault(before)


@pytest.mark.usefixtures("polish_system")
@pytest.mark.parametrize("box_type", [QDoubleSpinBox, FloatSpinBox])
@pytest.mark.parametrize("text", ["1.25", "1,25"])
@pytest.mark.parametrize("paste", [False, True])
def test_decimal_mark(
    qtbot: QtBot, box_type: type[QDoubleSpinBox], text: str, paste: bool
) -> None:
    """A point and a comma are both the decimal mark: neither must give 125."""
    box = box_type()
    qtbot.addWidget(box)
    box.setRange(-1000, 1000)
    # sent by the application when the box gets the focus, if its window is active
    QApplication.instance().focusChanged.emit(None, box)  # type: ignore

    box.selectAll()
    if paste:
        QApplication.clipboard().setText(text)  # type: ignore
        qtbot.keyClick(box, Qt.Key.Key_V, Qt.KeyboardModifier.ControlModifier)
    else:
        qtbot.keyClicks(box, text)
    qtbot.keyClick(box, Qt.Key.Key_Return)
    assert box.value() == 1.25


@pytest.mark.usefixtures("polish_system")
def test_comma_is_never_dropped(qtbot: QtBot) -> None:
    """Text that can't be understood is refused, not read as a different number."""
    box = QDoubleSpinBox()
    qtbot.addWidget(box)
    box.setRange(-10000, 10000)
    box.setValue(7)
    for text in ("1,25", "1,234.5"):
        QApplication.clipboard().setText(text)  # type: ignore
        box.selectAll()
        box.lineEdit().paste()  # type: ignore  # what the context menu does
        qtbot.keyClick(box, Qt.Key.Key_Return)
        assert box.value() == 7
