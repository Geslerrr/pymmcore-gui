from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

from pymmcore_gui._qt.QtWidgets import QMessageBox
from pymmcore_gui.widgets._stage_control import StagesControlWidget

if TYPE_CHECKING:
    from pymmcore_plus import CMMCorePlus
    from pytestqt.qtbot import QtBot

    from pymmcore_gui._settings import Settings

YES = QMessageBox.StandardButton.Yes
NO = QMessageBox.StandardButton.No


def test_home_button(qtbot: QtBot, mmcore: CMMCorePlus) -> None:
    wdg = StagesControlWidget(mmcore=mmcore)
    qtbot.addWidget(wdg)
    name = mmcore.getXYStageDevice()
    btn = wdg._home_btns[name]

    with patch.object(mmcore, "home") as home:
        # declined confirmation: nothing happens
        with patch.object(QMessageBox, "question", return_value=NO):
            btn.click()
        home.assert_not_called()

        with patch.object(QMessageBox, "question", return_value=YES):
            btn.click()
        assert not btn.isEnabled()
        qtbot.waitUntil(lambda: name not in wdg._homing)
        home.assert_called_once_with(name)
    assert btn.isEnabled()


def test_home_button_error(qtbot: QtBot, mmcore: CMMCorePlus) -> None:
    wdg = StagesControlWidget(mmcore=mmcore)
    qtbot.addWidget(wdg)
    name = mmcore.getXYStageDevice()

    with (
        patch.object(mmcore, "home", side_effect=RuntimeError("unsupported")),
        patch.object(QMessageBox, "question", return_value=YES),
        patch.object(QMessageBox, "warning") as warning,
    ):
        wdg._home_btns[name].click()
        qtbot.waitUntil(lambda: name not in wdg._homing)
    warning.assert_called_once()
    assert "unsupported" in warning.call_args.args[2]
    assert wdg._home_btns[name].isEnabled()
