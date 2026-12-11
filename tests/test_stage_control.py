from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

from pymmcore_gui._qt.QtWidgets import QMessageBox
from pymmcore_gui._stage_guard import install_stage_guard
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


def test_home_button_at_100x(qtbot: QtBot, mmcore: CMMCorePlus) -> None:
    core = install_stage_guard(mmcore)
    core.defineConfig("Objective", "100X", "Objective", "State", "5")
    core.setChannelGroup("Objective")
    core.setConfig("Objective", "100X")
    wdg = StagesControlWidget(mmcore=core)
    qtbot.addWidget(wdg)

    # blocked, without asking
    with (
        patch.object(QMessageBox, "question") as question,
        patch.object(QMessageBox, "warning") as warning,
    ):
        for home_btn in wdg._home_btns.values():
            home_btn.click()
    question.assert_not_called()
    assert warning.call_count == len(wdg._home_btns)
    assert "Homing is blocked with the 100X objective" in warning.call_args.args[2]
    assert not wdg._homing

    core.setConfig("Objective", "10X")
    with patch.object(QMessageBox, "question", return_value=NO) as question:
        wdg._home_btns["Z"].click()
    question.assert_called_once()


def test_nanometers_do_not_limit_range(
    qtbot: QtBot, mmcore: CMMCorePlus, settings: Settings
) -> None:
    """Positions beyond 10 mm must not be clamped when displayed in nm."""
    name = mmcore.getFocusDevice()
    settings.stage_control_nm = {name}
    wdg = StagesControlWidget(mmcore=mmcore)
    qtbot.addWidget(wdg)
    stage = wdg._stages[name]

    for position in (25_000.0, -25_000.0):
        with patch.object(mmcore, "getPosition", return_value=position):
            wdg._update_nm_position(stage)
        assert stage._y_pos.value() == position * 1000

        # leaving the box without typing must not command a different position
        with patch.object(stage, "_do_move") as do_move:
            stage._y_pos.editingFinished.emit()
        do_move.assert_called_once_with(position, relative=False)
