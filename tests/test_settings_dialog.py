from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from pymmcore_gui.widgets._exposure_time_widget import AccumulationNumberWidget

from pymmcore_gui._qt.QtCore import Qt
from pymmcore_gui._settings import Settings, settings_events
from pymmcore_gui.widgets._exception_log import ExceptionLog
from pymmcore_gui.widgets._settings_dialog import FIELDS, SettingsDialog

if TYPE_CHECKING:
    from pymmcore_plus import CMMCorePlus
    from pytestqt.qtbot import QtBot


def test_settings_dialog_shows_current_settings(
    qtbot: QtBot, settings: Settings
) -> None:
    settings.auto_load_last_config = True
    settings.last_config = Path("some") / "config.cfg"
    settings.fallback_to_demo_config = True
    settings.accumulation_number = 7
    settings.send_error_reports = False

    dialog = SettingsDialog()
    qtbot.addWidget(dialog)

    assert dialog.value() == {name: getattr(settings, name) for name in FIELDS}
    assert dialog.auto_load_last_config.currentText() == "Always"
    assert dialog.send_error_reports.currentText() == "Disabled"
    assert dialog.accumulation_number.value() == 7


def test_settings_dialog_apply(qtbot: QtBot, settings: Settings) -> None:
    dialog = SettingsDialog()
    qtbot.addWidget(dialog)

    dialog.accumulation_number.setValue(12)
    dialog.fallback_to_demo_config.setChecked(True)
    dialog.last_config.setText("my_config.cfg")
    dialog.auto_load_last_config.setCurrentText("Never")

    # nothing is applied until asked to
    assert settings.accumulation_number == 1
    assert settings.fallback_to_demo_config is False

    with qtbot.waitSignal(settings_events().changed) as blocker:
        dialog.apply()

    assert blocker.args == [
        frozenset(
            {
                "accumulation_number",
                "fallback_to_demo_config",
                "last_config",
                "auto_load_last_config",
            }
        )
    ]
    assert settings.accumulation_number == 12
    assert settings.fallback_to_demo_config is True
    assert settings.last_config == Path("my_config.cfg")
    assert settings.auto_load_last_config is False
    assert settings.send_error_reports is None

    # applying again without changes does not notify anyone
    with qtbot.assertNotEmitted(settings_events().changed):
        dialog.apply()


def test_settings_dialog_accept_and_reject(qtbot: QtBot, settings: Settings) -> None:
    dialog = SettingsDialog()
    qtbot.addWidget(dialog)
    dialog.accumulation_number.setValue(5)
    dialog.reject()
    assert settings.accumulation_number == 1

    dialog = SettingsDialog()
    qtbot.addWidget(dialog)
    dialog.accumulation_number.setValue(5)
    dialog.accept()
    assert settings.accumulation_number == 5


def test_settings_dialog_restore_defaults(qtbot: QtBot, settings: Settings) -> None:
    settings.accumulation_number = 9
    settings.send_error_reports = True
    settings.last_config = Path("config.cfg")

    dialog = SettingsDialog()
    qtbot.addWidget(dialog)
    dialog.restore_defaults()

    # the form is reset, the settings are not (yet)
    assert dialog.value() == {
        "auto_load_last_config": None,
        "last_config": None,
        "fallback_to_demo_config": False,
        "accumulation_number": 1,
        "send_error_reports": None,
    }
    assert settings.accumulation_number == 9

    dialog.apply()
    assert settings.accumulation_number == 1
    assert settings.send_error_reports is None
    assert settings.last_config is None


def test_other_widgets_follow_settings_dialog(
    qtbot: QtBot, mmcore: CMMCorePlus, settings: Settings
) -> None:
    accumulation = AccumulationNumberWidget(mmcore)
    qtbot.addWidget(accumulation)
    exception_log = ExceptionLog()
    qtbot.addWidget(exception_log)
    assert exception_log._send_errors.checkState() == Qt.CheckState.PartiallyChecked

    dialog = SettingsDialog()
    qtbot.addWidget(dialog)
    dialog.accumulation_number.setValue(4)
    dialog.send_error_reports.setCurrentText("Enabled")
    dialog.apply()

    assert accumulation.get_value() == 4
    assert exception_log._send_errors.checkState() == Qt.CheckState.Checked

    # ... and changes made in those widgets go through the settings as well
    accumulation.set_value(6)
    assert settings.accumulation_number == 6
    exception_log._send_errors.setCheckState(Qt.CheckState.Unchecked)
    assert settings.send_error_reports is False
