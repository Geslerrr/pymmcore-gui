from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from pymmcore_gui._qt.QtCore import Qt
from pymmcore_gui._settings import Settings, settings_events
from pymmcore_gui.widgets._exception_log import ExceptionLog
from pymmcore_gui.widgets._settings_dialog import FIELDS, SettingsDialog
from pymmcore_gui.widgets.CustomWidgets._exposure_time_widget import (
    AccumulationNumberWidget,
)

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
        "pl_map_default_parameters_file": None,
        "pl_map_tilt_pattern": "corners_center",
        "pl_map_piezo_z_min_um": 0,
        "pl_map_piezo_z_max_um": 20,
        "pl_map_stage_sample_xy": None,
        "pl_map_stage_spectro_xy": None,
        "pl_map_stage_piezo_xy": None,
        "pl_map_stage_piezo_z": None,
        "pl_map_stage_focus_z": None,
        "protected_z_stage": None,
        "z_limit_um": None,
        "pl_map_retract_um": None,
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


def test_settings_dialog_pl_map_default_parameters_file(
    qtbot: QtBot, settings: Settings
) -> None:
    settings.pl_map_default_parameters_file = Path("defaults.json")
    dialog = SettingsDialog()
    qtbot.addWidget(dialog)
    assert dialog.pl_map_default_parameters_file.text() == "defaults.json"

    dialog.pl_map_default_parameters_file.setText("  ")
    dialog.apply()
    assert settings.pl_map_default_parameters_file is None

    dialog.pl_map_default_parameters_file.setText("other.json")
    dialog.apply()
    assert settings.pl_map_default_parameters_file == Path("other.json")


def test_settings_dialog_safety(
    qtbot: QtBot, mmcore: CMMCorePlus, settings: Settings
) -> None:
    dialog = SettingsDialog(mmcore=mmcore)
    qtbot.addWidget(dialog)
    stages = dialog.protected_z_stage
    assert [stages.itemData(i) for i in range(stages.count())] == [None, "Z", "Z1"]
    assert not dialog.z_limit_um.isEnabled()

    stages.setCurrentText("Z1")
    dialog.z_limit_enabled.setChecked(True)
    dialog.z_limit_um.setValue(-12.345)
    assert dialog.z_limit_um.isEnabled()
    dialog.apply()
    assert settings.protected_z_stage == "Z1"
    assert settings.z_limit_um == -12.345

    # a limit of 0 is not the same as no limit
    dialog.z_limit_um.setValue(0)
    dialog.apply()
    assert settings.z_limit_um == 0
    dialog.z_limit_enabled.setChecked(False)
    dialog.apply()
    assert settings.z_limit_um is None

    # the distance must be set on purpose before the PL Mapping queue can start
    assert settings.pl_map_retract_um is None
    assert not dialog.pl_map_retract_um.isEnabled()
    dialog.retract_enabled.setChecked(True)
    dialog.pl_map_retract_um.setValue(2500)
    dialog.apply()
    assert settings.pl_map_retract_um == 2500
    dialog.retract_enabled.setChecked(False)
    dialog.apply()
    assert settings.pl_map_retract_um is None

    # a stage that isn't in the current config is kept
    settings.protected_z_stage = "other"
    dialog = SettingsDialog(mmcore=mmcore)
    qtbot.addWidget(dialog)
    dialog.apply()
    assert settings.protected_z_stage == "other"


def test_settings_dialog_pl_map_stages(
    qtbot: QtBot, mmcore: CMMCorePlus, settings: Settings
) -> None:
    dialog = SettingsDialog(mmcore=mmcore)
    qtbot.addWidget(dialog)
    combos = dialog.pl_map_stages
    xy = combos["pl_map_stage_sample_xy"]
    z = combos["pl_map_stage_piezo_z"]
    # only stages of the right kind are offered
    assert [xy.itemData(i) for i in range(xy.count())] == [None, "XY"]
    assert [z.itemData(i) for i in range(z.count())] == [None, "Z", "Z1"]

    xy.setCurrentText("XY")
    z.setCurrentText("Z1")
    dialog.apply()
    assert settings.pl_map_stage_sample_xy == "XY"
    assert settings.pl_map_stage_piezo_z == "Z1"
    assert settings.pl_map_stage_focus_z is None

    # a stage that isn't in the current config is kept
    settings.pl_map_stage_focus_z = "other"
    dialog = SettingsDialog(mmcore=mmcore)
    qtbot.addWidget(dialog)
    dialog.apply()
    assert settings.pl_map_stage_focus_z == "other"


def test_settings_dialog_shows_100x_presets(qtbot: QtBot, mmcore: CMMCorePlus) -> None:
    def _info() -> str:
        dialog = SettingsDialog(mmcore=mmcore)
        qtbot.addWidget(dialog)
        return dialog.high_magnification_info.text()

    assert "(Channel) has no 100x preset" in _info()
    mmcore.setChannelGroup("Objective")
    mmcore.defineConfig("Objective", "100X", "Objective", "State", "5")
    assert _info().startswith("With 100X selected in the active channel group (Objec")
    mmcore.setChannelGroup("")
    assert "there is no active channel group" in _info()


def test_settings_dialog_pl_map_tilt(qtbot: QtBot, settings: Settings) -> None:
    settings.pl_map_tilt_pattern = "three_corners"
    settings.pl_map_piezo_z_max_um = 80
    dialog = SettingsDialog()
    qtbot.addWidget(dialog)
    assert dialog.pl_map_tilt_pattern.currentText() == "3 corners"
    assert dialog.pl_map_piezo_z_max_um.value() == 80

    dialog.pl_map_tilt_pattern.setCurrentText("4 corners + center")
    dialog.pl_map_piezo_z_min_um.setValue(-20)
    dialog.apply()
    assert settings.pl_map_tilt_pattern == "corners_center"
    assert settings.pl_map_piezo_z_min_um == -20
    assert settings.pl_map_piezo_z_max_um == 80
