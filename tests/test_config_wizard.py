"""Tests for saving COM ports with the hardware configuration wizard.

No real port is opened: a demo camera named "COM3" stands in for the serial port, and
its "MaximumExposureMs" (a pre-init property) for the baud rate.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from pymmcore_plus import CMMCorePlus, DeviceType
from pymmcore_plus.model import AvailableDevice, Microscope
from pymmcore_widgets.hcwizard._dev_setup_dialog import DeviceSetupDialog

from pymmcore_gui._config_wizard import ConfigWizard, drop_repeated_devices

if TYPE_CHECKING:
    from pathlib import Path

    from pytestqt.qtbot import QtBot

    from pymmcore_gui._qt.QtWidgets import QTableWidget, QWidget

PORT = "Device,COM3,DemoCamera,DCam"
SPEED = "Property,COM3,MaximumExposureMs"
CONFIG = f"""
Property,Core,Initialize,0
{PORT}
Device,Dev,DemoCamera,DShutter
{SPEED},5000.0000
Property,Dev,Port,COM3
Property,Core,Initialize,1
"""
# what used to be saved after modifying CONFIG
BROKEN = CONFIG.replace(PORT, f"{PORT}\n{PORT}").replace(
    "Property,Core,Initialize,1", f"{SPEED},10000.0000\nProperty,Core,Initialize,1"
)


@pytest.fixture
def wizard(
    qtbot: QtBot, mmcore: CMMCorePlus, monkeypatch: pytest.MonkeyPatch
) -> ConfigWizard:
    # don't ask to save changes (and wait forever) when the test closes the wizard
    monkeypatch.setattr(Microscope, "is_dirty", lambda self: False)
    wizard = ConfigWizard(core=mmcore)
    qtbot.addWidget(wizard)
    port = AvailableDevice(
        name="COM3",
        library="DemoCamera",
        adapter_name="DCam",
        device_type=DeviceType.Serial,
    )
    # a real port is still a serial device after reading its settings from the core
    monkeypatch.setattr(Microscope, "available_serial_devices", (port,))
    return wizard


def _modify(wizard: ConfigWizard, config: str) -> Microscope:
    """Do what the wizard does between opening a file and the last page."""
    model = wizard.microscopeModel()
    wizard._core.unloadAllDevices()
    model.load_config(config)
    errors: list[BaseException] = []
    model.initialize(wizard._core, on_fail=lambda _, e: errors.append(e))
    assert not errors
    # the demo shutter has no "Port" property, so initializing it has dropped this
    dev = model.get_device("Dev")
    dev.set_prop_default("Port", "COM3", is_pre_init=True)
    return model


def _save(wizard: ConfigWizard, path: Path) -> list[str]:
    wizard.setField("dest_config", str(path))
    wizard.accept()
    return path.read_text().splitlines()


@pytest.mark.parametrize("config", [CONFIG, BROKEN], ids=["good", "broken"])
def test_modified_config_can_be_loaded(
    wizard: ConfigWizard, mmcore: CMMCorePlus, tmp_path: Path, config: str
) -> None:
    _modify(wizard, config)
    file = tmp_path / "saved.cfg"
    lines = _save(wizard, file)

    assert lines.count(PORT) == 1
    assert [ln for ln in lines if ln.startswith(SPEED)] == [f"{SPEED},5000.0000"]
    assert "Property,Dev,Port,COM3" in lines

    # the core takes it (except for the property that the demo shutter doesn't have)
    file.write_text("\n".join(ln for ln in lines if ",Port," not in ln))
    mmcore.loadSystemConfiguration(file)
    assert set(mmcore.getLoadedDevices()) == {"COM3", "Dev", "Core"}
    assert float(mmcore.getProperty("COM3", "MaximumExposureMs")) == 5000


def test_edited_port_settings_are_saved(
    wizard: ConfigWizard, mmcore: CMMCorePlus, tmp_path: Path
) -> None:
    _modify(wizard, CONFIG)
    # the "Edit" dialog changes the port in the core only
    mmcore.unloadDevice("COM3")
    mmcore.loadDevice("COM3", "DemoCamera", "DCam")
    mmcore.setProperty("COM3", "MaximumExposureMs", 7000)
    mmcore.initializeDevice("COM3")

    lines = _save(wizard, tmp_path / "saved.cfg")
    assert [ln for ln in lines if ln.startswith(SPEED)] == [f"{SPEED},7000.0000"]


def test_port_chosen_in_wizard_is_saved(wizard: ConfigWizard, tmp_path: Path) -> None:
    """A port that is not in the file yet is saved along with the device using it."""
    model = _modify(wizard, CONFIG)
    model.devices.remove(model.get_device("COM3"))

    lines = _save(wizard, tmp_path / "saved.cfg")
    assert lines.count(PORT) == 1
    assert [ln for ln in lines if ln.startswith(SPEED)] == [f"{SPEED},5000.0000"]


def test_drop_repeated_devices() -> None:
    assert drop_repeated_devices(CONFIG) == CONFIG.rstrip("\n")
    assert drop_repeated_devices(BROKEN) == CONFIG.rstrip("\n")


def _editors(table: QTableWidget) -> list[QWidget]:
    return [table.cellWidget(r, 1) for r in range(table.rowCount())]


def test_edit_dialog_can_change_init_properties(
    wizard: ConfigWizard, mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """The "Edit" dialog of an initialized device lets you change its settings."""
    _modify(wizard, CONFIG)
    assert mmcore.getDeviceInitializationState("COM3")
    dlg = DeviceSetupDialog.for_loaded_device(mmcore, "COM3")
    qtbot.addWidget(dlg)
    (editor,) = _editors(dlg.prop_table)
    assert editor.isEnabled()

    editor.setValue(7000)
    dlg._on_ok_clicked()
    assert float(mmcore.getProperty("COM3", "MaximumExposureMs")) == 7000
    assert mmcore.getDeviceInitializationState("COM3")


def test_edit_dialog_can_change_port_settings(
    wizard: ConfigWizard, mmcore: CMMCorePlus, qtbot: QtBot
) -> None:
    """The settings of an initialized port can be changed with its device."""
    _modify(wizard, CONFIG)
    dlg = DeviceSetupDialog.for_loaded_device(mmcore, "Dev")
    qtbot.addWidget(dlg)
    dlg.com_table.rebuild_port("COM3")
    rows = dict(zip(dlg.com_table.iterRows(), _editors(dlg.com_table), strict=True))
    (editor,) = (w for (name, _), w in rows.items() if name == "MaximumExposureMs")
    assert editor.isEnabled()

    editor.setValue(7000)
    dlg._on_ok_clicked()
    assert float(mmcore.getProperty("COM3", "MaximumExposureMs")) == 7000
    assert mmcore.getDeviceInitializationState("COM3")
