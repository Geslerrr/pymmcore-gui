"""Hardware configuration wizard that saves each COM port once, with its settings."""

from __future__ import annotations

import io
from collections import Counter
from contextlib import suppress
from typing import TYPE_CHECKING, Any

import pymmcore_widgets as pmmw
from pymmcore_plus import DeviceType
from pymmcore_plus.model import Device, Microscope, _config_file
from pymmcore_widgets.device_properties._property_widget import PropertyWidget
from pymmcore_widgets.hcwizard import _dev_setup_dialog, _simple_prop_table

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from pymmcore_plus import CMMCorePlus


class ConfigWizard(pmmw.ConfigWizard):
    """Hardware Configuration Wizard, whose files can be loaded back."""

    def __init__(
        self,
        config_file: str = "",
        core: CMMCorePlus | None = None,
        parent: Any = None,
    ) -> None:
        fix_repeated_com_ports()
        fix_locked_init_properties()
        super().__init__(config_file=config_file, core=core, parent=parent)

    def accept(self) -> None:
        """Save the configuration, with the COM port settings that are in use."""
        # "Edit" changes the settings of a device's port in the core, but not in the
        # model. A port that isn't loaded keeps the settings that the model has.
        for port in self._model.assigned_com_ports:
            with suppress(RuntimeError):
                port.update_from_core(self._core)
        super().accept()


# ---------------- Editable initialization properties ----------------
#
# Up to (at least) pymmcore-widgets 0.12.0, the property editor disables the pre-init
# properties of a device that is initialized. In the wizard every device is, so its
# "Edit" dialog (and the COM port table of the "Add" dialog) can't change any settings,
# although the dialog loads the device again before it applies them.
#
# TODO: fix in pymmcore-widgets and remove.


def fix_locked_init_properties() -> None:
    """Patch the device setup dialog of the wizard, to edit initialized devices."""
    table_cls = _simple_prop_table.PropTable
    if getattr(table_cls.rebuild, "_unlocked", False):
        return
    rebuild = table_cls.rebuild

    def _rebuild(self: Any, *args: Any, **kwargs: Any) -> None:
        rebuild(self, *args, **kwargs)
        for row in range(self.rowCount()):
            wdg = self.cellWidget(row, 1)
            if isinstance(wdg, PropertyWidget) and not wdg.isReadOnly():
                wdg.setEnabled(True)

    _rebuild._unlocked = True  # type: ignore[attr-defined]
    table_cls.rebuild = _rebuild  # type: ignore[method-assign]
    _dev_setup_dialog.DeviceSetupDialog._initialize_port = _initialize_port  # type: ignore[method-assign]


def _initialize_port(self: Any) -> None:
    """Initialize the port of the device, loading it again if its settings changed."""
    core: CMMCorePlus = self._core
    label: str = self.com_table._port_dev_name
    if label not in core.getLoadedDevices():
        return

    def _changed(pre_init: bool) -> dict[str, str]:
        return {
            name: str(value)
            for name, value in self.com_table.iterRows()
            if core.hasProperty(label, name)
            and not core.isPropertyReadOnly(label, name)
            and core.isPropertyPreInit(label, name) == pre_init
            and core.getProperty(label, name) != str(value)
        }

    if core.getDeviceInitializationState(label):
        if pre_init := _changed(pre_init=True):
            # pre-init settings only apply to a device that is loaded again
            library, adapter = core.getDeviceLibrary(label), core.getDeviceName(label)
            core.unloadDevice(label)
            core.loadDevice(label, library, adapter)
            for name, value in pre_init.items():
                core.setProperty(label, name, value)
            core.initializeDevice(label)
        # else it stays as it is: other devices may be talking to it
    else:
        for name, value in _changed(pre_init=True).items():
            core.setProperty(label, name, value)
        core.initializeDevice(label)
    for name, value in _changed(pre_init=False).items():
        core.setProperty(label, name, value)


# ---------------- Backport of pymmcore-plus #652 ----------------
#
# Up to (at least) pymmcore-plus 0.19.0, a port that is read from a config file is also
# taken from the available devices. It is then saved twice, which MMCore can't load
# ("label is already in use"), and the second copy has the default settings.
# https://github.com/pymmcore-plus/pymmcore-plus/pull/652
#
# TODO: remove when we depend on a release that has the fix.


def fix_repeated_com_ports() -> None:
    """Patch `pymmcore_plus.model`, if it saves the COM ports of a config file twice."""
    if not _saves_ports_twice():
        return
    Microscope.assigned_com_ports = property(_assigned_com_ports)  # type: ignore
    Microscope.initialize = _initialize  # type: ignore
    sections = _config_file.CONFIG_SECTIONS
    sections["Load devices"] = _iter_devices
    sections["Pre-init settings for COM ports"] = _iter_com_port_props

    # not in #652: also read the files that were saved with this bug
    load_from_string = _config_file.load_from_string
    _config_file.load_from_string = lambda text, scope=None: load_from_string(
        drop_repeated_devices(text), scope
    )


def _saves_ports_twice() -> bool:
    model = Microscope()
    model._available_devices = (Device(name="COM1", device_type=DeviceType.Serial),)  # type: ignore
    _config_file.load_from_string(
        "Device,COM1,SerialManager,COM1\nDevice,Dev,Lib,Dev\nProperty,Dev,Port,COM1",
        model,
    )
    file = io.StringIO()
    _config_file.dump(model, file)
    return file.getvalue().count("Device,COM1,") > 1


def drop_repeated_devices(text: str) -> str:
    """Remove repeated devices from a config file, keeping their first settings.

    The later settings are the defaults, not the ones that were in use.
    """
    lines = [line.strip() for line in text.splitlines()]
    counts = Counter(line for line in lines if line.startswith("Device,"))
    repeated = {line.split(",")[1] for line, n in counts.items() if n > 1}

    kept: list[str] = []
    seen: set[tuple[str, ...]] = set()
    for line in lines:
        command, *args = line.split(",")
        if command in ("Device", "Property") and args and args[0] in repeated:
            key = (command, *args[:2])
            if key in seen:
                continue
            seen.add(key)
        kept.append(line)
    return "\n".join(kept)


def _assigned_com_ports(self: Microscope) -> dict[Device, Device]:
    com_devices = {d.name: d for d in self.available_serial_devices}
    # a port that is part of the model has the settings in use
    com_devices.update((d.name, d) for d in self.devices if d.name in com_devices)
    return {com_devices[d.port]: d for d in self.devices if d.port in com_devices}


def _initialize(
    self: Microscope,
    core: CMMCorePlus,
    on_fail: Callable[[Any, BaseException], bool | None] = lambda *_: None,
) -> None:
    # the type of a port that was read from a config file is not known yet
    ports = self.assigned_com_ports

    def _sort_key(d: Device) -> int:
        if d in ports:
            return 0
        return {DeviceType.Serial: 0, DeviceType.Hub: 1}.get(d.device_type, 2)

    for device in sorted(dict.fromkeys((*ports, *self.devices)), key=_sort_key):
        try:
            device.initialize(core, reload=True, apply_pre_init=True)
        except Exception as e:
            if on_fail(device, e):
                return


def _iter_devices(scope: Microscope) -> Iterable[str]:
    for d in dict.fromkeys((*scope.assigned_com_ports, *scope.devices)):
        yield f"Device,{d.name},{d.library},{d.adapter_name}"


def _iter_com_port_props(scope: Microscope) -> Iterable[str]:
    for dev in scope.assigned_com_ports:
        if any(dev is d for d in scope.devices):
            continue  # already written, with the pre-init properties
        for p in dev.properties:
            if p.is_pre_init:
                yield f"Property,{p.device_name},{p.name},{p.value}"
