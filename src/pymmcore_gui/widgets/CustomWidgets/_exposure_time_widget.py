from __future__ import annotations

from typing import TYPE_CHECKING

from pymmcore_gui._qt.QtCore import QSignalBlocker, Signal
from pymmcore_gui._qt.QtWidgets import (
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QSpinBox,
    QWidget,
)
from pymmcore_gui._settings import Settings, settings_events

if TYPE_CHECKING:
    from pymmcore_plus import CMMCorePlus


class _ExposureSpinBox(QDoubleSpinBox):
    """Spin box that retains precise exposure values without padded zeros."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setDecimals(12)

    def textFromValue(self, value: float) -> str:
        """Format values using the active locale and omit trailing zeros."""
        text = self.locale().toString(value, "f", 12)
        decimal_point = self.locale().decimalPoint()
        if decimal_point in text:
            text = text.rstrip("0").rstrip(decimal_point)
        return text


class ExposureTimeWidget(QWidget):
    """Compact control for setting the camera exposure time in milliseconds."""

    valueChanged = Signal(float)

    def __init__(
        self,
        mmcore: CMMCorePlus,
        *,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent=parent)
        self._mmc = mmcore
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        self.label = QLabel("Exposure time", self)
        self.spin_box = _ExposureSpinBox(self)
        self.spin_box.setRange(0.001, 1_000_000.0)
        self.spin_box.setSingleStep(1.0)
        # Applying each keystroke can trigger an exposureChanged event and
        # overwrite an unfinished value while the user is typing it.
        self.spin_box.setKeyboardTracking(False)
        self.spin_box.setSuffix(" ms")
        self.spin_box.setMinimumWidth(40)
        self.spin_box.setMaximumWidth(120)
        self.spin_box.setValue(self._mmc.getExposure())

        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(4)
        layout.addWidget(self.label)
        layout.addWidget(self.spin_box)

        self.spin_box.valueChanged.connect(self._on_value_changed)
        self._mmc.events.exposureChanged.connect(self._on_exposure_changed)
        self._mmc.events.propertyChanged.connect(self._on_property_changed)
        self._mmc.events.configSet.connect(self._on_config_set)
        self._mmc.events.configGroupChanged.connect(self._sync_from_core)
        self._mmc.events.systemConfigurationLoaded.connect(self._sync_from_core)

    def get_value(self) -> float:
        """Return the exposure time in milliseconds."""
        return self.spin_box.value()

    def set_value(self, value: float) -> None:
        """Set the exposure time in milliseconds."""
        self.spin_box.setValue(value)

    def _on_value_changed(self, value: float) -> None:
        self.valueChanged.emit(value)
        self._mmc.setExposure(value)

    def _on_exposure_changed(self, _device: str, value: float) -> None:
        """Use the precise value from the core exposure event."""
        with QSignalBlocker(self.spin_box):
            self.set_value(value)

    def _on_property_changed(self, device: str, prop: str, _value: str) -> None:
        """Refresh for exposure edits and changes to the active camera."""
        if prop.casefold() == "exposure":
            try:
                value = float(_value)
            except ValueError:
                return
            with QSignalBlocker(self.spin_box):
                self.set_value(value)
        elif device.casefold() == "core" and prop.casefold() in {
            "camera",
            "cameradevice",
        }:
            self._sync_from_core()

    def _on_config_set(self, _group: str, _config: str) -> None:
        """Refresh after a config preset may have changed camera exposure."""
        self._sync_from_core()

    def _sync_from_core(self) -> None:
        """Refresh the displayed exposure from the current camera."""
        camera = self._mmc.getCameraDevice()
        try:
            value = (
                float(self._mmc.getProperty(camera, "Exposure"))
                if camera
                else self._mmc.getExposure()
            )
        except Exception:
            value = self._mmc.getExposure()
        with QSignalBlocker(self.spin_box):
            self.set_value(value)


class AccumulationNumberWidget(QWidget):
    """Control the accumulation count on the CCS100 camera."""

    DEVICE = "CCS100"
    PROPERTY = "Accumulation"

    valueChanged = Signal(int)

    def __init__(
        self,
        mmcore: CMMCorePlus,
        *,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent=parent)
        self._mmc = mmcore
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        self.label = QLabel("Number of scans", self)
        self.spin_box = QSpinBox(self)
        self.spin_box.setRange(1, 1_000_000)
        self.spin_box.setSingleStep(1)
        self.spin_box.setKeyboardTracking(False)
        self.spin_box.setMinimumWidth(100)
        self._sync_from_core()

        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(4)
        layout.addWidget(self.label)
        layout.addWidget(self.spin_box)

        self.spin_box.valueChanged.connect(self._on_value_changed)
        self._mmc.events.propertyChanged.connect(self._on_property_changed)
        self._mmc.events.configGroupChanged.connect(self._sync_from_core)
        self._mmc.events.systemConfigurationLoaded.connect(self._sync_from_core)

    def get_value(self) -> int:
        """Return the configured number of accumulations."""
        return self.spin_box.value()

    def set_value(self, value: int) -> None:
        """Set the displayed number of accumulations."""
        self.spin_box.setValue(value)

    def _on_value_changed(self, value: int) -> None:
        self.valueChanged.emit(value)
        if self._is_ccs100_active():
            self._mmc.setProperty(self.DEVICE, self.PROPERTY, str(value))

    def _on_property_changed(self, device: str, prop: str, _value: str) -> None:
        """Refresh only for accumulation changes on the CCS100 camera."""
        if (
            device.casefold() == self.DEVICE.casefold()
            and prop.casefold() == self.PROPERTY.casefold()
        ):
            try:
                value = int(_value)
            except ValueError:
                return
            with QSignalBlocker(self.spin_box):
                self.set_value(value)
        elif device.casefold() == "core" and prop.casefold() in {
            "camera",
            "cameradevice",
        }:
            self._sync_from_core()

    def _is_ccs100_active(self) -> bool:
        return self._mmc.getCameraDevice().casefold() == self.DEVICE.casefold()

    def _sync_from_core(self) -> None:
        """Refresh the accumulation count when CCS100 is the active camera."""
        if not self._is_ccs100_active():
            self.spin_box.setEnabled(False)
            return
        self.spin_box.setEnabled(True)
        try:
            value = int(self._mmc.getProperty(self.DEVICE, self.PROPERTY))
        except Exception:
            return
        with QSignalBlocker(self.spin_box):
            self.set_value(value)


class AccumulationNumberWidget(QWidget):
    """Control the globally saved number of spectral scans to integrate."""

    valueChanged = Signal(int)

    def __init__(
        self,
        mmcore: CMMCorePlus,
        *,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent=parent)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        self.label = QLabel("Number of scans", self)
        self.spin_box = QSpinBox(self)
        self.spin_box.setRange(1, 1_000_000)
        self.spin_box.setSingleStep(1)
        self.spin_box.setKeyboardTracking(False)
        self.spin_box.setMinimumWidth(40)
        self.spin_box.setMaximumWidth(90)
        self.spin_box.setValue(Settings.instance().accumulation_number)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(4)
        layout.addWidget(self.label)
        layout.addWidget(self.spin_box)

        self.spin_box.valueChanged.connect(self._on_value_changed)
        settings_events().changed.connect(self._on_settings_changed)

    def get_value(self) -> int:
        """Return the configured number of accumulations."""
        return self.spin_box.value()

    def set_value(self, value: int) -> None:
        """Set the displayed number of accumulations."""
        self.spin_box.setValue(value)

    def _on_value_changed(self, value: int) -> None:
        self.valueChanged.emit(value)
        settings = Settings.instance()
        if settings.update(accumulation_number=value):
            settings.flush()

    def _on_settings_changed(self, changed: frozenset[str]) -> None:
        """Follow changes made elsewhere (e.g. in the settings dialog)."""
        if "accumulation_number" in changed:
            self.spin_box.setValue(Settings.instance().accumulation_number)
