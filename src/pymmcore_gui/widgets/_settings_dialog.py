from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from pymmcore_plus import CMMCorePlus, DeviceType

from pymmcore_gui._qt.QtCore import Qt
from pymmcore_gui._qt.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from pymmcore_gui._settings import SETTINGS_FILE_NAME, Settings
from pymmcore_gui._stage_guard import MAX_STEP_UP_UM, high_magnification_presets
from pymmcore_gui.widgets.CustomWidgets._pl_stages import (
    PL_STAGE_ROLES,
    PL_STAGE_SETTING_PREFIX,
)
from pymmcore_gui.widgets.CustomWidgets._pl_tilt import TILT_PATTERNS

if TYPE_CHECKING:
    from collections.abc import Mapping

FIELDS = (
    "auto_load_last_config",
    "last_config",
    "fallback_to_demo_config",
    "accumulation_number",
    "pl_map_default_parameters_file",
    "pl_map_tilt_pattern",
    "pl_map_piezo_z_min_um",
    "pl_map_piezo_z_max_um",
    *(PL_STAGE_SETTING_PREFIX + key for key in PL_STAGE_ROLES),
    "protected_z_stage",
    "z_limit_um",
    "pl_map_retract_um",
    "send_error_reports",
)
"""Names of the settings that can be edited in the `SettingsDialog`."""

# values of an "undecided / yes / no" combo box, in item order
_TRISTATE: tuple[bool | None, ...] = (None, True, False)


def _tristate_combo(
    undecided: str, yes: str, no: str, parent: QWidget | None = None
) -> QComboBox:
    """Return a combo box for a `bool | None` setting."""
    combo = QComboBox(parent)
    combo.addItems([undecided, yes, no])
    return combo


def _set_stage(combo: QComboBox, stage: str | None) -> None:
    """Select `stage` in a combo box whose first item stands for None."""
    index = combo.findData(stage) if stage else 0
    if index < 0:
        # keep a stage that is not in the current config
        combo.addItem(f"{stage} (not loaded)", stage)
        index = combo.count() - 1
    combo.setCurrentIndex(index)


def _high_magnification_info(core: CMMCorePlus) -> str:
    """Describe how the app protects a 100x objective, with the current config."""
    if not (group := core.getChannelGroup()):
        return "The 100x checks are off: there is no active channel group."
    if not (presets := high_magnification_presets(core)):
        return (
            "The 100x checks are off: the active channel group "
            f"({group}) has no 100x preset."
        )
    return (
        f"With {' or '.join(presets)} selected in the active channel group ({group}), "
        f"the app also warns before moving up more than {MAX_STEP_UP_UM} µm, and "
        "blocks homing."
    )


class SettingsDialog(QDialog):
    """Dialog to edit the general application settings.

    Edits are staged in the form: they are only validated, applied to the global
    `Settings` instance and written to disk by `apply` (the "OK" and "Apply"
    buttons).
    """

    def __init__(
        self, parent: QWidget | None = None, *, mmcore: CMMCorePlus | None = None
    ) -> None:
        super().__init__(parent)
        mmcore = mmcore or CMMCorePlus.instance()
        self.setWindowTitle("Settings")

        # STARTUP
        self.auto_load_last_config = _tristate_combo(
            "Ask each time", "Always", "Never", self
        )
        self.last_config = QLineEdit(self)
        self.last_config.setPlaceholderText("No config file")
        self.last_config.setClearButtonEnabled(True)
        self.last_config.setMinimumWidth(320)
        self.browse_button = QPushButton("Browse...", self)
        self.browse_button.clicked.connect(self._browse_last_config)
        self.fallback_to_demo_config = QCheckBox(
            "Load the demo config if no config file is found", self
        )

        last_config_row = QHBoxLayout()
        last_config_row.addWidget(self.last_config, 1)
        last_config_row.addWidget(self.browse_button)

        startup = QGroupBox("Startup", self)
        startup_form = QFormLayout(startup)
        startup_form.addRow("Load last config:", self.auto_load_last_config)
        startup_form.addRow("Last config file:", last_config_row)
        startup_form.addRow(self.fallback_to_demo_config)

        # ACQUISITION
        self.accumulation_number = QSpinBox(self)
        self.accumulation_number.setRange(1, 1_000_000)

        acquisition = QGroupBox("Acquisition", self)
        acquisition_form = QFormLayout(acquisition)
        acquisition_form.addRow("Number of scans:", self.accumulation_number)

        self.pl_map_default_parameters_file = QLineEdit(self)
        self.pl_map_default_parameters_file.setPlaceholderText(
            "None (restore the last session)"
        )
        self.pl_map_default_parameters_file.setClearButtonEnabled(True)
        self.pl_map_default_parameters_file.setToolTip(
            "PL map parameters file (exported from the PL Mapping widget) that is "
            "loaded on startup.\nLeave empty to restore the parameters from the "
            "last session."
        )
        self.pl_map_browse_button = QPushButton("Browse...", self)
        self.pl_map_browse_button.clicked.connect(self._browse_pl_map_parameters)
        pl_map_row = QHBoxLayout()
        pl_map_row.addWidget(self.pl_map_default_parameters_file, 1)
        pl_map_row.addWidget(self.pl_map_browse_button)
        acquisition_form.addRow("Default PL map parameters:", pl_map_row)

        # PL MAP TILT CORRECTION
        self.pl_map_tilt_pattern = QComboBox(self)
        for name, label in TILT_PATTERNS.items():
            self.pl_map_tilt_pattern.addItem(label, name)
        self.pl_map_tilt_pattern.setToolTip(
            "Where in the sample scan area the focus is measured to find the tilt"
        )
        self.pl_map_piezo_z_min_um = self._position_spin()
        self.pl_map_piezo_z_max_um = self._position_spin()

        tilt = QGroupBox("PL map tilt correction", self)
        tilt_form = QFormLayout(tilt)
        tilt_form.addRow("Leveling points:", self.pl_map_tilt_pattern)
        tilt_form.addRow("Piezo Z minimum:", self.pl_map_piezo_z_min_um)
        tilt_form.addRow("Piezo Z maximum:", self.pl_map_piezo_z_max_um)
        tilt_form.addRow(
            QLabel("Used only if the piezo Z stage does not report its range.", tilt)
        )

        # PL MAP STAGES
        self.pl_map_stages: dict[str, QComboBox] = {}
        pl_stages = QGroupBox("PL map stages", self)
        pl_stages_form = QFormLayout(pl_stages)
        for key, role in PL_STAGE_ROLES.items():
            combo = QComboBox(self)
            combo.addItem("Not set", None)
            for stage in mmcore.getLoadedDevicesOfType(role.device_type):
                combo.addItem(stage, stage)
            self.pl_map_stages[PL_STAGE_SETTING_PREFIX + key] = combo
            pl_stages_form.addRow(f"{role.label}:", combo)

        # SAFETY
        self.protected_z_stage = QComboBox(self)
        self.protected_z_stage.addItem("Default stage in Stage Control", None)
        for stage in mmcore.getLoadedDevicesOfType(DeviceType.Stage):
            self.protected_z_stage.addItem(stage, stage)

        self.z_limit_enabled = QCheckBox(self)
        self.z_limit_um = QDoubleSpinBox(self)
        self.z_limit_um.setDecimals(3)
        self.z_limit_um.setRange(-1_000_000, 1_000_000)
        self.z_limit_um.setSuffix(" µm")
        self.z_limit_um.setEnabled(False)
        self.z_limit_enabled.toggled.connect(self.z_limit_um.setEnabled)
        z_limit_row = QHBoxLayout()
        z_limit_row.addWidget(self.z_limit_enabled)
        z_limit_row.addWidget(self.z_limit_um, 1)

        self.retract_enabled = QCheckBox(self)
        self.pl_map_retract_um = QDoubleSpinBox(self)
        self.pl_map_retract_um.setDecimals(0)
        self.pl_map_retract_um.setRange(1, 1_000_000)
        self.pl_map_retract_um.setValue(1000)
        self.pl_map_retract_um.setSuffix(" µm")
        self.pl_map_retract_um.setEnabled(False)
        self.retract_enabled.toggled.connect(self.pl_map_retract_um.setEnabled)
        retract_tip = (
            "How far the PL Mapping queue lowers the Focus Z stage before it changes "
            "the objective.\nIt must be far enough for every objective to turn "
            "without touching the sample, and within the range of the stage.\nThe "
            "queue can't start until this is set."
        )
        self.retract_enabled.setToolTip(retract_tip)
        self.pl_map_retract_um.setToolTip(retract_tip)
        retract_row = QHBoxLayout()
        retract_row.addWidget(self.retract_enabled)
        retract_row.addWidget(self.pl_map_retract_um, 1)

        self.high_magnification_info = QLabel(_high_magnification_info(mmcore), self)
        self.high_magnification_info.setWordWrap(True)

        safety = QGroupBox("Safety", self)
        safety_form = QFormLayout(safety)
        safety_form.addRow("Z stage to protect:", self.protected_z_stage)
        safety_form.addRow("Warn before moving above:", z_limit_row)
        safety_form.addRow("Lower Focus Z to change objectives by:", retract_row)
        safety_form.addRow(self.high_magnification_info)

        # ERROR REPORTING
        self.send_error_reports = _tristate_combo(
            "Ask on next startup", "Enabled", "Disabled", self
        )

        reporting = QGroupBox("Error reporting", self)
        reporting_form = QFormLayout(reporting)
        reporting_form.addRow("Send error reports:", self.send_error_reports)
        reporting_form.addRow(QLabel("Takes effect after restarting.", reporting))

        # FOOTER
        settings_file = QLabel(f"Settings file: {SETTINGS_FILE_NAME}", self)
        settings_file.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )

        buttons = QDialogButtonBox.StandardButton
        self.button_box = QDialogButtonBox(
            buttons.Ok | buttons.Cancel | buttons.Apply | buttons.RestoreDefaults,
            self,
        )
        self.button_box.accepted.connect(self.accept)
        self.button_box.rejected.connect(self.reject)
        if apply_button := self.button_box.button(buttons.Apply):
            apply_button.clicked.connect(self.apply)
        if defaults_button := self.button_box.button(buttons.RestoreDefaults):
            defaults_button.clicked.connect(self.restore_defaults)

        # LAYOUT
        layout = QVBoxLayout(self)
        layout.addWidget(startup)
        layout.addWidget(acquisition)
        layout.addWidget(pl_stages)
        layout.addWidget(tilt)
        layout.addWidget(safety)
        layout.addWidget(reporting)
        layout.addWidget(settings_file)
        layout.addWidget(self.button_box)

        settings = Settings.instance()
        self.set_value({name: getattr(settings, name) for name in FIELDS})

    def value(self) -> dict[str, Any]:
        """Return the state of the form, keyed by settings field name."""
        last_config = self.last_config.text().strip()
        pl_map_file = self.pl_map_default_parameters_file.text().strip()
        return {
            "auto_load_last_config": _TRISTATE[
                self.auto_load_last_config.currentIndex()
            ],
            "last_config": Path(last_config) if last_config else None,
            "fallback_to_demo_config": self.fallback_to_demo_config.isChecked(),
            "accumulation_number": self.accumulation_number.value(),
            "pl_map_default_parameters_file": (
                Path(pl_map_file) if pl_map_file else None
            ),
            "pl_map_tilt_pattern": self.pl_map_tilt_pattern.currentData(),
            "pl_map_piezo_z_min_um": self.pl_map_piezo_z_min_um.value(),
            "pl_map_piezo_z_max_um": self.pl_map_piezo_z_max_um.value(),
            **{name: combo.currentData() for name, combo in self.pl_map_stages.items()},
            "protected_z_stage": self.protected_z_stage.currentData(),
            "z_limit_um": (
                self.z_limit_um.value() if self.z_limit_enabled.isChecked() else None
            ),
            "pl_map_retract_um": (
                self.pl_map_retract_um.value()
                if self.retract_enabled.isChecked()
                else None
            ),
            "send_error_reports": _TRISTATE[self.send_error_reports.currentIndex()],
        }

    def set_value(self, values: Mapping[str, Any]) -> None:
        """Fill the form with `values`, a mapping of settings field name to value.

        Fields that are missing from `values` are left as they are.
        """
        if "auto_load_last_config" in values:
            self.auto_load_last_config.setCurrentIndex(
                _TRISTATE.index(values["auto_load_last_config"])
            )
        if "last_config" in values:
            last_config = values["last_config"]
            self.last_config.setText(str(last_config) if last_config else "")
        if "fallback_to_demo_config" in values:
            self.fallback_to_demo_config.setChecked(values["fallback_to_demo_config"])
        if "accumulation_number" in values:
            self.accumulation_number.setValue(values["accumulation_number"])
        if "pl_map_default_parameters_file" in values:
            pl_map_file = values["pl_map_default_parameters_file"]
            self.pl_map_default_parameters_file.setText(
                str(pl_map_file) if pl_map_file else ""
            )
        if "pl_map_tilt_pattern" in values:
            self.pl_map_tilt_pattern.setCurrentIndex(
                self.pl_map_tilt_pattern.findData(values["pl_map_tilt_pattern"])
            )
        if "pl_map_piezo_z_min_um" in values:
            self.pl_map_piezo_z_min_um.setValue(values["pl_map_piezo_z_min_um"])
        if "pl_map_piezo_z_max_um" in values:
            self.pl_map_piezo_z_max_um.setValue(values["pl_map_piezo_z_max_um"])
        for name, combo in self.pl_map_stages.items():
            if name in values:
                _set_stage(combo, values[name])
        if "protected_z_stage" in values:
            _set_stage(self.protected_z_stage, values["protected_z_stage"])
        if "z_limit_um" in values:
            z_limit = values["z_limit_um"]
            self.z_limit_enabled.setChecked(z_limit is not None)
            self.z_limit_um.setValue(0 if z_limit is None else z_limit)
        if "pl_map_retract_um" in values:
            retract = values["pl_map_retract_um"]
            self.retract_enabled.setChecked(retract is not None)
            if retract is not None:
                self.pl_map_retract_um.setValue(retract)
        if "send_error_reports" in values:
            self.send_error_reports.setCurrentIndex(
                _TRISTATE.index(values["send_error_reports"])
            )

    def _position_spin(self) -> QDoubleSpinBox:
        """Return a spin box for a stage position in micrometers."""
        spin = QDoubleSpinBox(self)
        spin.setRange(-100_000.0, 100_000.0)
        spin.setDecimals(3)
        spin.setSuffix(" µm")
        return spin

    def apply(self) -> None:
        """Apply the form to the global settings and write them to disk."""
        settings = Settings.instance()
        if settings.update(**self.value()):
            settings.flush()

    def restore_defaults(self) -> None:
        """Reset the form to the default values, without applying them."""
        fields = Settings.model_fields
        self.set_value(
            {
                name: fields[name].get_default(call_default_factory=True)
                for name in FIELDS
            }
        )

    def accept(self) -> None:
        """Apply the form and close the dialog."""
        self.apply()
        super().accept()

    def _browse_last_config(self) -> None:
        """Choose the last config file with a file dialog."""
        current = self.last_config.text().strip()
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select a Micro-Manager config file",
            str(Path(current).parent) if current else "",
            "Micro-Manager config (*.cfg);;All files (*)",
        )
        if path:
            self.last_config.setText(str(Path(path)))

    def _browse_pl_map_parameters(self) -> None:
        """Choose the default PL map parameters file with a file dialog."""
        current = self.pl_map_default_parameters_file.text().strip()
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select a PL map parameters file",
            str(Path(current).parent) if current else "",
            "PL map parameters (*.json);;All files (*)",
        )
        if path:
            self.pl_map_default_parameters_file.setText(str(Path(path)))
