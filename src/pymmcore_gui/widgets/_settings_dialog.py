from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from pymmcore_gui._qt.QtCore import Qt
from pymmcore_gui._qt.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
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

if TYPE_CHECKING:
    from collections.abc import Mapping

FIELDS = (
    "auto_load_last_config",
    "last_config",
    "fallback_to_demo_config",
    "accumulation_number",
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


class SettingsDialog(QDialog):
    """Dialog to edit the general application settings.

    Edits are staged in the form: they are only validated, applied to the global
    `Settings` instance and written to disk by `apply` (the "OK" and "Apply"
    buttons).
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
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
            "protected_z_stage": self.protected_z_stage.currentData(),
            "z_limit_um": (
                self.z_limit_um.value() if self.z_limit_enabled.isChecked() else None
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
        if "send_error_reports" in values:
            self.send_error_reports.setCurrentIndex(
                _TRISTATE.index(values["send_error_reports"])
            )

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
