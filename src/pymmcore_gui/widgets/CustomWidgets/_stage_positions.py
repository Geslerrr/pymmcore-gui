from __future__ import annotations

from functools import partial

from pymmcore_plus import CMMCorePlus, DeviceType

from pymmcore_gui._qt.QtCore import Qt
from pymmcore_gui._qt.QtGui import QColor, QIcon, QPixmap
from pymmcore_gui._qt.QtWidgets import (
    QColorDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from pymmcore_gui._settings import Settings
from pymmcore_gui._stage_guard import StageMoveRefusedError

# Positions are in µm; 4 decimals (0.1 nm) is finer than any stage resolves and
# hides float noise such as 0.600000000001.
_DECIMALS = 3


def _format_position(position: object) -> str:
    """Return stage coordinates as a short string without float noise."""
    if not isinstance(position, (list, tuple)):
        position = [position]
    parts = []
    for value in position:
        try:
            # "+ 0.0" turns -0.0 into 0.0
            text = f"{round(float(value), _DECIMALS) + 0.0:.{_DECIMALS}f}"
        except (TypeError, ValueError):
            parts.append(str(value))
            continue
        parts.append(text.rstrip("0").rstrip("."))
    return f"({', '.join(parts)})" if len(parts) > 1 else "".join(parts)


class StagePositionsWidget(QWidget):
    """Save named, colored stage positions and return to them later."""

    def __init__(
        self, *, parent: QWidget | None = None, mmcore: CMMCorePlus | None = None
    ) -> None:
        super().__init__(parent)
        self._mmc = mmcore or CMMCorePlus.instance()
        self._mmc.events.systemConfigurationLoaded.connect(self._refresh_stages)
        self._color = QColor("#4a90d9")
        layout = QVBoxLayout(self)
        row = QHBoxLayout()
        self._name = QLineEdit(self)
        self._name.setPlaceholderText("Position name")
        self._color_button = QPushButton("Color...", self)
        self._color_button.clicked.connect(self._choose_color)
        self._update_color_button()
        row.addWidget(self._name)
        row.addWidget(self._color_button)
        layout.addLayout(row)
        actions = QHBoxLayout()
        save = QPushButton("Save current position", self)
        save.clicked.connect(self._save)
        go = QPushButton("Go to", self)
        go.clicked.connect(lambda: self._go_to_item(self._list.currentItem()))
        remove = QPushButton("Remove", self)
        remove.clicked.connect(self._remove)
        actions.addWidget(save)
        actions.addWidget(go)
        actions.addWidget(remove)
        layout.addLayout(actions)
        layout.addWidget(QLabel("Select stages to save:"))
        self._stage_list = QListWidget(self)
        layout.addWidget(self._stage_list)
        self._list = QListWidget(self)
        self._list.itemDoubleClicked.connect(self._go_to_item)
        layout.addWidget(self._list)
        self._refresh_stages()
        self._refresh_positions()

    def _refresh_stages(self) -> None:
        self._stage_list.clear()
        # Refresh from the same API used by Stage Control.  This also runs when
        # the dock is shown, since it may be created before a config is loaded.
        stages = list(self._mmc.getLoadedDevicesOfType(DeviceType.XYStage))
        stages.extend(self._mmc.getLoadedDevicesOfType(DeviceType.Stage))
        for stage in stages:
            item = QListWidgetItem(stage)
            item.setFlags(
                Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsSelectable
                | Qt.ItemFlag.ItemIsUserCheckable
            )
            item.setCheckState(Qt.CheckState.Unchecked)
            self._stage_list.addItem(item)
        self._stage_list.setMinimumHeight(80)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._refresh_stages()

    def _choose_color(self) -> None:
        color = QColorDialog.getColor(self._color, self)
        if color.isValid():
            self._color = color
            self._update_color_button()

    def _update_color_button(self) -> None:
        swatch = QPixmap(16, 16)
        swatch.fill(self._color)
        self._color_button.setIcon(QIcon(swatch))
        self._color_button.setText(self._color.name())

    def _save(self) -> None:
        name = self._name.text().strip()
        stages = [
            self._stage_list.item(i).text()
            for i in range(self._stage_list.count())
            if self._stage_list.item(i).checkState() == Qt.CheckState.Checked
        ]
        if not name or not stages:
            QMessageBox.information(
                self, "Save position", "Enter a name and check at least one stage."
            )
            return
        try:
            positions = {}
            for stage in stages:
                if stage in self._mmc.getLoadedDevicesOfType(DeviceType.XYStage):
                    xy = self._mmc.getXYPosition(stage)
                    positions[stage] = [round(v, _DECIMALS) for v in xy]
                else:
                    positions[stage] = [round(self._mmc.getPosition(stage), _DECIMALS)]
        except Exception as e:
            QMessageBox.warning(self, "Save position", str(e))
            return
        settings = Settings.instance()
        settings.saved_stage_positions.append(
            {"name": name, "positions": positions, "color": self._color.name()}
        )
        settings.flush()
        self._refresh_positions()

    def _refresh_positions(self) -> None:
        self._list.clear()
        for index, saved in enumerate(Settings.instance().saved_stage_positions):
            positions = saved.get(
                "positions", {saved.get("stage", ""): saved.get("position", [])}
            )
            label = ", ".join(
                f"{stage}: {_format_position(position)}"
                for stage, position in positions.items()
            )
            item = QListWidgetItem(f"{saved['name']} — {label}")
            item.setForeground(QColor(str(saved.get("color", "#4a90d9"))))
            item.setData(256, index)
            self._list.addItem(item)

    def _go_to_item(self, item: QListWidgetItem | None) -> None:
        if item is None:
            return
        saved = Settings.instance().saved_stage_positions[item.data(256)]
        try:
            positions = saved.get(
                "positions", {saved.get("stage", ""): saved.get("position", [])}
            )
            for stage, position in positions.items():
                if stage in self._mmc.getLoadedDevicesOfType(DeviceType.XYStage):
                    self._mmc.setXYPosition(
                        stage, float(position[0]), float(position[1])
                    )
                else:
                    self._mmc.setPosition(stage, float(position[0]))
                self._mmc.waitForDevice(stage)
        except StageMoveRefusedError as e:
            # the main window asks whether to move anyway: if so, start over
            e.retry = partial(self._go_to_item, item)
        except Exception as e:
            QMessageBox.warning(self, "Move stage", str(e))

    def _remove(self) -> None:
        item = self._list.currentItem()
        if item is None:
            return
        settings = Settings.instance()
        del settings.saved_stage_positions[item.data(256)]
        settings.flush()
        self._refresh_positions()
