from __future__ import annotations

from itertools import chain

from pymmcore_plus import CMMCorePlus, DeviceType
from pymmcore_widgets import StageWidget
from superqt.utils import create_worker

from pymmcore_gui._qt.QtCore import QMimeData, Qt
from pymmcore_gui._qt.QtGui import QDrag
from pymmcore_gui._qt.QtWidgets import (
    QApplication,
    QGridLayout,
    QGroupBox,
    QMenu,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from pymmcore_gui._settings import Settings
from pymmcore_gui._stage_guard import GuardedCore

STAGE_DEVICES = {DeviceType.Stage, DeviceType.XYStage}


class _Group(QGroupBox):
    def __init__(self, name: str, parent: QWidget | None = None) -> None:
        super().__init__(name, parent)
        self._stage_name = name
        self._drag_start = None
        self.setAcceptDrops(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_start = event.position().toPoint()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if (
            self._drag_start is not None
            and event.buttons() & Qt.MouseButton.LeftButton
            and (event.position().toPoint() - self._drag_start).manhattanLength()
            >= QApplication.startDragDistance()
        ):
            drag = QDrag(self)
            mime = QMimeData()
            mime.setText(self._stage_name)
            drag.setMimeData(mime)
            drag.exec(Qt.DropAction.MoveAction)
        super().mouseMoveEvent(event)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasText():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        source = event.mimeData().text()
        if (
            source
            and source != self._stage_name
            and callable(self.parent()._reorder_stages)
        ):
            self.parent()._reorder_stages(source, self._stage_name)
            event.acceptProposedAction()


class StagesControlWidget(QWidget):
    """Control loaded XY and Z stages, with configurable order and visibility."""

    def __init__(
        self, *, parent: QWidget | None = None, mmcore: CMMCorePlus | None = None
    ) -> None:
        super().__init__(parent=parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._mmc = mmcore or CMMCorePlus.instance()
        self._nm_connections = []
        self._stages: dict[str, StageWidget] = {}
        self._home_btns: dict[str, QPushButton] = {}
        self._homing: set[str] = set()
        self._mmc.events.systemConfigurationLoaded.connect(self._on_cfg_loaded)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        self._configure = QPushButton("Configure stages…", self)
        self._configure.clicked.connect(self._show_stage_menu)
        root.addWidget(self._configure)
        self._layout = QGridLayout()
        self._layout.setContentsMargins(5, 5, 5, 5)
        self._layout.setSpacing(5)
        root.addLayout(self._layout)
        self._on_cfg_loaded()

    def _stage_names(self) -> list[str]:
        names = list(
            chain(
                self._mmc.getLoadedDevicesOfType(DeviceType.XYStage),  # pyright: ignore [reportArgumentType]
                self._mmc.getLoadedDevicesOfType(DeviceType.Stage),  # pyright: ignore [reportArgumentType]
            )
        )
        order = Settings.instance().stage_control_order
        return sorted(
            names,
            key=lambda name: (
                order.index(name) if name in order else len(order),
                names.index(name),
            ),
        )

    def _on_cfg_loaded(self) -> None:
        self._clear()
        settings = Settings.instance()
        for stage_dev in self._stage_names():
            if stage_dev in settings.stage_control_hidden:
                continue
            bx = _Group(stage_dev, self)
            bx.setToolTip("Drag to reorder")
            stage = StageWidget(device=stage_dev, parent=bx, mmcore=self._mmc)
            if stage_dev in settings.stage_control_nm:
                self._use_nanometers(stage)
            home = QPushButton("Home", bx)
            home.setToolTip(f"Move {stage_dev} to its home (reference) position")
            home.setEnabled(stage_dev not in self._homing)
            home.clicked.connect(lambda _=False, n=stage_dev: self._home(n))
            self._stages[stage_dev] = stage
            self._home_btns[stage_dev] = home
            if (lay := bx.layout()) is not None:
                lay.addWidget(stage)
                lay.addWidget(home)
            idx = self._layout.count()
            self._layout.addWidget(bx, idx // 2, idx % 2)
        self.resize(self.sizeHint())

    def _home(self, name: str) -> None:
        """Home stage `name` in a worker thread, after confirmation."""
        if name in self._homing:
            return
        if isinstance(self._mmc, GuardedCore):
            if reason := self._mmc.homing_refusal():
                QMessageBox.warning(self, "Home stage", reason)
                return
        answer = QMessageBox.question(
            self,
            "Home stage",
            f"Home {name}?\n\nThe stage will travel to its reference position. "
            "Make sure the objective and sample are clear.",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._homing.add(name)
        if btn := self._home_btns.get(name):
            btn.setEnabled(False)
        worker = create_worker(self._do_home, name)
        # connect to a bound method so the slot runs in the GUI thread
        worker.returned.connect(self._on_homed)
        worker.start()

    def _do_home(self, name: str) -> tuple[str, str]:
        """Home `name` (runs in a worker thread). Return (name, error message)."""
        try:
            self._mmc.home(name)
            self._mmc.waitForDevice(name)
        except Exception as e:
            return name, str(e)
        return name, ""

    def _on_homed(self, result: tuple[str, str]) -> None:
        name, error = result
        self._homing.discard(name)
        # the widgets may have been rebuilt (or removed) while homing
        if btn := self._home_btns.get(name):
            btn.setEnabled(True)
        if stage := self._stages.get(name):
            if name in Settings.instance().stage_control_nm:
                self._update_nm_position(stage)
            else:
                stage._update_position_from_core()
        if error:
            QMessageBox.warning(self, "Home stage", f"Could not home {name}:\n{error}")

    def _show_stage_menu(self) -> None:
        menu = QMenu(self)
        names = self._stage_names()
        settings = Settings.instance()
        for name in names:
            sub = menu.addMenu(name)
            visible = sub.addAction("Visible")
            visible.setCheckable(True)
            visible.setChecked(name not in settings.stage_control_hidden)
            visible.toggled.connect(
                lambda checked, n=name: self._set_visible(n, checked)
            )
            nanometers = sub.addAction("Use nanometers")
            nanometers.setCheckable(True)
            nanometers.setChecked(name in settings.stage_control_nm)
            nanometers.toggled.connect(
                lambda checked, n=name: self._set_nanometers(n, checked)
            )
            pos = names.index(name)
            if pos:
                sub.addAction("Move up", lambda n=name: self._move(n, -1))
            if pos < len(names) - 1:
                sub.addAction("Move down", lambda n=name: self._move(n, 1))
        menu.exec(self._configure.mapToGlobal(self._configure.rect().bottomLeft()))

    def _set_nanometers(self, name: str, enabled: bool) -> None:
        settings = Settings.instance()
        if enabled:
            settings.stage_control_nm.add(name)
        else:
            settings.stage_control_nm.discard(name)
        settings.flush()
        self._on_cfg_loaded()

    def _use_nanometers(self, stage: StageWidget) -> None:
        """Display nm in StageWidget while keeping core commands in um."""
        stage._poll_cb.setChecked(False)
        stage._poll_cb.setEnabled(False)
        for box in stage._pos_boxes:
            box.setSuffix(" nm")
            box.setToolTip(box.toolTip().replace("µm", "nm"))
            box.setDecimals(1)
            # the limits are in um: rescale them, or the displayed position is
            # clamped at 10 mm (and leaving the box moves the stage there)
            box.setRange(box.minimum() * 1000, box.maximum() * 1000)
            box.editingFinished.disconnect(stage._move_absolute)
            box.editingFinished.connect(lambda s=stage: self._move_nm_absolute(s))
        stage._step.setSuffix(" nm")
        stage._step.setMaximum(stage._step.maximum() * 1000)
        stage._step.setToolTip("Set step size in nm")
        stage._move_btns.moveRequested.disconnect(stage._on_move_requested)
        stage._move_btns.moveRequested.connect(
            lambda x, y, s=stage: self._move_nm_relative(s, x, y)
        )
        stage._stage_controller.moveFinished.disconnect(
            stage._update_position_from_core
        )

        def move_finished_cb(s=stage):
            return self._update_nm_position(s)

        stage._stage_controller.moveFinished.connect(move_finished_cb)
        self._nm_connections.append(
            (stage._stage_controller.moveFinished, move_finished_cb)
        )
        event = (
            self._mmc.events.XYStagePositionChanged
            if stage._is_2axis
            else self._mmc.events.stagePositionChanged
        )

        # StageWidget does not subscribe to these signals in every supported
        # pymmcore-widgets version. If it does, our later connection converts
        # its displayed value after the standard micrometer refresh.
        def position_changed_cb(*args, s=stage):
            return self._update_nm_position(s)

        event.connect(position_changed_cb)
        self._nm_connections.append((event, position_changed_cb))
        self._update_nm_position(stage)

    def _update_nm_position(self, stage: StageWidget) -> None:
        from pymmcore_gui._qt.QtCore import QSignalBlocker

        if stage._device not in self._mmc.getLoadedDevicesOfType(stage._dtype):
            return
        blockers = [QSignalBlocker(box) for box in stage._pos_boxes]
        if stage._is_2axis:
            x, y = self._mmc.getXYPosition(stage._device)
            stage._x_pos.setValue(x * 1000)
            stage._y_pos.setValue(y * 1000)
        else:
            stage._y_pos.setValue(self._mmc.getPosition(stage._device) * 1000)
        del blockers

    def _move_nm_absolute(self, stage: StageWidget) -> None:
        y = stage._y_pos.value() / 1000
        val = (stage._x_pos.value() / 1000, y) if stage._is_2axis else y
        stage._do_move(val, relative=False)

    def _move_nm_relative(self, stage: StageWidget, x: float, y: float) -> None:
        if stage._invert_x.isChecked():
            x *= -1
        if stage._invert_y.isChecked():
            y *= -1
        val = (x / 1000, y / 1000) if stage._is_2axis else y / 1000
        stage._do_move(val, relative=True)

    def _set_visible(self, name: str, visible: bool) -> None:
        settings = Settings.instance()
        if visible:
            settings.stage_control_hidden.discard(name)
        else:
            settings.stage_control_hidden.add(name)
        settings.flush()
        self._on_cfg_loaded()

    def _move(self, name: str, offset: int) -> None:
        names = self._stage_names()
        index = names.index(name)
        names[index], names[index + offset] = names[index + offset], names[index]
        settings = Settings.instance()
        settings.stage_control_order = names
        settings.flush()
        self._on_cfg_loaded()

    def _reorder_stages(self, source: str, target: str) -> None:
        names = self._stage_names()
        names.remove(source)
        names.insert(names.index(target), source)
        settings = Settings.instance()
        settings.stage_control_order = names
        settings.flush()
        self._on_cfg_loaded()

    def _clear(self) -> None:
        for signal, callback in self._nm_connections:
            try:
                signal.disconnect(callback)
            except (TypeError, RuntimeError):
                pass
        self._nm_connections.clear()
        self._stages.clear()
        self._home_btns.clear()
        while self._layout.count():
            if (item := self._layout.takeAt(0)) and (widget := item.widget()):
                widget.setParent(self)
                widget.deleteLater()
