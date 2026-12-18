"""A queue of PL maps, recorded one after the other with different objectives."""

from __future__ import annotations

import contextlib
import ctypes
import logging
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import h5py
import numpy as np
from pymmcore_plus import DeviceType

from pymmcore_gui._qt.QtCore import Qt, Signal
from pymmcore_gui._qt.QtWidgets import (
    QAbstractItemView,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from pymmcore_gui._settings import Settings
from pymmcore_gui._stage_guard import TOLERANCE_UM, GuardedCore
from pymmcore_gui.widgets.CustomWidgets._pl_exposure import format_power
from pymmcore_gui.widgets.CustomWidgets._pl_stages import (
    POSITION_TOLERANCE_UM,
    STILL_UM,
    StageMover,
    move_z,
)
from pymmcore_gui.widgets.CustomWidgets._pl_time import (
    MapSize,
    Timing,
    format_duration,
    format_end,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence

    from pymmcore_plus import CMMCorePlus

    from pymmcore_gui.widgets.CustomWidgets._pl_mapping import PLMapConfig
    from pymmcore_gui.widgets.CustomWidgets._pl_stages import PLStages

logger = logging.getLogger(__name__)

OBJECTIVE_GROUPS = ("Objectives", "Objective")
"""Config groups that select the objective."""

# Give up if the turret does not report the new objective after this many seconds.
OBJECTIVE_TIMEOUT_S = 60.0

# The focus is found with a peak of this height (as a fraction of the full scale), and
# an integration time of at most FOCUS_LONGEST_MS.  That is much faster than with the
# integration time of the map.
FOCUS_LEVEL = 0.1
FOCUS_LONGEST_MS = 1000.0

# Assumed duration of the move to another setup, for the time estimate.
_SETUP_S = 30.0

# A piezo was not moved if its position is the same within this many µm.
_PIEZO_TOLERANCE_UM = 0.1


# ---------------------------------- setups ---------------------------------


@dataclass(frozen=True)
class PowerStep:
    """One map of a setup: the excitation power, and its integration time."""

    power: float
    exposure_ms: float
    level: float | None = None
    """Height of the strongest peak that was found with that time, if it was."""
    seconds_per_scan: float | None = None
    """Measured duration of one scan, if known."""

    @property
    def focus_exposure_ms(self) -> float:
        """Integration time that is just long enough to find the focus."""
        part = min(1.0, FOCUS_LEVEL / self.level) if self.level else 0.2
        return min(self.exposure_ms * part, FOCUS_LONGEST_MS)


@dataclass(frozen=True)
class StagePositions:
    """Where the stages were when a setup was made. None if there is no such stage."""

    sample_xy: tuple[float, float] | None = None
    spectro_xy: tuple[float, float] | None = None
    piezo_xy: tuple[float, float] | None = None
    piezo_z: float | None = None
    focus_z: float | None = None

    @classmethod
    def read(cls, mmc: CMMCorePlus, stages: PLStages) -> StagePositions:
        """Read the current positions."""

        def xy(stage: str) -> tuple[float, float] | None:
            if not stage:
                return None
            x, y = mmc.getXYPosition(stage)
            return float(x), float(y)

        def z(stage: str) -> float | None:
            return float(mmc.getPosition(stage)) if stage else None

        return cls(
            xy(stages.sample_xy),
            xy(stages.spectro_xy),
            xy(stages.piezo_xy),
            z(stages.piezo_z),
            z(stages.focus_z),
        )

    def near(self, other: StagePositions) -> bool:
        """Return whether the stages were not moved between the two readings."""
        for name, tolerance in (
            ("sample_xy", POSITION_TOLERANCE_UM),
            ("spectro_xy", POSITION_TOLERANCE_UM),
            ("piezo_xy", _PIEZO_TOLERANCE_UM),
            ("piezo_z", _PIEZO_TOLERANCE_UM),
            ("focus_z", STILL_UM),
        ):
            before, after = getattr(self, name), getattr(other, name)
            if before is None or after is None:
                if before is not after:
                    return False
            elif np.max(np.abs(np.subtract(before, after))) > tolerance:
                return False
        return True


@dataclass(frozen=True)
class LightState:
    """Which shutters are open, to light the sample the same way again later."""

    autoshutter: bool = False
    shutter_device: str = ""
    is_open: dict[str, bool] = field(default_factory=dict)

    @classmethod
    def read(cls, mmc: CMMCorePlus) -> LightState:
        """Read the current state of the shutters."""
        is_open: dict[str, bool] = {}
        for shutter in mmc.getLoadedDevicesOfType(DeviceType.Shutter):
            try:
                is_open[str(shutter)] = bool(mmc.getShutterOpen(shutter))
            except RuntimeError:
                logger.warning("Could not read the state of shutter %r", shutter)
        return cls(bool(mmc.getAutoShutter()), str(mmc.getShutterDevice()), is_open)

    def on(self) -> frozenset[str]:
        """Return the shutters that are open while a spectrum is taken."""
        opened = {shutter for shutter, is_open in self.is_open.items() if is_open}
        if self.autoshutter and self.shutter_device:
            opened.add(self.shutter_device)
        return frozenset(opened)

    def require(self, device: str) -> None:
        """Raise ValueError if a laser is off. Ignore devices that can't tell."""
        if device in self.is_open and device not in self.on():
            raise ValueError(f"{device} is off. Switch it on first")

    def apply(self, mmc: CMMCorePlus) -> None:
        """Bring the shutters into this state."""
        if str(mmc.getShutterDevice()) != self.shutter_device:
            mmc.setShutterDevice(self.shutter_device)
        if bool(mmc.getAutoShutter()) != self.autoshutter:
            mmc.setAutoShutter(self.autoshutter)
        for shutter, is_open in self.is_open.items():
            if self.autoshutter and shutter == self.shutter_device:
                continue  # it opens for every spectrum
            if bool(mmc.getShutterOpen(shutter)) != is_open:
                mmc.setShutterOpen(shutter, is_open)
                mmc.waitForDevice(shutter)


@dataclass(frozen=True)
class MapSetup:
    """Maps that are taken with one objective, at one position."""

    config: PLMapConfig
    """Settings of all maps, except for what is in the `steps`."""
    steps: tuple[PowerStep, ...]
    size: MapSize
    stages: PLStages
    positions: StagePositions
    objective: tuple[str, str] = ("", "")
    """Config group and preset of the objective; empty if it is not known."""
    light: LightState = field(default_factory=LightState)
    dark_correction: bool = False
    wait_s: float = 0.0
    """How long the laser needs to become stable."""
    sweep_step_um: float = 1.0
    """Step of the piezo Z when the focus is looked for."""

    @property
    def name(self) -> str:
        """Return the objective, as it is shown to the user."""
        return self.objective[1] or "Current objective"

    def task_s(self, timing: Timing, task: Task) -> float:
        """Return the estimated duration of a task."""
        if task.kind == "setup":
            return _SETUP_S
        step = self.steps[task.step]
        return step_seconds(self.size, timing, step, self.wait_s)[task.kind]

    def total_s(self, timing: Timing) -> float:
        """Return the estimated duration of all maps."""
        tasks = queue_tasks([self], move=True)
        return sum(self.task_s(timing, task) for task in tasks)


def step_seconds(
    size: MapSize, timing: Timing, step: PowerStep, wait_s: float
) -> dict[TaskKind, float]:
    """Return the estimated duration of each task for one map."""
    known = (timing, step.exposure_ms, step.seconds_per_scan)
    return {
        "focus": wait_s + size.focus_s(timing, step.focus_exposure_ms),
        # the laser is switched off for it, and needs to become stable again
        "background": size.background_s(*known) + wait_s,
        "map": size.map_s(*known),
    }


# ---------------------------------- tasks ----------------------------------

TaskKind = Literal["setup", "focus", "background", "map"]


@dataclass(frozen=True)
class Task:
    """Part of the work for one map (or the move to a setup, if `step` is -1)."""

    setup: int
    step: int
    kind: TaskKind


def queue_tasks(
    setups: Sequence[MapSetup],
    *,
    done: Collection[tuple[int, int]] = (),
    move: bool,
) -> list[Task]:
    """Return what there is to do, in order.

    `done` has the (setup, step) of maps to leave out.  Unless `move`, the stages and
    the objective are already where the setup needs them.
    """
    tasks: list[Task] = []
    for number, setup in enumerate(setups):
        steps = [i for i in range(len(setup.steps)) if (number, i) not in done]
        if steps and move:
            tasks.append(Task(number, -1, "setup"))
        for step in steps:
            tasks += [
                Task(number, step, "focus"),
                Task(number, step, "background"),
                Task(number, step, "map"),
            ]
    return tasks


@dataclass(frozen=True)
class MapOutcome:
    """How a map went."""

    status: Literal["running", "complete", "error", "canceled"]
    text: str = ""
    """More about it, for example why it failed."""


# ------------------------------ going to a setup ------------------------------


class SetupCanceled(Exception):
    """Going to a setup was canceled."""


def current_objective(mmc: CMMCorePlus, *, cached: bool = False) -> tuple[str, str]:
    """Return the config group and preset of the objective, or ("", "").

    If `cached`, don't ask the turret. That is faster, but if somebody turned it by
    hand the answer is wrong.
    """
    read = mmc.getCurrentConfigFromCache if cached else mmc.getCurrentConfig
    for group in OBJECTIVE_GROUPS:
        with contextlib.suppress(RuntimeError):
            if preset := str(read(group)).strip():
                return group, preset
    return "", ""


def select_objective(mmc: CMMCorePlus, group: str, preset: str) -> None:
    """Change the objective, and wait until the turret reports it.

    Raise RuntimeError if it doesn't: it is not safe to focus then.
    """
    if mmc.getCurrentConfig(group) == preset:
        return
    mmc.setConfig(group, preset)
    mmc.waitForConfig(group, preset)
    deadline = time.monotonic() + OBJECTIVE_TIMEOUT_S
    while mmc.getCurrentConfig(group) != preset:
        if time.monotonic() > deadline:
            raise RuntimeError(
                f"The turret does not report objective {preset!r} after it was selected"
            )
        time.sleep(0.1)


def go_to_setup(
    mmc: CMMCorePlus,
    setup: MapSetup,
    *,
    retract_um: float,
    from_focus_z: float | None = None,
    canceled: Callable[[], bool] = lambda: False,
) -> None:
    """Select the objective of a setup, and move all stages to where they were.

    The Focus Z stage first goes down by `retract_um`, and up again only once the
    objective has changed and the other stages are in place.  If anything goes wrong,
    or if it is canceled (`SetupCanceled`), it stays down.

    Parameters
    ----------
    mmc : CMMCorePlus
        The core to use.
    setup : MapSetup
        The setup to go to.
    retract_um : float
        How far to go down, measured from the lower one of the two focus positions.
    from_focus_z : float | None
        Position at which the current objective is in focus. None if that is where the
        Focus Z stage is now.
    canceled : Callable[[], bool]
        Whether to stop.
    """

    def check_canceled() -> None:
        if canceled():
            raise SetupCanceled

    stages, positions, config = setup.stages, setup.positions, setup.config
    if not stages.focus_z or positions.focus_z is None:
        raise ValueError("The Focus Z stage is not known")
    here = float(mmc.getPosition(stages.focus_z))
    focus = here if from_focus_z is None else from_focus_z
    low = min(focus, positions.focus_z) - retract_um
    if here > low:
        move_z(mmc, stages.focus_z, low, stepper=True)

    check_canceled()
    if setup.objective[0]:
        select_objective(mmc, *setup.objective)

    for stage, position, area, stepper in (
        (stages.sample_xy, positions.sample_xy, config.sample_area, True),
        (stages.spectro_xy, positions.spectro_xy, config.spectro_area, True),
        (stages.piezo_xy, positions.piezo_xy, config.piezo_area, False),
    ):
        check_canceled()
        if stage and position is not None and area is not None:
            StageMover(
                mmc,
                stage,
                take_up_um=area.take_up_um,
                approach=area.approach,
                stepper=stepper,
            ).move(*position)
    if stages.piezo_z and positions.piezo_z is not None:
        move_z(mmc, stages.piezo_z, positions.piezo_z, stepper=False)

    # The user confirmed this position, and there is nobody to ask now.
    confirmed = (
        mmc.confirmed_moves()
        if isinstance(mmc, GuardedCore)
        else contextlib.nullcontext()
    )
    check_canceled()
    with confirmed:
        move_z(mmc, stages.focus_z, positions.focus_z, stepper=True)


# ------------------------------ before the start ------------------------------


def check_output(path: Path) -> None:
    """Raise ValueError if nothing can be saved in a file, e.g. because it is open."""
    try:
        if path.exists():
            with h5py.File(path, "r+"):
                return
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=path.parent):
            return
    except OSError as exc:
        raise ValueError(
            f"Can't save to {path}. Is it open in another program? ({exc})"
        ) from exc


def check_disk_space(needed: Sequence[tuple[Path, int]]) -> None:
    """Raise ValueError if files with a number of bytes don't fit on their disks."""
    disks: dict[str, int] = {}
    for path, size in needed:
        folder = str(path.resolve().parent)
        disk = Path(folder).anchor
        disks[disk] = disks.get(disk, 0) + size
    for disk, size in disks.items():
        free = shutil.disk_usage(disk).free
        if free < 1.1 * size:
            raise ValueError(
                f"Not enough space on {disk}: the maps need {size / 1e9:.1f} GB, but "
                f"only {free / 1e9:.1f} GB are free"
            )


def describe_queue(
    mmc: CMMCorePlus,
    results: Sequence[SetupResults],
    *,
    retract_um: float,
    seconds: float,
) -> str:
    """Return what the user has to know before the queue runs on its own."""
    settings = Settings.instance()
    setups = [result.setup for result in results if result.left()]
    maps = sum(len(result.left()) for result in results)
    lines = [
        f"{maps} map{'s' if maps > 1 else ''}, {format_duration(seconds)}, ends about "
        f"{format_end(seconds)}:"
    ]
    notes: list[str] = []
    lowest = float(mmc.getPosition(setups[0].stages.focus_z))
    for result in results:
        setup, stage, z = result.setup, result.setup.stages.focus_z, 0.0
        if not result.left():
            continue
        z = setup.positions.focus_z or 0.0
        lowest = min(lowest, z)
        powers = ", ".join(f"{setup.steps[step].power:g}" for step in result.left())
        line = f"- {setup.name}: {powers} mW, {stage} at {z:.1f} µm"
        limit = settings.z_limit_um
        protected = isinstance(mmc, GuardedCore) and mmc.protected_z_stage() == stage
        if protected and limit is not None and z > limit + TOLERANCE_UM:
            line += f" (above your limit of {limit:g} µm)"
        lines.append(line)
        if setup.config.tilt is None:
            notes.append(
                f"{setup.name} is not focused again before every map, because its "
                "tilt is not corrected."
            )
        laser = setup.config.excitation_device
        if setup.light.autoshutter and setup.light.shutter_device == laser:
            notes.append(
                f"The autoshutter switches {laser} off after every spectrum, so its "
                "power may not be stable."
            )
    stage = setups[0].stages.focus_z
    lines += [
        "",
        f"{stage} goes down to {lowest - retract_um:.1f} µm before the objective "
        "changes, and up to the positions above without asking again.",
    ]
    if notes:
        lines += ["", *dict.fromkeys(notes)]
    lines += [
        "",
        "While the queue runs, don't change the sample and don't home a stage. The "
        "light is switched off at the end.",
    ]
    return "\n".join(lines)


def keep_awake(on: bool) -> None:
    """Keep the computer from going to sleep, or allow it again.

    Must be called in the same thread both times. The screen may still go off.
    """
    if sys.platform == "win32":
        continuous, system_required = 0x80000000, 0x00000001
        state = continuous | (system_required if on else 0)
        ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(state))


# ----------------------------------- widget ----------------------------------


@dataclass
class SetupResults:
    """A setup, and how its maps went."""

    setup: MapSetup
    outcomes: dict[int, MapOutcome] = field(default_factory=dict)

    def left(self) -> list[int]:
        """Return which maps are not recorded yet."""
        return [
            index
            for index in range(len(self.setup.steps))
            if index not in self.outcomes or self.outcomes[index].status != "complete"
        ]

    def status(self) -> str:
        """Summarize how the maps went."""
        if not self.outcomes:
            return "Waiting"
        total = len(self.setup.steps)
        states = [outcome.status for outcome in self.outcomes.values()]
        text = f"{states.count('complete')} of {total} done"
        if failed := states.count("error"):
            text += f", {failed} failed"
        return text

    def details(self) -> str:
        """Describe every map, for the tooltip."""
        lines = []
        names = {"running": "running", "complete": "done", "error": "failed"}
        for index, step in enumerate(self.setup.steps):
            outcome = self.outcomes.get(index)
            status = names.get(outcome.status, outcome.status) if outcome else "waiting"
            line = f"{format_power(step.power)}, {step.exposure_ms:g} ms: {status}"
            if outcome and outcome.text:
                line += f". {outcome.text}"
            lines.append(line)
        return "\n".join(lines)


def summarize(results: Sequence[SetupResults]) -> str:
    """Return how many maps were recorded, and which ones failed."""
    total = sum(len(result.setup.steps) for result in results)
    recorded = total - sum(len(result.left()) for result in results)
    text = f"{recorded} of {total} maps recorded" if total > 1 else ""
    failed = [
        f"{result.setup.name}, {format_power(result.setup.steps[index].power)}: "
        f"{outcome.text}"
        for result in results
        for index, outcome in sorted(result.outcomes.items())
        if outcome.status == "error"
    ]
    if failed:
        text += f"{', ' if text else ''}{len(failed)} failed ({'; '.join(failed)})"
    return text


class QueueGroup(QGroupBox):
    """Shows the setups to record, and how long they take."""

    changed = Signal()
    """Emitted when setups were added or removed."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Queue", parent)
        self.results: list[SetupResults] = []
        """All setups, in the order in which they are recorded."""
        self._timing = Timing()
        self.table = QTableWidget(0, 4, self)
        self.table.setHorizontalHeaderLabels(["Objective", "Powers", "Time", "Status"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        # (an empty header counts as False)
        if (header := self.table.verticalHeader()) is not None:
            header.hide()
        if (header := self.table.horizontalHeader()) is not None:
            header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
            header.setStretchLastSection(True)
        self.table.setMinimumHeight(self.table.fontMetrics().lineSpacing() * 7)
        self.total = QLabel(self)
        self.total.setWordWrap(True)
        self.add_button = QPushButton("Add to queue", self)
        self.add_button.setToolTip(
            "Add the settings above, with the objective that is selected and the "
            "stage positions as they are now.\nIntegration times that are missing "
            "are found first."
        )
        self.remove_button = QPushButton("Remove", self)
        self.remove_button.setToolTip("Remove the selected setups, or all if none is")
        self.start_button = QPushButton("Start queue", self)

        buttons = QHBoxLayout()
        for button in (self.add_button, self.remove_button, self.start_button):
            buttons.addWidget(button)
        layout = QVBoxLayout(self)
        layout.addWidget(self.table)
        layout.addWidget(self.total)
        layout.addLayout(buttons)
        self.remove_button.clicked.connect(lambda: self.remove_selected())
        self.refresh()

    def setups(self) -> list[MapSetup]:
        """Return all setups."""
        return [result.setup for result in self.results]

    def done(self) -> set[tuple[int, int]]:
        """Return (setup, step) of the maps that were recorded."""
        return {
            (number, index)
            for number, result in enumerate(self.results)
            for index, outcome in result.outcomes.items()
            if outcome.status == "complete"
        }

    def add(self, setup: MapSetup) -> None:
        """Add a setup at the end."""
        self.results.append(SetupResults(setup))
        self.refresh()
        self.changed.emit()

    def remove_selected(self) -> None:
        """Remove the selected setups, or all of them if none is selected."""
        selected = {index.row() for index in self.table.selectedIndexes()}
        self.results = [
            result
            for number, result in enumerate(self.results)
            if selected and number not in selected
        ]
        self.table.clearSelection()
        self.refresh()
        self.changed.emit()

    def clear(self) -> None:
        """Remove all setups."""
        self.results = []
        self.refresh()
        self.changed.emit()

    def forget_outcomes(self) -> None:
        """Mark all maps as not recorded."""
        for result in self.results:
            result.outcomes.clear()
        self.refresh()

    def set_timing(self, timing: Timing) -> None:
        """Estimate the durations again with other measured times."""
        self._timing = timing
        self.refresh()

    def set_acquiring(self, acquiring: bool) -> None:
        """Keep the queue from being changed while something is recorded."""
        for button in (self.add_button, self.remove_button, self.start_button):
            button.setEnabled(not acquiring)
        self.total.setVisible(not acquiring)

    def seconds(self) -> float:
        """Return the estimated time for all maps that are not recorded yet."""
        setups = self.setups()
        tasks = queue_tasks(setups, done=self.done(), move=True)
        return sum(setups[task.setup].task_s(self._timing, task) for task in tasks)

    def update_total(self) -> None:
        """Show how long the queue takes, and when it would end."""
        if not self.results:
            self.total.setText("Add a setup for every objective, then start the queue.")
            return
        left = sum(len(result.left()) for result in self.results)
        if not left:
            self.total.setText("All maps are recorded")
            return
        seconds = self.seconds()
        self.total.setText(
            f"{left} map{'s' if left > 1 else ''}, {format_duration(seconds)}, ends "
            f"about {format_end(seconds)}"
        )

    def refresh(self) -> None:
        """Show the current state of all setups."""
        self.table.setRowCount(len(self.results))
        for row, result in enumerate(self.results):
            setup = result.setup
            powers = ", ".join(f"{step.power:g}" for step in setup.steps)
            texts = (
                setup.name,
                f"{powers} mW",
                format_duration(setup.total_s(self._timing)),
                result.status(),
            )
            for column, text in enumerate(texts):
                item = self.table.item(row, column)
                if item is None:
                    item = QTableWidgetItem()
                    flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
                    item.setFlags(flags)
                    self.table.setItem(row, column, item)
                item.setText(text)
                item.setToolTip(result.details())
        self.update_total()
