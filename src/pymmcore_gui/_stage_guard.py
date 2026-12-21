"""Checks that keep stage moves from driving the objective into the sample.

The core makes these checks itself (see `install_stage_guard`), so they apply to every
move made by this program: by a widget, an acquisition, or a script in the console.
"""

from __future__ import annotations

import itertools
import logging
import re
import threading
from contextlib import contextmanager, suppress
from functools import partial
from typing import TYPE_CHECKING, Any, NoReturn, cast

from pymmcore_plus import CMMCorePlus, Keyword

from ._qt.QtCore import QObject, Signal
from ._settings import Settings

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

HIGH_MAGNIFICATION = 100
"""Objectives with at least this magnification are protected from big Z steps."""
MAX_STEP_UP_UM = 10
"""Largest step up that such an objective may make without confirmation."""
TOLERANCE_UM = 0.1
"""Positions read from a stage are not exact: ignore differences below this."""

# "100x", "100 X" or "x100" (or with a multiplication sign), anywhere in a name
_X = f"[x{chr(0xD7)}]"
_NUMBER = r"(\d+(?:\.\d+)?)"
_MAGNIFICATION = re.compile(rf"{_NUMBER}\s*{_X}|{_X}\s*{_NUMBER}", re.IGNORECASE)

# numbers refusals in the order they were made, in any thread
_refusal_numbers = itertools.count()


def next_refusal_number() -> int:
    """Return a number that is higher than that of every refusal made so far."""
    return next(_refusal_numbers)


class StageMoveRefusedError(RuntimeError):
    """Raised in place of a stage move that could damage the objective.

    Parameters
    ----------
    message : str
        Why the move was refused.
    retry : Callable[[], object] | None
        Makes the move after all, if the user confirms it. None if they can't.

    Attributes
    ----------
    number : int
        Tells refusals apart by when they were made: a later one has a higher number.
    """

    def __init__(self, message: str, retry: Callable[[], object] | None = None) -> None:
        super().__init__(message)
        self.retry = retry
        self.number = next_refusal_number()


class StageGuardSignals(QObject):
    """Signals of a `GuardedCore`."""

    moveRefused = Signal(object)
    """Emitted with the `StageMoveRefusedError`, from the thread that tried to move."""
    homed = Signal(str)
    """Emitted with the label of a stage that was homed, so its positions changed."""


def high_magnification_presets(core: CMMCorePlus) -> list[str]:
    """Return the presets of the active channel group that select a 100x objective."""
    if not (group := core.getChannelGroup()):
        return []
    return [
        preset
        for preset in core.getAvailableConfigs(group)
        if _magnification(core, group, preset) >= HIGH_MAGNIFICATION
    ]


def _magnification(core: CMMCorePlus, group: str, preset: str) -> float:
    """Return the magnification in the name of a preset, or in a label it sets."""
    names = [preset]
    for _device, prop, value in core.getConfigData(group, preset):
        if prop == Keyword.Label:
            names.append(value)
    found = [float(a or b) for name in names for a, b in _MAGNIFICATION.findall(name)]
    return max(found, default=0)


class GuardedCore(CMMCorePlus):
    """A core that refuses stage moves that could damage the objective.

    Use `install_stage_guard` to make one out of an existing core.
    """

    guard_signals: StageGuardSignals
    # the last preset that was selected in each config group
    _selected_presets: dict[str, str]
    # the thread whose moves are not checked, because the user confirmed them
    _confirmed_thread: int | None

    # ----------------------- Checks -----------------------

    def protected_z_stage(self) -> str:
        """Return the label of the Z stage that is checked before it moves up."""
        stage = Settings.instance().protected_z_stage
        if stage and stage in self.getLoadedDevices():
            return stage
        return self.getFocusDevice()

    def homing_refusal(self) -> str:
        """Return why homing is blocked, or an empty string if it isn't."""
        if not (objective := self._high_magnification_objective()):
            return ""
        return (
            f"Homing is blocked with {objective}.\n\nTo home a stage, first select a "
            f"lower magnification in the {self.getChannelGroup()!r} group."
        )

    @contextmanager
    def confirmed_moves(self) -> Iterator[None]:
        """Don't check Z moves that this thread makes: the user confirmed them."""
        self._confirmed_thread = threading.get_ident()
        try:
            yield
        finally:
            self._confirmed_thread = None

    def _high_magnification_objective(self) -> str:
        """Describe the objective if it is (or may be) a 100x, else return ''."""
        if not (presets := high_magnification_presets(self)):
            return ""  # there is no such objective
        group = self.getChannelGroup()
        current = ""
        with suppress(RuntimeError):
            current = self.getCurrentConfig(group)
        # there is no current preset if any of its properties was changed since
        current = current or self._selected_presets.get(group, "")
        if not current:
            return "an unknown objective"
        return f"the {current} objective" if current in presets else ""

    def _check_z_move(
        self,
        stage: str,
        target: float,
        *,
        start: float | None = None,
        retry: Callable[[], object] | None = None,
    ) -> None:
        """Raise a `StageMoveRefusedError` if moving `stage` to `target` is unsafe."""
        if stage != self.protected_z_stage():
            return
        if self._confirmed_thread == threading.get_ident():
            return
        if start is None:
            start = self.getPosition(stage)
        step = target - start
        if step <= 0:
            return  # away from the sample

        reasons = []
        if step > MAX_STEP_UP_UM + TOLERANCE_UM:
            if objective := self._high_magnification_objective():
                reasons.append(
                    f"That is more than {MAX_STEP_UP_UM} µm at once with {objective}."
                )
        limit = Settings.instance().z_limit_um
        if limit is not None and target > limit + TOLERANCE_UM:
            reasons.append(f"That is above your limit of {_um(limit)}.")
        if reasons:
            move = f"{stage} would move up {_um(step)}, to {_um(target)}."
            self._refuse("\n\n".join([move, *reasons]), retry)

    def _refuse(
        self, message: str, retry: Callable[[], object] | None = None
    ) -> NoReturn:
        """Raise a `StageMoveRefusedError`, and have it shown to the user."""
        if threading.current_thread() is not threading.main_thread():
            retry = None  # there may be nobody to ask
            if self.mda.is_running():
                message += "\n\nThe acquisition was stopped."
                # some errors don't stop an MDA: it would go on at the wrong position
                self.mda.cancel()
        error = StageMoveRefusedError(message, retry)
        self.guard_signals.moveRefused.emit(error)
        raise error

    def _move_z(self, stage: str, target: float) -> None:
        """Move a stage the way that Stage Control does, so that it follows."""
        from pymmcore_widgets.control._q_stage_controller import QStageMoveAccumulator

        QStageMoveAccumulator.for_device(stage, self).move_absolute(target)

    def clear_queued_moves(self) -> None:
        """Forget the steps that Stage Control queued for the protected Z stage.

        Stage Control adds up the steps of a held arrow while the stage is busy, those
        that were refused included. Make the stage stay where it is instead, so that
        the next step is counted from there.
        """
        from pymmcore_widgets.control._q_stage_controller import QStageMoveAccumulator

        if not (stage := self.protected_z_stage()):
            return
        controller = QStageMoveAccumulator.for_device(stage, self)
        if controller._accum.is_moving:
            # not up, so it is never refused (and Stop starts a move on some stages)
            controller.move_absolute(self.getPosition(stage))

    def _forget_selected_presets(self) -> None:
        self._selected_presets.clear()

    # -------------- Core methods that move a stage --------------

    def setPosition(  # pyright: ignore [reportIncompatibleMethodOverride]
        self, *args: Any
    ) -> None:
        """Set the position of a Z stage, if it is safe."""
        stage, target = args if len(args) == 2 else (self.getFocusDevice(), *args)
        self._check_z_move(stage, target, retry=partial(self._move_z, stage, target))
        super().setPosition(*args)

    def setRelativePosition(  # pyright: ignore [reportIncompatibleMethodOverride]
        self, *args: Any
    ) -> None:
        """Move a Z stage relative to its position, if it is safe."""
        stage, delta = args if len(args) == 2 else (self.getFocusDevice(), *args)
        if stage == self.protected_z_stage():
            target = self.getPosition(stage) + delta
            retry = partial(self._move_z, stage, target)
            self._check_z_move(stage, target, retry=retry)
        super().setRelativePosition(*args)

    def loadStageSequence(
        self, stageLabel: str, positionSequence: Sequence[float]
    ) -> None:
        """Load a hardware-triggered sequence of Z positions, if they are safe."""
        if stageLabel == self.protected_z_stage():
            start = self.getPosition(stageLabel)
            for target in positionSequence:
                self._check_z_move(stageLabel, target, start=start)
                start = target
        super().loadStageSequence(stageLabel, positionSequence)

    def setProperty(
        self, label: str, propName: str, propValue: bool | float | int | str
    ) -> None:
        """Set a device property, if that doesn't make an unsafe move."""
        if propName == Keyword.Position and label == self.protected_z_stage():
            retry = partial(self.setProperty, label, propName, propValue)
            self._check_z_move(label, float(propValue), retry=retry)
        super().setProperty(label, propName, propValue)

    def setConfig(self, groupName: str, configName: str) -> None:
        """Select a preset, if that doesn't make an unsafe move."""
        for device, prop, value in self.getConfigData(groupName, configName):
            if prop == Keyword.Position and device == self.protected_z_stage():
                retry = partial(self.setConfig, groupName, configName)
                self._check_z_move(device, float(value), retry=retry)
        super().setConfig(groupName, configName)
        self._selected_presets[groupName] = configName

    def home(self, xyOrZStageLabel: str) -> None:
        """Home a stage, unless the objective is a 100x."""
        if reason := self.homing_refusal():
            self._refuse(reason)
        super().home(xyOrZStageLabel)
        self.guard_signals.homed.emit(xyOrZStageLabel)


def install_stage_guard(core: CMMCorePlus) -> GuardedCore:
    """Make `core` check its stage moves from now on, and return it."""
    if isinstance(core, GuardedCore):
        return core
    # change the class of the core itself, as others may already be using it
    core.__class__ = type("GuardedCore", (GuardedCore, type(core)), {})
    guarded = cast("GuardedCore", core)
    guarded.guard_signals = StageGuardSignals()
    guarded._selected_presets = {}
    guarded._confirmed_thread = None
    guarded.events.systemConfigurationLoaded.connect(guarded._forget_selected_presets)
    # Stage Control moves stages with a class that logs errors instead of raising them
    logging.getLogger("pymmcore-plus").addFilter(_is_not_refusal)
    return guarded


def _is_not_refusal(record: logging.LogRecord) -> bool:
    """Filter out refused moves from the log: the user is told about them anyway."""
    error = record.exc_info[1] if record.exc_info else None
    return not isinstance(error, StageMoveRefusedError)


def _um(value: float) -> str:
    return f"{round(value, 2):.10g} µm"
