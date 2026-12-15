"""Stages used by PL mapping: their roles in the config file, and reliable moves."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pymmcore_plus import DeviceType

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from pymmcore_plus import CMMCorePlus

logger = logging.getLogger(__name__)

# ------------------------------- stage roles -------------------------------

PL_STAGES_GROUP = "PLMapStages"
"""Config group that says which stage PL mapping uses for what."""


@dataclass(frozen=True)
class _Role:
    preset: str
    device_type: DeviceType
    core_property: str

    @property
    def config_line(self) -> str:
        """Line to add to the config file to assign this role."""
        return (
            f"ConfigGroup,{PL_STAGES_GROUP},{self.preset},Core,"
            f"{self.core_property},<stage name>"
        )


_ROLES: dict[str, _Role] = {
    "sample_xy": _Role("Sample XY", DeviceType.XYStage, "XYStage"),
    "spectro_xy": _Role("Spectro XY", DeviceType.XYStage, "XYStage"),
    "piezo_xy": _Role("Piezo XY", DeviceType.XYStage, "XYStage"),
    "piezo_z": _Role("Piezo Z", DeviceType.Stage, "Focus"),
    "focus_z": _Role("Focus Z", DeviceType.Stage, "Focus"),
}


@dataclass(frozen=True)
class PLStages:
    """Stage of each PL mapping role; empty if the config file does not set it."""

    sample_xy: str = ""
    spectro_xy: str = ""
    piezo_xy: str = ""
    piezo_z: str = ""
    focus_z: str = ""
    problems: dict[str, str] = field(default_factory=dict)
    """Why a role has no stage, and how to set it."""

    def require(self, *roles: str) -> None:
        """Raise ValueError if any of `roles` has no stage."""
        missing = [self.problems[role] for role in roles if role in self.problems]
        if missing:
            raise ValueError("\n".join(missing))


def read_pl_stages(mmc: CMMCorePlus) -> PLStages:
    """Read the stages used by PL mapping from the `PLMapStages` config group."""
    if PL_STAGES_GROUP in mmc.getAvailableConfigGroups():
        presets = {
            str(name).strip().casefold(): str(name)
            for name in mmc.getAvailableConfigs(PL_STAGES_GROUP)
        }
    else:
        presets = {}
    loaded = [str(device) for device in mmc.getLoadedDevices()]
    stages: dict[str, str] = {}
    problems: dict[str, str] = {}
    for key, role in _ROLES.items():
        preset = presets.get(role.preset.casefold())
        if preset is None:
            problems[key] = (
                f"No {role.preset} stage is set. Add this line to the config file: "
                f"{role.config_line}"
            )
            continue
        # "Core" settings (XYStage, Focus) name the stage in their value.
        names = [
            value if device.casefold() == "core" else device
            for device, _, value in _config_settings(
                mmc.getConfigData(PL_STAGES_GROUP, preset)
            )
        ]
        valid = [
            name
            for name in names
            if name in loaded and mmc.getDeviceType(name) == role.device_type
        ]
        if valid:
            stages[key] = valid[0]
            continue
        kind = "an XY stage" if role.device_type == DeviceType.XYStage else "a Z stage"
        problems[key] = (
            f"{role.preset} in the config group {PL_STAGES_GROUP} is set to "
            f"{', '.join(map(repr, names)) or 'nothing'}, which is not {kind} that "
            "is loaded"
        )
    return PLStages(**stages, problems=problems)


def _config_settings(data: Any) -> list[tuple[str, str, str]]:
    """Normalize common pymmcore Configuration/ConfigSetting interfaces."""
    if hasattr(data, "size") and hasattr(data, "getSetting"):
        entries = [data.getSetting(i) for i in range(int(data.size()))]
    else:
        try:
            entries = list(data)
        except TypeError:
            return []
    result: list[tuple[str, str, str]] = []
    for entry in entries:
        values = []
        for method, attr in (
            ("getDeviceLabel", "deviceLabel"),
            ("getPropertyName", "propertyName"),
            ("getPropertyValue", "propertyValue"),
        ):
            getter = getattr(entry, method, None)
            value = getter() if callable(getter) else getattr(entry, attr, "")
            values.append(str(value))
        result.append((values[0], values[1], values[2]))
    return result


def focus_direction(mmc: CMMCorePlus, piezo_z: str, focus_z: str) -> int:
    """Return 1 if both Z stages move the focus the same way, -1 if opposite.

    This follows the `FocusDirection` lines of the config file.  If either stage
    has none, they are assumed to move the same way.
    """
    piezo, focus = mmc.getFocusDirection(piezo_z), mmc.getFocusDirection(focus_z)
    return -1 if piezo * focus < 0 else 1


# ------------------------------ stepper moves ------------------------------

# How `settle` decides that a stage has stopped.  It reads the position again and
# again.  A reading is "unchanged" if it is the same as the one before it.

# Pause between two readings, in seconds.
SETTLE_POLL_S = 0.03

# Two positions are the same if they differ by at most this much, in µm.  A stage
# slower than STILL_UM / SETTLE_POLL_S (1.7 µm/s) would therefore seem to stand still.
STILL_UM = 0.05

# How far from its target a stage may stop, in µm.  Must be more than one step of the
# motor (1.25 µm on the Standa axis that was calibrated), as it can't get any closer.
POSITION_TOLERANCE_UM = 2.0

# The move is done after this many unchanged readings in a row near the target (0.09 s).
SETTLE_READINGS = 3

# The same, as long as the stage was not seen moving (0.45 s).  A move shorter than
# POSITION_TOLERANCE_UM starts near its target, so without this longer wait it would
# count as done before the motor has even started.
START_READINGS = 15

# The move has failed after this many unchanged readings in a row away from the target
# (1.5 s), for example because the stage is at a limit switch.
STALL_READINGS = 50

# The move has failed if it takes longer than this, in seconds.  Must be longer than
# the longest move in a map.
SETTLE_TIMEOUT_S = 120.0


def _distance(a: Sequence[float], b: Sequence[float]) -> float:
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def settle(
    read: Callable[[], Sequence[float]],
    *,
    start: Sequence[float],
    target: Sequence[float],
    stage: str,
) -> None:
    """Wait until a stage has stopped at its target position.

    Some stage adapters (e.g. Standa) never report that they are busy, so
    `waitForDevice` returns while the stage is still moving.  This watches the
    position instead.  Raise RuntimeError if the stage stops anywhere else.

    Parameters
    ----------
    read : Callable[[], Sequence[float]]
        Returns the current position in µm: (x, y), or (z,) for a Z stage.
    start : Sequence[float]
        Position before the move was sent, to notice when the stage starts to move.
    target : Sequence[float]
        Position that the stage was sent to.
    stage : str
        Name of the stage, for the error message.
    """
    deadline = time.monotonic() + SETTLE_TIMEOUT_S
    # Whether the stage was seen moving.  True from the beginning if it is already at
    # the target, as it won't move then.
    started = _distance(start, target) <= STILL_UM
    previous: Sequence[float] | None = None  # the last reading
    unchanged = 0  # number of unchanged readings in a row
    while True:
        position = read()
        if previous is not None and _distance(position, previous) <= STILL_UM:
            unchanged += 1
        else:
            unchanged = 0
        previous = position
        started = started or _distance(position, start) > STILL_UM
        near = _distance(position, target) <= POSITION_TOLERANCE_UM
        if near and unchanged >= (SETTLE_READINGS if started else START_READINGS):
            return
        if unchanged >= STALL_READINGS or time.monotonic() > deadline:
            raise RuntimeError(
                f"Stage {stage!r} is at {_format(position)} instead of "
                f"{_format(target)} µm. Did it reach a limit switch?"
            )
        time.sleep(SETTLE_POLL_S)


def _format(position: Sequence[float]) -> str:
    return ", ".join(f"{value:.2f}" for value in position)


class StageMover:
    """Move an XY stage, always arriving from the same direction.

    Mechanical backlash shows up whenever an axis reverses.  Before such a move
    (and before the first one) the stage first goes `take_up_um` past the target,
    so that the last bit of every move runs the same way.  The remaining error is
    then the same at every position.

    Parameters
    ----------
    mmc : CMMCorePlus
        The core to use.
    stage : str
        Label of the XY stage.
    take_up_um : float
        How far to go past the target; 0 to move straight to it.
    approach : tuple[int, int]
        Direction (1 or -1) in which X and Y arrive at the target.
    stepper : bool
        Whether to wait for the stage to really stop (see `settle`).  Not needed
        for piezo stages.
    """

    def __init__(
        self,
        mmc: CMMCorePlus,
        stage: str,
        *,
        take_up_um: float = 0.0,
        approach: tuple[int, int] = (1, 1),
        stepper: bool = True,
    ) -> None:
        self._mmc = mmc
        self._stage = stage
        self._take_up = take_up_um
        self._approach = approach
        self._stepper = stepper
        # Last target reached; None if unknown.
        self._last: tuple[float, float] | None = None

    def move(self, x: float, y: float) -> None:
        """Move to (x, y) and wait until the stage is there."""
        via = self._take_up_position(x, y)
        self._last = None
        if via != (x, y):
            self._go(*via)
        self._go(x, y)
        self._last = (x, y)

    def return_to(self, position: tuple[float, float]) -> None:
        """Move back to a starting position without raising."""
        try:
            self.move(*position)
        except Exception:
            logger.exception("Could not return stage %r to %s", self._stage, position)

    def _take_up_position(self, x: float, y: float) -> tuple[float, float]:
        if self._take_up <= 0:
            return (x, y)
        last = self._last
        via = [x, y]
        for axis, (target, sign) in enumerate(zip((x, y), self._approach, strict=True)):
            # 1e-9: rounding of the scan axes is not a reversal
            if last is None or (target - last[axis]) * sign < -1e-9:
                via[axis] = target - sign * self._take_up
        return (via[0], via[1])

    def _go(self, x: float, y: float) -> None:
        mmc, stage = self._mmc, self._stage
        start = mmc.getXYPosition(stage) if self._stepper else None
        mmc.setXYPosition(stage, x, y)
        mmc.waitForDevice(stage)
        if start is not None:
            settle(
                lambda: mmc.getXYPosition(stage),
                start=start,
                target=(x, y),
                stage=stage,
            )


def move_z(mmc: CMMCorePlus, stage: str, z: float, *, stepper: bool) -> None:
    """Move a Z stage and wait until it is there (see `StageMover`)."""
    start = mmc.getPosition(stage)
    mmc.setPosition(stage, z)
    mmc.waitForDevice(stage)
    if stepper:
        settle(
            lambda: (mmc.getPosition(stage),), start=(start,), target=(z,), stage=stage
        )
