from __future__ import annotations

import json
import logging
import math
import re
import threading
import time
from contextlib import suppress
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, get_args

import numpy as np
from pymmcore_plus import CMMCorePlus, DeviceType
from useq import GridWidthHeight, MDAEvent, MDASequence

from pymmcore_gui import _wavelength_calibration
from pymmcore_gui._hdf5_writer import HDF5PLBackgroundWriter, HDF5PLMapWriter
from pymmcore_gui._qt.QtCore import (
    QEvent,
    QSignalBlocker,
    Qt,
    QThread,
    QTimer,
    Signal,
)
from pymmcore_gui._qt.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpacerItem,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from pymmcore_gui._settings import Settings, settings_events
from pymmcore_gui._stage_guard import GuardedCore
from pymmcore_gui.widgets.CustomWidgets._pl_exposure import (
    ExposureSearch,
    ExposureSearchCanceled,
    FoundExposure,
    SpectrumLevel,
    format_power,
    measuring_points,
    parse_powers,
    peak_level,
)
from pymmcore_gui.widgets.CustomWidgets._pl_queue import (
    OBJECTIVE_GROUPS,
    LightState,
    MapOutcome,
    MapSetup,
    PowerStep,
    QueueGroup,
    SetupCanceled,
    SetupResults,
    StagePositions,
    Task,
    check_disk_space,
    check_output,
    current_objective,
    describe_queue,
    go_to_setup,
    keep_awake,
    queue_tasks,
    step_seconds,
    summarize,
)
from pymmcore_gui.widgets.CustomWidgets._pl_stages import (
    PL_STAGE_SETTING_PREFIX,
    POSITION_TOLERANCE_UM,
    STILL_UM,
    StageMover,
    _config_settings,
    focus_direction,
    move_z,
    read_pl_stages,
)
from pymmcore_gui.widgets.CustomWidgets._pl_tilt import (
    TILT_PATTERNS,
    TiltCheck,
    TiltCheckCanceled,
    TiltResult,
    TiltStages,
    check_points,
    piezo_z_range,
)
from pymmcore_gui.widgets.CustomWidgets._pl_time import (
    PIEZO_MOVE_S,
    MapSize,
    MapTimes,
    TimeLeft,
    Timing,
    axis_count,
    focus_count,
    format_duration,
    format_end,
    tilt_check_count,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterator, Mapping, Sequence

    from pymmcore_gui._qt.QtCore import QObject
    from pymmcore_gui._qt.QtGui import QCloseEvent

logger = logging.getLogger(__name__)

Anchor = Literal["Center", "Lower left", "Lower right", "Upper left", "Upper right"]
MapMode = Literal["spectro", "piezo", "piezo_only"]


@dataclass(frozen=True)
class ScanArea:
    """Rectangular stage scan parameters in micrometers."""

    width_um: float
    height_um: float
    step_um: float
    anchor: Anchor
    # Backlash take-up: how far the stage goes past a position to always reach it
    # from the same direction. 0 moves straight there.
    take_up_um: float = 0.0

    @property
    def points(self) -> int:
        """Number of positions of the scan."""
        return axis_count(self.width_um, self.step_um) * axis_count(
            self.height_um, self.step_um
        )

    @property
    def approach(self) -> tuple[int, int]:
        """Direction (1 or -1) in which the scan runs in X and Y."""
        return (
            -1 if self.anchor.endswith("right") else 1,
            -1 if self.anchor.startswith("Upper") else 1,
        )


@dataclass(frozen=True)
class PLMapConfig:
    """All settings required to execute one PL mapping acquisition."""

    sample_stage: str
    spectro_stage: str
    sample_area: ScanArea
    spectro_area: ScanArea
    exposure_ms: float
    excitation_device: str
    output_path: Path
    sample_name: str = ""
    integrated_scans: int = 1
    note: str = ""
    # "spectro": sample XY grid x spectro-stage grid (offset / magnification).
    # "piezo": sample XY grid x piezo XY grid (offset 1:1); spectro stays still.
    # "piezo_only": piezo XY grid only; sample and spectro stages stay still.
    mode: MapMode = "spectro"
    piezo_stage: str = ""
    piezo_area: ScanArea | None = None
    piezo_z_stage: str = ""
    focus_z_stage: str = ""
    # Tilt of the sample to correct with the piezo Z; None to leave the focus alone.
    tilt: TiltResult | None = None
    # Centers of the two scans; None to use the positions where the stages are.
    sample_center_um: tuple[float, float] | None = None
    inner_center_um: tuple[float, float] | None = None
    # More to save with the map, for example its place in a queue.
    extra_metadata: Mapping[str, object] = field(default_factory=dict)

    @property
    def uses_piezo(self) -> bool:
        """True if the inner scan is the piezo (the Spectro stage stays still)."""
        return self.mode in ("piezo", "piezo_only")

    @property
    def moves_sample(self) -> bool:
        """True if the sample XY stage scans a coarse grid."""
        return self.mode != "piezo_only"

    def inner_scan(self) -> tuple[str, str, ScanArea]:
        """Return (name, stage, area) of the fine scan nested in the sample scan."""
        if self.mode == "spectro":
            return "spectro", self.spectro_stage, self.spectro_area
        if not self.uses_piezo:
            raise ValueError(f"Unknown PL map mode {self.mode!r}")
        if not self.piezo_stage or self.piezo_area is None:
            raise ValueError("Select a piezo XY stage and scan area")
        return "piezo", self.piezo_stage, self.piezo_area


def _axis_coordinates(
    anchor_pos: float, size: float, step: float, low_side: bool | None
) -> np.ndarray:
    """Return sorted coordinates covering the full requested span."""
    if not all(math.isfinite(value) for value in (anchor_pos, size, step)):
        raise ValueError("Scan position, size, and step must be finite")
    if size <= 0 or step <= 0:
        raise ValueError("Scan size and step must be greater than zero")
    start = (
        anchor_pos - size / 2
        if low_side is None
        else anchor_pos
        if low_side
        else anchor_pos - size
    )
    end = (
        anchor_pos + size / 2
        if low_side is None
        else anchor_pos + size
        if low_side
        else anchor_pos
    )
    sign = 1.0 if end >= start else -1.0
    count = math.floor(abs(end - start) / step)
    values = [start + sign * step * index for index in range(count + 1)]
    if not math.isclose(values[-1], end, rel_tol=1e-10, abs_tol=1e-10):
        values.append(end)
    return np.sort(np.asarray(values, dtype=np.float64))


def scan_axes(
    area: ScanArea, center: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Create ascending X/Y coordinate axes for a center- or corner-anchored scan."""
    if area.anchor == "Center":
        low_x: bool | None = None
        low_y: bool | None = None
    else:
        low_x = area.anchor.endswith("left")
        low_y = area.anchor.startswith("Lower")
    return (
        _axis_coordinates(center[0], area.width_um, area.step_um, low_x),
        _axis_coordinates(center[1], area.height_um, area.step_um, low_y),
    )


def _scan_order(
    x_axis: np.ndarray, y_axis: np.ndarray, anchor: Anchor, *, one_way: bool = False
) -> Iterator[tuple[int, int, float, float]]:
    """Yield axis indexes and coordinates row by row.

    Rows alternate in direction (serpentine), or all run the same way if `one_way`.
    """
    y_indices = list(range(len(y_axis)))
    x_indices = list(range(len(x_axis)))
    if anchor.startswith("Upper"):
        y_indices.reverse()
    first_x_reverse = anchor.endswith("right")
    for row, y_index in enumerate(y_indices):
        reverse_x = first_x_reverse ^ (bool(row % 2) and not one_way)
        columns = list(reversed(x_indices)) if reverse_x else x_indices
        for x_index in columns:
            yield y_index, x_index, float(x_axis[x_index]), float(y_axis[y_index])


def build_mda_sequence(
    config: PLMapConfig,
    sample_shape: tuple[int, int],
    inner_shape: tuple[int, int],
    integrated_scans: int = 1,
) -> MDASequence:
    """Create a useq sequence with mapping parameters and integration count."""
    inner_name, inner_stage, inner_area = config.inner_scan()
    details: dict[str, object] = {
        "kind": "nested_pl_map",
        "mode": config.mode,
        "sample_stage": config.sample_stage,
        "spectro_stage": config.spectro_stage,
        "sample_area": asdict(config.sample_area) if config.moves_sample else None,
        "sample_shape_yx": sample_shape,
        "inner_stage": inner_stage,
        "inner_area": asdict(inner_area),
        "inner_shape_yx": inner_shape,
        f"{inner_name}_stage": inner_stage,
        f"{inner_name}_area": asdict(inner_area),
        f"{inner_name}_shape_yx": inner_shape,
        "exposure_ms": config.exposure_ms,
        "integrated_scans": integrated_scans,
        "excitation_device": config.excitation_device,
        "output_path": str(config.output_path),
    }
    return MDASequence(
        grid_plan=GridWidthHeight(
            width=inner_area.width_um,
            height=inner_area.height_um,
            fov_width=inner_area.step_um,
            fov_height=inner_area.step_um,
        ),
        metadata={"pymmcore_gui": details},
    )


def _camera_metadata(mmc: CMMCorePlus) -> dict[str, object]:
    """Describe the camera, including settings such as its dark correction."""
    camera = str(mmc.getCameraDevice())
    properties = {
        str(name): str(mmc.getProperty(camera, name))
        for name in mmc.getDevicePropertyNames(camera)
    }
    # a spectrometer with its own calibration doesn't use the file
    calibration_file = (
        ""
        if properties.get("WavelengthCoefficients")
        else str(_wavelength_calibration.WAVELENGTH_CALIBRATION_FILE)
    )
    return {
        "camera_label": camera,
        "camera_properties": properties,
        "wavelength_calibration_file": calibration_file,
    }


def _full_scale(mmc: CMMCorePlus) -> float:
    """Return the highest value that a pixel of the camera can have."""
    return float(2 ** int(mmc.getImageBitDepth()) - 1)


def _acquire_spectrum(
    mmc: CMMCorePlus, integrated_scans: int, levels: list[float] | None = None
) -> np.ndarray:
    """Snap and sum `integrated_scans` spectra at the current positions.

    The height of the strongest peak of every single scan is added to `levels`, as a
    fraction of the full scale. The sum does not show whether a scan was saturated.
    """
    full_scale = 0.0 if levels is None else _full_scale(mmc)
    spectrum_sum: np.ndarray | None = None
    for _ in range(max(1, integrated_scans)):
        mmc.snapImage()
        frame = np.asarray(mmc.getImage(), dtype=np.float64)
        if levels is not None:
            levels.append(peak_level(frame, full_scale))
        spectrum_sum = frame.copy() if spectrum_sum is None else spectrum_sum + frame
    assert spectrum_sum is not None
    return spectrum_sum


def _optional_xy(mmc: CMMCorePlus, stage: str) -> tuple[float, float] | None:
    """Return a stage's XY position, or None if no stage is selected."""
    if not stage:
        return None
    x, y = mmc.getXYPosition(stage)
    return (float(x), float(y))


_MAGNIFICATION_RE = re.compile(
    r"(?<![\w.])(?:X\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*X)(?!\w)",
    re.IGNORECASE,
)
_EXCITATION_POWER_PROPERTY = "PowerSetpoint"
# Output that a laser measures itself, if it can (like the Coherent Cube).
_EXCITATION_OUTPUT_PROPERTY = "PowerReadback"


def _objective_label(mmc: CMMCorePlus) -> str:
    """Return the active objective label from the configured objective group."""
    errors: list[str] = []
    for group in ("Objectives", "Objective"):
        try:
            preset = str(mmc.getCurrentConfig(group)).strip()
            if not preset:
                continue
            data = mmc.getConfigData(group, preset)
            settings = _config_settings(data)
            for device, prop, value in settings:
                if prop.casefold() == "label" and "objective" in device.casefold():
                    return value
                if prop.casefold() == "state" and "objective" in device.casefold():
                    # (this preset is selected, so the turret is in that state)
                    return str(mmc.getStateLabel(device))
            # Some configurations use the objective label itself as the preset.
            if _MAGNIFICATION_RE.search(preset):
                return preset
        except Exception as exc:
            errors.append(f"{group}: {exc}")
    detail = f" ({'; '.join(errors)})" if errors else ""
    raise ValueError(
        f"Could not determine the active objective from Objectives/Objective{detail}"
    )


def _objective_magnification(mmc: CMMCorePlus) -> float:
    """Read and validate the magnification embedded in the active objective label."""
    label = _objective_label(mmc)
    return _magnification_from_label(label)


def _magnification_from_label(label: str) -> float:
    """Parse one positive magnification from an objective label."""
    matches = _MAGNIFICATION_RE.findall(label)
    values = {float(before or after) for before, after in matches}
    if len(values) != 1:
        raise ValueError(
            f"Objective label does not specify one magnification: {label!r}"
        )
    magnification = values.pop()
    if not math.isfinite(magnification) or magnification <= 0:
        raise ValueError(f"Invalid objective magnification in label: {label!r}")
    return magnification


def _power_property(mmc: CMMCorePlus, device: str) -> str:
    """Return the name of the power property, as the excitation device spells it."""
    for name in mmc.getDevicePropertyNames(device):
        if str(name).casefold() == _EXCITATION_POWER_PROPERTY.casefold():
            return str(name)
    raise ValueError(
        f"Excitation device {device!r} has no {_EXCITATION_POWER_PROPERTY!r} property"
    )


def _excitation_properties(mmc: CMMCorePlus, device: str) -> tuple[dict[str, str], str]:
    """Snapshot excitation device properties and return its configured power."""
    power_property = _power_property(mmc, device)
    properties: dict[str, str] = {}
    for name in mmc.getDevicePropertyNames(device):
        key = str(name)
        properties[key] = str(mmc.getProperty(device, key))
    return properties, properties[power_property]


def _check_powers(mmc: CMMCorePlus, device: str, powers: Sequence[float]) -> None:
    """Raise ValueError if the excitation device can't be set to one of the powers."""
    name = _power_property(mmc, device)
    if not mmc.hasPropertyLimits(device, name):
        return
    low = float(mmc.getPropertyLowerLimit(device, name))
    high = float(mmc.getPropertyUpperLimit(device, name))
    if bad := [power for power in powers if not low <= power <= high]:
        raise ValueError(
            f"{device} can't be set to {', '.join(map(format_power, bad))}: its range "
            f"is {low:g} to {format_power(high)}"
        )


def _get_power(mmc: CMMCorePlus, device: str) -> float:
    """Return the power that the excitation device is set to."""
    name = _power_property(mmc, device)
    # An answer that got lost on the serial port reads as 0, so try more than once
    for attempt in range(5):
        if attempt:
            time.sleep(0.1)
        if power := float(mmc.getProperty(device, name)):
            return power
    return 0.0


def _set_power(mmc: CMMCorePlus, device: str, power: float) -> None:
    """Set the excitation power, and check that the device accepted it.

    The Coherent Cube does not report an error if it ignores a power.
    """
    name = _power_property(mmc, device)
    mmc.setProperty(device, name, _format_number(power))
    mmc.waitForDevice(device)
    actual = 0.0
    for attempt in range(5):  # see `_get_power`
        if attempt:
            time.sleep(0.1)
        actual = float(mmc.getProperty(device, name))
        if abs(actual - power) <= 0.1 * power:
            return
    raise ValueError(
        f"{device} is set to {format_power(actual)} instead of {format_power(power)}"
    )


def _output_problem(mmc: CMMCorePlus, device: str, power: float) -> str:
    """Return a message if a laser is on, but its output is far below its setpoint.

    Return "" if it is all right, or if the device can't tell.
    """
    if (
        not mmc.hasProperty(device, _EXCITATION_OUTPUT_PROPERTY)
        or mmc.getDeviceType(device) != DeviceType.Shutter
        or not mmc.getShutterOpen(device)
    ):
        return ""
    output = 0.0
    for attempt in range(5):
        if attempt:
            time.sleep(0.1)
        output = float(mmc.getProperty(device, _EXCITATION_OUTPUT_PROPERTY))
        if output >= 0.7 * power:
            return ""
    return (
        f"{device} measures an output of only {format_power(output)}, but is set to "
        f"{format_power(power)}"
    )


def _switch_excitation_off(mmc: CMMCorePlus, device: str) -> None:
    """Switch the excitation off, e.g. at the end of a queue.

    If the device is a shutter it is closed, which switches a Coherent laser off.
    Otherwise its power is set to the lowest value.
    """
    if mmc.getDeviceType(device) == DeviceType.Shutter:
        mmc.setShutterOpen(device, False)
        mmc.waitForDevice(device)
    else:
        _DarkExcitation(mmc, device, _power_property(mmc, device)).apply("")


class _DarkExcitation:
    """Switch the excitation source off for a background, and restore it afterwards.

    A shutter device (e.g. a laser whose ``State`` turns emission on/off) is closed;
    autoshutter is suspended if it would reopen it on ``snapImage``.  Any other device
    has its power property set to its lowest allowed value (0 unless the device limits
    forbid it -- many lasers reject a 0 mW setpoint).
    """

    def __init__(self, mmc: CMMCorePlus, device: str, power_property: str) -> None:
        self._mmc = mmc
        self._device = device
        self._power_property = power_property
        self._power_to_restore: str | None = None
        self._shutter_was_open: bool | None = None
        self._autoshutter_to_restore: bool | None = None

    def apply(self, current_power: str) -> str:
        """Darken the source and return a description of the dark state."""
        mmc, device = self._mmc, self._device
        if mmc.getDeviceType(device) == DeviceType.Shutter:
            if mmc.getAutoShutter() and mmc.getShutterDevice() == device:
                self._autoshutter_to_restore = True
                mmc.setAutoShutter(False)
            self._shutter_was_open = bool(mmc.getShutterOpen(device))
            mmc.setShutterOpen(device, False)
            mmc.waitForDevice(device)
            return "shutter closed"
        power = 0.0
        if mmc.hasPropertyLimits(device, self._power_property):
            power = max(power, mmc.getPropertyLowerLimit(device, self._power_property))
        self._power_to_restore = current_power
        mmc.setProperty(device, self._power_property, _format_number(power))
        mmc.waitForDevice(device)
        return _format_number(power)

    def restore(self) -> list[str]:
        """Restore the original state. Return messages for anything that failed."""
        errors: list[str] = []
        mmc, device = self._mmc, self._device
        steps: list[tuple[str, Callable[[], object]]] = []
        if self._power_to_restore is not None:
            power = self._power_to_restore
            steps.append(
                (
                    f"{self._power_property} to {power}",
                    lambda: mmc.setProperty(device, self._power_property, power),
                )
            )
        if self._shutter_was_open:
            steps.append(("shutter open", lambda: mmc.setShutterOpen(device, True)))
        if self._autoshutter_to_restore:
            steps.append(("autoshutter on", lambda: mmc.setAutoShutter(True)))
        for what, step in steps:
            try:
                step()
            except Exception as exc:
                logger.exception("Could not restore excitation %s", what)
                errors.append(f"Could not restore {device} {what}: {exc}")
        return errors


def record_dark_spectrum(mmc: CMMCorePlus, camera: str, excitation: str) -> str:
    """Switch on the dark correction of a camera that has no shutter (the CCS100).

    The excitation source, if any, is off while the camera records its dark spectrum.
    Return a message about what failed, or "".
    """
    errors: list[str] = []
    dark: _DarkExcitation | None = None
    try:
        if excitation:
            _, power = _excitation_properties(mmc, excitation)
            dark = _DarkExcitation(mmc, excitation, _power_property(mmc, excitation))
            dark.apply(power)
        mmc.setProperty(camera, "DarkCorrection", "On")  # returns once it is recorded
    except Exception as exc:
        errors.append(str(exc))
    finally:
        if dark is not None:
            errors += dark.restore()
    return "; ".join(errors)


def _dark_correction(mmc: CMMCorePlus) -> bool | None:
    """Return whether the camera corrects for its dark spectrum, or None if it can't."""
    camera = str(mmc.getCameraDevice())
    if not mmc.hasProperty(camera, "DarkCorrection"):
        return None
    return str(mmc.getProperty(camera, "DarkCorrection")) == "On"


def _restore_dark_correction(mmc: CMMCorePlus, on: bool | None, excitation: str) -> str:
    """Switch the dark correction on or off, if it isn't already.

    The CCS100 switches it off when the integration time changes, as it needs a new
    dark spectrum then.  Return a message about what failed, or "".
    """
    if on is None or _dark_correction(mmc) in (None, on):
        return ""
    camera = str(mmc.getCameraDevice())
    if on:
        return record_dark_spectrum(mmc, camera, excitation)
    mmc.setProperty(camera, "DarkCorrection", "Off")
    return ""


def _format_number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(value)


def _combined_sample_axes(
    sample_x: np.ndarray,
    sample_y: np.ndarray,
    spectro_x: np.ndarray,
    spectro_y: np.ndarray,
    spectro_start: tuple[float, float],
    magnification: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return output axes and the number of duplicate sample-plane positions.

    Spectra taken at a duplicate position overwrite each other in the map image;
    every spectrum is still kept in the frame records.
    """
    x_values = np.round(
        sample_x[:, None] + (spectro_x[None, :] - spectro_start[0]) / magnification,
        9,
    )
    y_values = np.round(
        sample_y[:, None] + (spectro_y[None, :] - spectro_start[1]) / magnification,
        9,
    )
    total = sample_x.size * sample_y.size * spectro_x.size * spectro_y.size
    positions = {
        (float(x), float(y))
        for sy in range(sample_y.size)
        for sx in range(sample_x.size)
        for py in range(spectro_y.size)
        for px in range(spectro_x.size)
        for x, y in ((x_values[sx, px], y_values[sy, py]),)
    }
    return np.unique(x_values), np.unique(y_values), total - len(positions)


@dataclass(frozen=True)
class _ScanPlan:
    """Positions visited by a map, worked out from where the stages are now."""

    inner_name: str
    inner_stage: str
    inner_area: ScanArea
    objective_label: str
    magnification: float | None
    inner_scale: float
    sample_center: tuple[float, float]
    inner_center: tuple[float, float]
    spectro_center: tuple[float, float] | None
    sample_x: np.ndarray
    sample_y: np.ndarray
    inner_x: np.ndarray
    inner_y: np.ndarray

    def position(
        self, sample: tuple[float, float], inner: tuple[float, float]
    ) -> tuple[float, float]:
        """Return the sample-plane position for a sample and an inner position."""
        (sx, sy), (ix, iy), (cx, cy) = sample, inner, self.inner_center
        return (sx + (ix - cx) / self.inner_scale, sy + (iy - cy) / self.inner_scale)

    def corners(self) -> list[tuple[float, float]]:
        """Return the sample-plane positions of the corners of the map."""
        return [
            self.position(
                (float(self.sample_x[ix]), float(self.sample_y[iy])),
                (float(self.inner_x[ix]), float(self.inner_y[iy])),
            )
            for ix in (0, -1)
            for iy in (0, -1)
        ]


def _plan_scan(mmc: CMMCorePlus, cfg: PLMapConfig) -> _ScanPlan:
    """Work out the positions visited by a map around the current stage positions."""
    inner_name, inner_stage, inner_area = cfg.inner_scan()
    piezo_mode = cfg.uses_piezo
    if cfg.moves_sample and cfg.sample_stage == inner_stage:
        raise ValueError(
            f"Sample and {inner_name.capitalize()} must be different XY stages"
        )
    magnification: float | None
    if piezo_mode:
        # The piezo moves the sample itself: offsets are used 1:1 and the
        # objective is recorded only when it can be determined.
        try:
            objective_label = _objective_label(mmc)
            magnification = _magnification_from_label(objective_label)
        except ValueError:
            objective_label, magnification = "", None
        inner_scale = 1.0
    else:
        objective_label = _objective_label(mmc)
        magnification = _magnification_from_label(objective_label)
        inner_scale = magnification
    if cfg.moves_sample:
        sample_xy = cfg.sample_center_um or mmc.getXYPosition(cfg.sample_stage)
        sample_center = (float(sample_xy[0]), float(sample_xy[1]))
    else:
        # The sample stage stays put; its position is only recorded.
        fixed_xy = (
            _optional_xy(mmc, cfg.sample_stage)
            if cfg.sample_stage != inner_stage
            else None
        )
        sample_center = fixed_xy if fixed_xy is not None else (0.0, 0.0)
    inner_xy = cfg.inner_center_um or mmc.getXYPosition(inner_stage)
    inner_center = (float(inner_xy[0]), float(inner_xy[1]))
    spectro_center: tuple[float, float] | None = inner_center
    if piezo_mode:
        spectro_center = _optional_xy(mmc, cfg.spectro_stage)
    if cfg.moves_sample:
        sample_x, sample_y = scan_axes(cfg.sample_area, sample_center)
    else:
        sample_x = np.array([sample_center[0]])
        sample_y = np.array([sample_center[1]])
    inner_x, inner_y = scan_axes(inner_area, inner_center)
    return _ScanPlan(
        inner_name=inner_name,
        inner_stage=inner_stage,
        inner_area=inner_area,
        objective_label=objective_label,
        magnification=magnification,
        inner_scale=inner_scale,
        sample_center=sample_center,
        inner_center=inner_center,
        spectro_center=spectro_center,
        sample_x=sample_x,
        sample_y=sample_y,
        inner_x=inner_x,
        inner_y=inner_y,
    )


class _PiezoFocus:
    """Keep the sample in focus during a map, with the piezo Z stage."""

    def __init__(self, mmc: CMMCorePlus, stage: str, tilt: TiltResult) -> None:
        self._mmc = mmc
        self._stage = stage
        self._tilt = tilt
        self._last: float | None = None
        self._start = float(mmc.getPosition(stage))

    def check(self, corners: list[tuple[float, float]]) -> str:
        """Raise ValueError if the focus is out of reach anywhere on the map.

        After refocusing, when nobody can do anything about it, only return a message:
        part of the map is a little out of focus then.
        """
        low, high = self._tilt.piezo_z_range_um
        heights = [self._tilt.plane.z(x, y) for x, y in corners]
        if min(heights) >= low - 1e-6 and max(heights) <= high + 1e-6:
            return ""
        message = (
            f"The tilt correction needs piezo Z positions from {min(heights):.2f} "
            f"to {max(heights):.2f} µm, outside its range of {low:g} to {high:g} µm"
        )
        if self._tilt.refocused_um is None:
            raise ValueError(f"{message}. Check the tilt again")
        return message

    def move(self, position: tuple[float, float]) -> float:
        """Focus at a sample-plane position. Return the piezo Z position."""
        low, high = self._tilt.piezo_z_range_um
        z = min(max(self._tilt.plane.z(*position), low), high)
        if self._last is None or abs(z - self._last) > 1e-3:
            move_z(self._mmc, self._stage, z, stepper=False)
            self._last = z
        return z

    def restore(self) -> None:
        """Return the piezo to its starting position without raising."""
        if self._last is None:
            return
        try:
            move_z(self._mmc, self._stage, self._start, stepper=False)
        except Exception:
            logger.exception("Could not return stage %r", self._stage)


class _TiltXY:
    """Move to sample-plane positions of a map, to check the focus there.

    The sample stage is used if the map moves it.  Otherwise (piezo only) the
    sample stays put and the piezo XY stage moves it instead.
    """

    def __init__(self, mmc: CMMCorePlus, cfg: PLMapConfig, plan: _ScanPlan) -> None:
        self._plan = plan
        self._moves_sample = cfg.moves_sample
        if cfg.moves_sample:
            self.mover = StageMover(
                mmc,
                cfg.sample_stage,
                take_up_um=cfg.sample_area.take_up_um,
                approach=cfg.sample_area.approach,
            )
        else:
            self.mover = StageMover(
                mmc,
                plan.inner_stage,
                take_up_um=plan.inner_area.take_up_um,
                approach=plan.inner_area.approach,
                stepper=not cfg.uses_piezo,
            )

    def _inner(self, x: float, y: float) -> tuple[float, float]:
        """Return the position of the inner stage that puts (x, y) in view."""
        plan = self._plan
        (sx, sy), (cx, cy) = plan.sample_center, plan.inner_center
        return (cx + (x - sx) * plan.inner_scale, cy + (y - sy) * plan.inner_scale)

    def move(self, x: float, y: float) -> None:
        """Bring the sample-plane position (x, y) into view."""
        self.mover.move(*((x, y) if self._moves_sample else self._inner(x, y)))

    def go_back(self) -> None:
        """Move the stage back to where it was when the map was planned."""
        self.move(*self._plan.sample_center)

    def points(self, pattern: str) -> list[tuple[float, float]]:
        """Return the sample-plane positions at which to check the focus."""
        plan = self._plan
        if self._moves_sample:
            return check_points(plan.sample_x, plan.sample_y, pattern)
        (sx, sy), (cx, cy) = plan.sample_center, plan.inner_center
        x = sx + (plan.inner_x - cx) / plan.inner_scale
        y = sy + (plan.inner_y - cy) / plan.inner_scale
        return check_points(x, y, pattern)


def _tilt_check(
    mmc: CMMCorePlus,
    cfg: PLMapConfig,
    plan: _ScanPlan,
    mover: _TiltXY,
    *,
    points: list[tuple[float, float]],
    z_range: tuple[float, float],
    sweep_step_um: float,
    integrated_scans: int,
    progress: Callable[[int, int], None],
    canceled: Callable[[], bool],
) -> TiltCheck:
    """Return a tilt check that uses the stages of a map and its spectrometer."""
    wavelengths: np.ndarray | None = None
    with suppress(Exception):  # only to name the PL band
        wavelengths = _wavelength_calibration.wavelength_axis(
            mmc, int(mmc.getImageWidth())
        )
    return TiltCheck(
        TiltStages(
            move_xy=mover.move,
            get_piezo_z=lambda: float(mmc.getPosition(cfg.piezo_z_stage)),
            move_piezo_z=lambda z: move_z(mmc, cfg.piezo_z_stage, z, stepper=False),
            get_focus_z=lambda: float(mmc.getPosition(cfg.focus_z_stage)),
            move_focus_z=lambda z: move_z(mmc, cfg.focus_z_stage, z, stepper=True),
            measure=lambda: _acquire_spectrum(mmc, integrated_scans),
        ),
        points=points,
        corners=plan.corners(),
        center=plan.sample_center,
        z_range=z_range,
        sweep_step_um=sweep_step_um,
        focus_sign=focus_direction(mmc, cfg.piezo_z_stage, cfg.focus_z_stage),
        progress=progress,
        canceled=canceled,
        wavelengths=wavelengths,
    )


class _PLMapWorker(QThread):
    """Acquire a two-stage PL scan and write its sample-plane map."""

    progressChanged = Signal(int, int)
    statusChanged = Signal(str)
    failed = Signal(str)
    warning = Signal(str)
    timed = Signal(object)
    """Emitted at the end with the `MapTimes`."""

    def __init__(self, mmc: CMMCorePlus, config: PLMapConfig) -> None:
        super().__init__()
        self._mmc = mmc
        self._config = config
        self._cancel = threading.Event()
        self.peak = 0.0
        """Strongest peak of all scans so far, as a fraction of the full scale."""

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:
        writer: HDF5PLMapWriter | None = None
        current_status = "complete"
        error: str | None = None
        # Stages to move back to their starting position once the run ends.
        start_positions: dict[StageMover, tuple[float, float]] = {}
        focus: _PiezoFocus | None = None
        try:
            cfg = self._config
            piezo_mode = cfg.uses_piezo
            plan = _plan_scan(self._mmc, cfg)
            inner_name, inner_stage = plan.inner_name, plan.inner_stage
            inner_area, inner_scale = plan.inner_area, plan.inner_scale
            sample_center, inner_center = plan.sample_center, plan.inner_center
            sample_x, sample_y = plan.sample_x, plan.sample_y
            inner_x, inner_y = plan.inner_x, plan.inner_y
            excitation_properties, excitation_power = _excitation_properties(
                self._mmc, cfg.excitation_device
            )
            integrated_scans = max(1, int(cfg.integrated_scans))
            output_x, output_y, duplicates = _combined_sample_axes(
                sample_x,
                sample_y,
                inner_x,
                inner_y,
                inner_center,
                inner_scale,
            )
            if duplicates:
                message = (
                    f"Sample and {inner_name} scans overlap: {duplicates} spectra "
                    "share a sample-plane position with another spectrum and will "
                    "overwrite it in the map image (all spectra are kept in the "
                    "frame records)"
                )
                logger.warning(message)
                self.warning.emit(message)
            inner_shape = (len(inner_y), len(inner_x))
            sequence = build_mda_sequence(
                cfg,
                (len(sample_y), len(sample_x)),
                inner_shape,
                integrated_scans,
            )
            total = len(sample_x) * len(sample_y) * len(inner_x) * len(inner_y)
            # Backgrounds depend on the spectro position; it is fixed in piezo mode.
            spectro_shape = (1, 1) if piezo_mode else inner_shape
            self._mmc.setExposure(cfg.exposure_ms)
            pixel_width = int(self._mmc.getImageWidth())
            pixel_height = int(self._mmc.getImageHeight())
            wavelengths = _wavelength_calibration.wavelength_axis(
                self._mmc, pixel_width
            )
            sensitivity = _wavelength_calibration.sensitivity_table(self._mmc)
            if cfg.tilt is not None:
                focus = _PiezoFocus(self._mmc, cfg.piezo_z_stage, cfg.tilt)
                if message := focus.check(plan.corners()):
                    self.warning.emit(message)
            metadata = {
                "sample_name": cfg.sample_name,
                "note": cfg.note,
                **_camera_metadata(self._mmc),
                "excitation_device": cfg.excitation_device,
                "excitation_power": excitation_power,
                "excitation_power_property": _EXCITATION_POWER_PROPERTY,
                "excitation_device_properties": excitation_properties,
                "exposure_ms": cfg.exposure_ms,
                "integrated_scans": integrated_scans,
                "objective_label": plan.objective_label,
                "objective_magnification": plan.magnification,
                "sample_stage": cfg.sample_stage,
                "sample_stage_moved": cfg.moves_sample,
                "spectro_stage": cfg.spectro_stage,
                "sample_center_um": sample_center,
                "spectro_center_um": plan.spectro_center,
                "spectro_grid_shape": spectro_shape,
                "map_mode": cfg.mode,
                "inner_stage": inner_stage,
                "inner_center_um": inner_center,
                "inner_offset_scale": inner_scale,
                "sample_take_up_um": cfg.sample_area.take_up_um,
                "inner_take_up_um": inner_area.take_up_um,
                "piezo_z_stage": cfg.piezo_z_stage if cfg.tilt else "",
                "tilt_correction": cfg.tilt.metadata() if cfg.tilt else None,
                **cfg.extra_metadata,
            }
            if piezo_mode:
                metadata["piezo_stage"] = inner_stage
                metadata["piezo_center_um"] = inner_center
                metadata["piezo_area"] = asdict(inner_area)
            writer = HDF5PLMapWriter(
                cfg.output_path,
                x_um=output_x,
                y_um=output_y,
                sequence=sequence,
                metadata=metadata,
                magnification=inner_scale,
                spectro_start_um=inner_center,
                spectro_shape=spectro_shape,
                inner_name=inner_name,
            )
            writer.start(
                np.empty((pixel_height, pixel_width), dtype=np.float64),
                wavelengths,
                sensitivity,
            )
            done = 0
            saturated = 0
            times = MapTimes()
            started = time.perf_counter()
            sample_mover = StageMover(
                self._mmc,
                cfg.sample_stage,
                take_up_um=cfg.sample_area.take_up_um,
                approach=cfg.sample_area.approach,
            )
            inner_mover = StageMover(
                self._mmc,
                inner_stage,
                take_up_um=inner_area.take_up_um,
                approach=inner_area.approach,
                stepper=not piezo_mode,
            )
            for sy, sx, sample_px, sample_py in _scan_order(
                sample_x,
                sample_y,
                cfg.sample_area.anchor,
                one_way=cfg.sample_area.take_up_um > 0,
            ):
                if self._cancel.is_set():
                    current_status = "canceled"
                    break
                if cfg.moves_sample:
                    start_positions[sample_mover] = sample_center
                    before = time.perf_counter()
                    sample_mover.move(sample_px, sample_py)
                    times.sample_s += time.perf_counter() - before
                    times.sample_moves += 1
                for py, px, inner_px, inner_py in _scan_order(
                    inner_x,
                    inner_y,
                    inner_area.anchor,
                    one_way=inner_area.take_up_um > 0,
                ):
                    if self._cancel.is_set():
                        current_status = "canceled"
                        break
                    start_positions[inner_mover] = inner_center
                    inner_mover.move(inner_px, inner_py)
                    position_metadata: dict[str, object] = {
                        "sample_position_um": (sample_px, sample_py),
                        f"{inner_name}_position_um": (inner_px, inner_py),
                    }
                    if focus is not None:
                        position_metadata["piezo_z_um"] = focus.move(
                            plan.position((sample_px, sample_py), (inner_px, inner_py))
                        )
                    levels: list[float] = []
                    before = time.perf_counter()
                    spectrum_sum = _acquire_spectrum(
                        self._mmc, integrated_scans, levels
                    )
                    times.scan_s += time.perf_counter() - before
                    self.peak = max(self.peak, *levels)
                    saturated += max(levels) >= 1
                    event = MDAEvent(
                        index={
                            "sample_y": sy,
                            "sample_x": sx,
                            f"{inner_name}_y": py,
                            f"{inner_name}_x": px,
                        },
                        exposure=cfg.exposure_ms,
                        metadata={
                            **position_metadata,
                            "excitation_device": cfg.excitation_device,
                            "integrated_scans": integrated_scans,
                        },
                    )
                    writer.write(
                        spectrum_sum,
                        sample_index=(sy, sx),
                        spectro_index=(py, px),
                        sample_position=(sample_px, sample_py),
                        spectro_position=(inner_px, inner_py),
                        event=event,
                        background_index=(0, 0) if piezo_mode else None,
                        saturated=max(levels) >= 1,
                    )
                    done += 1
                    self.progressChanged.emit(done, total)
                if current_status == "canceled":
                    break
            times.spectra = done
            times.total_s = time.perf_counter() - started
            self.timed.emit(times)
            if saturated:
                self.warning.emit(
                    f"{saturated} of {done} spectra are saturated. Use a shorter "
                    "integration time"
                )
        except Exception as exc:
            current_status = "error"
            error = str(exc)
            self.failed.emit(error)
        finally:
            for mover, position in start_positions.items():
                mover.return_to(position)
            if focus is not None:
                focus.restore()
            if writer is not None:
                writer.close(current_status, error)
            self.statusChanged.emit(current_status)


class _PLBackgroundWorker(QThread):
    """Acquire one background spectrum per Spectro stage position.

    Only the Spectro stage moves; in piezo mode it stays where it is and a
    single background (number 0) is taken.  The excitation source is switched off
    for the scan (see `_DarkExcitation`) and restored afterwards.  Spectra are
    numbered row-major over the Spectro grid, matching `data/background_number` of
    maps in the same file.
    """

    progressChanged = Signal(int, int)
    statusChanged = Signal(str)
    failed = Signal(str)

    def __init__(self, mmc: CMMCorePlus, config: PLMapConfig) -> None:
        super().__init__()
        self._mmc = mmc
        self._config = config
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:
        writer: HDF5PLBackgroundWriter | None = None
        current_status = "complete"
        error: str | None = None
        cfg = self._config
        spectro_center: tuple[float, float] | None = None
        mover: StageMover | None = None
        dark: _DarkExcitation | None = None
        try:
            excitation_properties, excitation_power = _excitation_properties(
                self._mmc, cfg.excitation_device
            )
            power_property = _power_property(self._mmc, cfg.excitation_device)
            integrated_scans = max(1, int(cfg.integrated_scans))
            piezo_mode = cfg.uses_piezo
            points: list[tuple[int, int, float, float]]
            if piezo_mode:
                position = _optional_xy(self._mmc, cfg.spectro_stage)
                x0, y0 = position if position is not None else (math.nan, math.nan)
                points = [(0, 0, x0, y0)]
                spectro_shape = (1, 1)
            else:
                spectro_xy = cfg.inner_center_um or self._mmc.getXYPosition(
                    cfg.spectro_stage
                )
                spectro_center = (float(spectro_xy[0]), float(spectro_xy[1]))
                spectro_x, spectro_y = scan_axes(cfg.spectro_area, spectro_center)
                spectro_shape = (len(spectro_y), len(spectro_x))
                # Same moves as in a map, for the same positions
                points = list(
                    _scan_order(
                        spectro_x,
                        spectro_y,
                        cfg.spectro_area.anchor,
                        one_way=cfg.spectro_area.take_up_um > 0,
                    )
                )
            total = len(points)
            self._mmc.setExposure(cfg.exposure_ms)
            pixel_width = int(self._mmc.getImageWidth())
            pixel_height = int(self._mmc.getImageHeight())
            wavelengths = _wavelength_calibration.wavelength_axis(
                self._mmc, pixel_width
            )
            # Darken only once the settings are known to be usable.
            dark = _DarkExcitation(self._mmc, cfg.excitation_device, power_property)
            dark_state = dark.apply(excitation_power)
            metadata = {
                "kind": "pl_background",
                "sample_name": cfg.sample_name,
                "note": cfg.note,
                **_camera_metadata(self._mmc),
                "excitation_device": cfg.excitation_device,
                "excitation_power_before": excitation_power,
                "excitation_power_during": dark_state,
                "excitation_power_property": power_property,
                "excitation_device_properties": excitation_properties,
                "exposure_ms": cfg.exposure_ms,
                "integrated_scans": integrated_scans,
                "map_mode": cfg.mode,
                "spectro_stage": cfg.spectro_stage,
                "spectro_center_um": (
                    (points[0][2], points[0][3]) if piezo_mode else spectro_center
                ),
                "spectro_area": None if piezo_mode else asdict(cfg.spectro_area),
                "spectro_grid_shape": spectro_shape,
                **cfg.extra_metadata,
            }
            writer = HDF5PLBackgroundWriter(
                cfg.output_path, spectro_shape=spectro_shape, metadata=metadata
            )
            writer.start(
                np.empty((pixel_height, pixel_width), dtype=np.float64), wavelengths
            )
            done = 0
            for py, px, spectro_px, spectro_py in points:
                if self._cancel.is_set():
                    current_status = "canceled"
                    break
                if not piezo_mode:
                    if mover is None:
                        mover = StageMover(
                            self._mmc,
                            cfg.spectro_stage,
                            take_up_um=cfg.spectro_area.take_up_um,
                            approach=cfg.spectro_area.approach,
                        )
                    mover.move(spectro_px, spectro_py)
                writer.write(
                    _acquire_spectrum(self._mmc, integrated_scans),
                    spectro_index=(py, px),
                    spectro_position=(spectro_px, spectro_py),
                )
                done += 1
                self.progressChanged.emit(done, total)
        except Exception as exc:
            current_status = "error"
            error = str(exc)
            self.failed.emit(error)
        finally:
            if mover is not None and spectro_center is not None:
                mover.return_to(spectro_center)
            if dark is not None and (restore_errors := dark.restore()):
                message = "; ".join(restore_errors)
                error = f"{error}; {message}" if error else message
                current_status = "error"
                self.failed.emit(error)
            if writer is not None:
                writer.close(current_status, error)
            self.statusChanged.emit(current_status)


class _PLTiltCheckWorker(QThread):
    """Measure the tilt of the sample over the scan area of a map."""

    progressChanged = Signal(int, int)
    statusChanged = Signal(str)
    failed = Signal(str)
    checked = Signal(object)
    """Emitted with the `TiltResult` if the check succeeds."""

    def __init__(
        self,
        mmc: CMMCorePlus,
        config: PLMapConfig,
        *,
        pattern: str,
        sweep_step_um: float,
        z_range_fallback: tuple[float, float],
    ) -> None:
        super().__init__()
        self._mmc = mmc
        self._config = config
        self._pattern = pattern
        self._sweep_step = sweep_step_um
        self._z_range_fallback = z_range_fallback
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:
        mmc, cfg = self._mmc, self._config
        status = "complete"
        result: TiltResult | None = None
        # Set once the check may have moved it.
        moved: _TiltXY | None = None
        try:
            plan = _plan_scan(mmc, cfg)
            low, high, _ = piezo_z_range(mmc, cfg.piezo_z_stage, self._z_range_fallback)
            mmc.setExposure(cfg.exposure_ms)
            mover = _TiltXY(mmc, cfg, plan)
            check = _tilt_check(
                mmc,
                cfg,
                plan,
                mover,
                points=mover.points(self._pattern),
                z_range=(low, high),
                sweep_step_um=self._sweep_step,
                integrated_scans=cfg.integrated_scans,
                progress=self.progressChanged.emit,
                canceled=self._cancel.is_set,
            )
            moved = mover
            result = check.run()
        except TiltCheckCanceled:
            status = "canceled"
        except Exception as exc:
            status = "error"
            self.failed.emit(str(exc))
        finally:
            if moved is not None:
                try:
                    moved.go_back()
                except Exception as exc:
                    # A map must not start around the wrong position.
                    logger.exception("Could not return the XY stage")
                    if status != "error":
                        status = "error"
                        self.failed.emit(str(exc))
            if result is not None and status == "complete":
                self.checked.emit(result)
            self.statusChanged.emit(status)


def _exposure_limits(mmc: CMMCorePlus, longest_ms: float) -> tuple[float, float]:
    """Return the shortest and the longest integration time that may be used."""
    camera = str(mmc.getCameraDevice())
    low, high = 0.01, longest_ms
    if mmc.hasProperty(camera, "Exposure") and mmc.hasPropertyLimits(
        camera, "Exposure"
    ):
        low = max(low, float(mmc.getPropertyLowerLimit(camera, "Exposure")))
        high = min(high, float(mmc.getPropertyUpperLimit(camera, "Exposure")))
    if high < low:
        raise ValueError(
            f"The longest integration time must be at least {low:g} ms for {camera}"
        )
    return low, high


@dataclass(frozen=True)
class FoundTimes:
    """Result of a `_PLExposureWorker`."""

    times: tuple[FoundExposure, ...]
    """One per power, from the lowest to the highest."""
    brightest_um: tuple[float, float]
    """Position at which they were found."""
    light: LightState
    """Shutters during the search, so that the maps get the same light."""
    dark_correction: bool | None
    """Whether the spectrometer corrected for its dark spectrum before the search."""


class _PLExposureWorker(QThread):
    """Find the integration time that each excitation power needs.

    Parameters
    ----------
    mmc : CMMCorePlus
        The core to use.
    config : PLMapConfig
        Settings of the map. Its integration time is tried first.
    powers : Sequence[float] | None
        Excitation powers, or None for the one that is set now.
    target : float
        Wanted height of the strongest peak, as a fraction of the full scale.
    longest_ms : float
        Longest integration time to use.
    wait_s : float
        Time that the laser gets to become stable after its power was changed.
    """

    progressChanged = Signal(int, int)
    statusChanged = Signal(str)
    failed = Signal(str)
    warning = Signal(str)
    found = Signal(object)
    """Emitted with the `FoundTimes` if the search succeeds."""

    def __init__(
        self,
        mmc: CMMCorePlus,
        config: PLMapConfig,
        *,
        powers: Sequence[float] | None,
        target: float,
        longest_ms: float,
        wait_s: float,
    ) -> None:
        super().__init__()
        self._mmc = mmc
        self._config = config
        self._powers = None if powers is None else sorted(powers)
        self._target = target
        self._longest = longest_ms
        self._wait = wait_s
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:
        status = "complete"
        result: FoundTimes | None = None
        # What to do at the end to leave everything as it was, last change first.
        undo: list[Callable[[], object]] = []
        try:
            result = self._search(undo)
        except ExposureSearchCanceled:
            status = "canceled"
        except Exception as exc:
            status = "error"
            self.failed.emit(str(exc))
        finally:
            for step in reversed(undo):
                try:
                    step()
                except Exception as exc:
                    # A map must not start in the wrong state.
                    logger.exception("Could not restore the state before the search")
                    if status != "error":
                        status = "error"
                        self.failed.emit(str(exc))
            if result is not None and status == "complete":
                self.found.emit(result)
            self.statusChanged.emit(status)

    def _search(self, undo: list[Callable[[], object]]) -> FoundTimes:
        mmc, cfg, device = self._mmc, self._config, self._config.excitation_device
        plan = _plan_scan(mmc, cfg)
        limits = _exposure_limits(mmc, self._longest)
        full_scale = _full_scale(mmc)
        light = LightState.read(mmc)
        light.require(device)
        dark = _dark_correction(mmc)
        power_before = _get_power(mmc, device)
        if self._powers is not None:
            _check_powers(mmc, device, self._powers)

        if cfg.moves_sample:
            points = measuring_points(plan.sample_x, plan.sample_y)
            stage, area, center = cfg.sample_stage, cfg.sample_area, plan.sample_center
        else:
            points = measuring_points(plan.inner_x, plan.inner_y)
            stage, area, center = plan.inner_stage, plan.inner_area, plan.inner_center
        mover = StageMover(
            mmc,
            stage,
            take_up_um=area.take_up_um,
            approach=area.approach,
            stepper=cfg.moves_sample,
        )
        focus: _PiezoFocus | None = None
        if cfg.tilt is not None:
            focus = _PiezoFocus(mmc, cfg.piezo_z_stage, cfg.tilt)
            undo.append(focus.restore)

        exposure_before = float(mmc.getExposure())

        def restore_dark_correction() -> None:
            # changing the integration time may have switched it off
            if message := _restore_dark_correction(mmc, dark, device):
                self.warning.emit(f"The dark correction is off now: {message}")

        undo.append(restore_dark_correction)
        undo.append(lambda: mmc.setExposure(exposure_before))
        if self._powers is not None:
            undo.append(lambda: _set_power(mmc, device, power_before))
        undo.append(lambda: mover.move(*center))

        def move(point: tuple[float, float]) -> None:
            mover.move(*point)
            if focus is not None:
                focus.move(point)

        def set_power(power: float) -> None:
            _set_power(mmc, device, power)
            if self._cancel.wait(self._wait):
                raise ExposureSearchCanceled
            if message := _output_problem(mmc, device, power):
                self.warning.emit(message)

        exposure = -1.0

        def measure(exposure_ms: float) -> SpectrumLevel:
            nonlocal exposure
            if exposure_ms != exposure:
                mmc.setExposure(exposure_ms)
                exposure = exposure_ms
            before = time.perf_counter()
            mmc.snapImage()
            frame = np.asarray(mmc.getImage())
            seconds = time.perf_counter() - before
            return SpectrumLevel(peak_level(frame, full_scale), seconds)

        search = ExposureSearch(
            move=move,
            set_power=set_power,
            measure=measure,
            points=points,
            powers=[None] if self._powers is None else self._powers,
            start_ms=cfg.exposure_ms,
            limits_ms=limits,
            target=self._target,
            progress=self.progressChanged.emit,
            canceled=self._cancel.is_set,
        )
        times = search.run()
        return FoundTimes(tuple(times), search.brightest, light, dark)


# Time limit for device moves while a queue runs.  The default of 5 s is too short for
# long moves of a stage, or to turn the objectives.
QUEUE_TIMEOUT_MS = 60_000


class _QueueCanceled(Exception):
    """The queue was canceled."""


class _PLQueueWorker(QThread):
    """Record the maps of one or more setups, without anybody watching.

    If a map fails, the next one is still recorded.  Only if a setup can't be reached
    the queue stops, as the objective could be anywhere then.  The excitation is
    switched off at the end in any case.

    Parameters
    ----------
    mmc : CMMCorePlus
        The core to use.
    setups : Sequence[MapSetup]
        What to record.
    retract_um : float | None
        How far to lower Focus Z before the objective is changed (see `go_to_setup`).
        None to record the only setup where the stages are now.
    done : Collection[tuple[int, int]]
        The (setup, step) of maps to leave out.
    """

    progressChanged = Signal(int, int)
    """Progress of the current task."""
    taskStarted = Signal(object)
    """Emitted with a `Task` when it starts."""
    mapChanged = Signal(int, int, object)
    """Emitted with the setup, the step, and the `MapOutcome` so far."""
    timed = Signal(object)
    """Emitted with the `MapTimes` of every map."""
    statusChanged = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        mmc: CMMCorePlus,
        setups: Sequence[MapSetup],
        *,
        retract_um: float | None,
        done: Collection[tuple[int, int]] = (),
    ) -> None:
        super().__init__()
        if retract_um is None and len(setups) != 1:
            raise ValueError("Set how far to lower Focus Z to change the objective")
        self._mmc = mmc
        self._setups = list(setups)
        self._retract = retract_um
        self._done = set(done)
        self.tasks = queue_tasks(setups, done=self._done, move=retract_um is not None)
        """Everything there is to do, in order."""
        self._cancel = threading.Event()
        self._current: _PLMapWorker | _PLBackgroundWorker | None = None
        self._started_at = datetime.now().astimezone().isoformat(timespec="seconds")

    def cancel(self) -> None:
        self._cancel.set()
        if (current := self._current) is not None:
            current.cancel()

    def run(self) -> None:
        mmc = self._mmc
        status = "complete"
        errors: list[str] = []
        timeout_ms = int(mmc.getTimeoutMs())
        powers: dict[str, float] = {}  # of each laser, before the queue
        try:
            mmc.setTimeoutMs(max(timeout_ms, QUEUE_TIMEOUT_MS))
            for setup in self._setups:
                laser = setup.config.excitation_device
                powers[laser] = _get_power(mmc, laser)
            self._record_all()
        except _QueueCanceled:
            status = "canceled"
        except Exception as exc:
            logger.exception("The queue stopped")
            errors.append(str(exc))
        finally:
            errors += self._switch_light_off()
            for laser, power in powers.items():
                if mmc.getDeviceType(laser) != DeviceType.Shutter:
                    continue  # the lowest power is what keeps it off
                try:
                    _set_power(mmc, laser, power)
                except Exception as exc:
                    logger.exception("Could not set the power of %r back", laser)
                    errors.append(str(exc))
            mmc.setTimeoutMs(timeout_ms)
            if errors:
                status = "error"
                self.failed.emit("; ".join(errors))
            self.statusChanged.emit(status)

    def _record_all(self) -> None:
        focus_z: float | None = None  # where the current objective is in focus
        for number, setup in enumerate(self._setups):
            steps = [
                step
                for step in range(len(setup.steps))
                if (number, step) not in self._done
            ]
            if not steps:
                continue
            if self._retract is not None:
                self._start(Task(number, -1, "setup"))
                self._switch_light_off()
                self._go_to(setup, self._retract, focus_z)
                focus_z = setup.positions.focus_z
            tilt = setup.config.tilt
            for step in steps:
                tilt = self._record(number, step, tilt)

    def _switch_light_off(self) -> list[str]:
        """Switch all light off that is used for the maps. Return what failed."""
        devices = dict.fromkeys(
            device
            for setup in self._setups
            for device in (setup.config.excitation_device, *sorted(setup.light.on()))
        )
        errors: list[str] = []
        for device in devices:
            try:
                _switch_excitation_off(self._mmc, device)
            except Exception as exc:
                logger.exception("Could not switch %r off", device)
                errors.append(f"Could not switch {device} off: {exc}")
        return errors

    def _go_to(self, setup: MapSetup, retract_um: float, focus_z: float | None) -> None:
        try:
            go_to_setup(
                self._mmc,
                setup,
                retract_um=retract_um,
                from_focus_z=focus_z,
                canceled=self._cancel.is_set,
            )
        except SetupCanceled:
            raise _QueueCanceled from None
        except Exception as exc:
            raise RuntimeError(
                f"The queue stopped because {setup.name} could not be set up: {exc}. "
                "Check the objective and Focus Z before you go on"
            ) from exc

    def _start(self, task: Task) -> None:
        if self._cancel.is_set():
            raise _QueueCanceled
        self.taskStarted.emit(task)

    def _wait(self, seconds: float) -> None:
        if self._cancel.wait(seconds):
            raise _QueueCanceled

    def _record(
        self, number: int, index: int, tilt: TiltResult | None
    ) -> TiltResult | None:
        """Record one map. Return the tilt of the sample, as it was refocused."""
        setup, step = self._setups[number], self._setups[number].steps[index]
        notes: list[str] = []

        def report(status: str, *more: str) -> None:
            text = ". ".join([*more, *notes])
            self.mapChanged.emit(number, index, MapOutcome(status, text))  # type: ignore[arg-type]

        report("running")
        try:
            self._start(Task(number, index, "focus"))
            self._light(setup, step, notes)
            if tilt is not None:
                tilt = self._refocus(setup, step, tilt, notes)

            config = self._map_config(number, index, tilt)
            self._start(Task(number, index, "background"))
            self._mmc.setExposure(step.exposure_ms)
            if message := _restore_dark_correction(
                self._mmc, setup.dark_correction, config.excitation_device
            ):
                notes.append(f"No dark correction: {message}")
            background = _PLBackgroundWorker(self._mmc, config)
            if error := self._run(background, notes):
                notes.append(f"No background: {error}")
            # the excitation was off for the background
            self._light(setup, step, notes)

            self._start(Task(number, index, "map"))
            worker = _PLMapWorker(self._mmc, config)
            error = self._run(worker, notes)
        except _QueueCanceled:
            report("canceled")
            raise
        except Exception as exc:
            logger.exception("Map %s of setup %s failed", index + 1, number + 1)
            report("error", str(exc))
            return tilt
        if error:
            report("error", error)
        else:
            report("complete", f"Strongest peak at {worker.peak:.0%}")
        return tilt

    def _light(self, setup: MapSetup, step: PowerStep, notes: list[str]) -> None:
        """Light the sample with the power of a map, and wait until it is stable."""
        device = setup.config.excitation_device
        # the power first: the laser may be off, with a much higher power set
        _set_power(self._mmc, device, step.power)
        setup.light.apply(self._mmc)
        self._wait(setup.wait_s)
        if (message := _output_problem(self._mmc, device, step.power)) and (
            message not in notes
        ):
            notes.append(message)

    def _refocus(
        self, setup: MapSetup, step: PowerStep, tilt: TiltResult, notes: list[str]
    ) -> TiltResult:
        """Find the focus again at the center of the map."""
        mmc, config = self._mmc, self._map_config_base(setup)
        plan = _plan_scan(mmc, config)
        low, _ = _exposure_limits(mmc, step.exposure_ms)
        mmc.setExposure(max(low, step.focus_exposure_ms))
        check = _tilt_check(
            mmc,
            config,
            plan,
            _TiltXY(mmc, config, plan),
            points=[plan.sample_center],
            z_range=tilt.piezo_z_range_um,
            sweep_step_um=setup.sweep_step_um,
            integrated_scans=1,
            progress=self.progressChanged.emit,
            canceled=self._cancel.is_set,
        )
        try:
            return check.refocus(tilt)
        except TiltCheckCanceled:
            raise _QueueCanceled from None
        except ValueError as exc:
            logger.warning("Could not refocus: %s", exc)
            notes.append("The focus was not found, so the last one was kept")
            return tilt

    @staticmethod
    def _map_config_base(setup: MapSetup) -> PLMapConfig:
        """Return the settings of a setup, with the positions where it was made."""
        positions = setup.positions
        inner = positions.piezo_xy if setup.config.uses_piezo else positions.spectro_xy
        return replace(
            setup.config,
            sample_center_um=positions.sample_xy,
            inner_center_um=inner,
        )

    def _map_config(
        self, number: int, index: int, tilt: TiltResult | None
    ) -> PLMapConfig:
        """Return the settings of one map."""
        setup, step = self._setups[number], self._setups[number].steps[index]
        maps = [(n, i) for n, s in enumerate(self._setups) for i in range(len(s.steps))]
        return replace(
            self._map_config_base(setup),
            exposure_ms=step.exposure_ms,
            tilt=tilt,
            extra_metadata={
                "queue": {
                    "started": self._started_at,
                    "map": maps.index((number, index)) + 1,
                    "maps": len(maps),
                    "excitation_powers": [s.power for s in setup.steps],
                    "expected_peak_level": step.level,
                }
            },
        )

    def _run(self, worker: _PLMapWorker | _PLBackgroundWorker, notes: list[str]) -> str:
        """Run a worker in this thread. Return an error message, or ""."""
        direct = Qt.ConnectionType.DirectConnection
        errors: list[str] = []
        statuses: list[str] = []
        worker.progressChanged.connect(self.progressChanged.emit, direct)
        worker.failed.connect(errors.append, direct)
        worker.statusChanged.connect(statuses.append, direct)
        if isinstance(worker, _PLMapWorker):
            worker.warning.connect(notes.append, direct)
            worker.timed.connect(self.timed.emit, direct)
        self._current = worker
        if self._cancel.is_set():
            worker.cancel()
        try:
            worker.run()
        finally:
            self._current = None
        if statuses[-1:] == ["canceled"]:
            raise _QueueCanceled
        return "; ".join(errors) or (
            "" if statuses == ["complete"] else "Unknown error"
        )


# How often the time that is left, or the time at which a map would end, is updated.
_CLOCK_RUNNING_MS = 1000
_CLOCK_IDLE_MS = 30_000
TILT_REUSE_S = 300
"""A tilt check is used again without asking for this long."""

PARAMETERS_FORMAT = "pymmcore-gui/pl-map-parameters"
PARAMETERS_VERSION = 1
_ANCHORS: tuple[str, ...] = get_args(Anchor)
_MODES: tuple[str, ...] = get_args(MapMode)
_SCAN_KEYS = ("sample_scan", "spectro_scan", "piezo_scan")
_TEXT_KEYS = (
    "excitation_device",
    "sample_name",
    "note",
    "output_path",
    "sweep_powers",
)


def _positive_number(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{where} must be a number, not {value!r}")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{where} must be greater than zero, not {value!r}")
    return float(value)


def _nonnegative_number(value: object, where: str) -> float:
    if isinstance(value, int | float) and not isinstance(value, bool) and value == 0:
        return 0.0
    return _positive_number(value, where)


def _text(value: object, where: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{where} must be text, not {value!r}")
    return value


def parse_parameters(data: object) -> dict[str, Any]:
    """Validate PL map widget parameters and return the recognised ones.

    Every key is optional, so a file may hold only part of the parameters; unknown
    keys are ignored.  Raise ValueError if a recognised value is invalid or the
    data is not PL map parameters.
    """
    if not isinstance(data, dict):
        raise ValueError("PL map parameters must be a JSON object")
    fmt = data.get("format", PARAMETERS_FORMAT)
    if fmt != PARAMETERS_FORMAT:
        raise ValueError(f"Not a PL map parameters file (format {fmt!r})")
    version = data.get("version", PARAMETERS_VERSION)
    if not isinstance(version, int) or version > PARAMETERS_VERSION:
        raise ValueError(
            f"PL map parameters version {version!r} is not supported "
            f"(supported up to {PARAMETERS_VERSION})"
        )
    result: dict[str, Any] = {}
    if "mode" in data:
        if data["mode"] not in _MODES:
            raise ValueError(f"Unknown map mode {data['mode']!r}")
        result["mode"] = data["mode"]
    for key in _SCAN_KEYS:
        if key not in data:
            continue
        scan = data[key]
        if not isinstance(scan, dict):
            raise ValueError(f"{key} must be a JSON object")
        # "stage" (from older versions) is ignored: the config file sets the stages
        parsed: dict[str, Any] = {}
        for name in ("width_um", "height_um", "step_um"):
            if name in scan:
                parsed[name] = _positive_number(scan[name], f"{key}.{name}")
        if "take_up_um" in scan:
            parsed["take_up_um"] = _nonnegative_number(
                scan["take_up_um"], f"{key}.take_up_um"
            )
        if "anchor" in scan:
            if scan["anchor"] not in _ANCHORS:
                raise ValueError(f"{key}.anchor must be one of {list(_ANCHORS)}")
            parsed["anchor"] = scan["anchor"]
        result[key] = parsed
    if "exposure_ms" in data:
        result["exposure_ms"] = _positive_number(data["exposure_ms"], "exposure_ms")
    if "integrated_scans" in data:
        scans = data["integrated_scans"]
        if isinstance(scans, bool) or not isinstance(scans, int) or scans < 1:
            raise ValueError(f"integrated_scans must be an integer >= 1, not {scans!r}")
        result["integrated_scans"] = scans
    for key in ("tilt_correction", "power_sweep"):
        if key in data:
            if not isinstance(data[key], bool):
                raise ValueError(f"{key} must be true or false")
            result[key] = data[key]
    for key in ("focus_sweep_step_um", "longest_exposure_ms"):
        if key in data:
            result[key] = _positive_number(data[key], key)
    if "power_wait_s" in data:
        result["power_wait_s"] = _nonnegative_number(
            data["power_wait_s"], "power_wait_s"
        )
    if "target_level_percent" in data:
        level = _positive_number(data["target_level_percent"], "target_level_percent")
        if not 10 <= level <= 90:
            raise ValueError("target_level_percent must be between 10 and 90")
        result["target_level_percent"] = round(level)
    for key in _TEXT_KEYS:
        if key in data:
            result[key] = _text(data[key], key)
    if not result:
        raise ValueError("No PL map parameters found")
    return result


def read_parameters_file(path: str | Path) -> dict[str, Any]:
    """Read and validate a PL map parameters JSON file."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not a valid JSON file: {exc}") from exc
    return parse_parameters(data)


def write_parameters_file(path: str | Path, parameters: Mapping[str, Any]) -> None:
    """Write PL map parameters to a JSON file."""
    Path(path).write_text(json.dumps(dict(parameters), indent=2), encoding="utf-8")


class _StageScanGroup(QGroupBox):
    changed = Signal()
    """Emitted when the user (or `set_parameters`) changes a scan parameter."""

    def __init__(
        self,
        title: str,
        parent: QWidget | None = None,
        *,
        width_um: float = 10.0,
        height_um: float = 10.0,
        step_um: float = 1.0,
        take_up_um: float | None = None,
    ) -> None:
        super().__init__(title, parent)
        self.stage = QLabel(self)
        self.stage_name = ""
        self.width = self._spin(width_um)
        self.height = self._spin(height_um)
        self.step = self._spin(step_um)
        # typed access to the spins (`width`/`height` shadow QWidget methods)
        self._spins: dict[str, QDoubleSpinBox] = {
            "width_um": self.width,
            "height_um": self.height,
            "step_um": self.step,
        }
        self.anchor = QComboBox(self)
        self.anchor.addItems(
            ["Center", "Lower left", "Lower right", "Upper left", "Upper right"]
        )
        layout = QFormLayout(self)
        layout.addRow("XY stage", self.stage)
        layout.addRow("Width (µm)", self.width)
        layout.addRow("Height (µm)", self.height)
        layout.addRow("Step (µm)", self.step)
        # Backlash take-up, for stepper stages only
        self.take_up: QDoubleSpinBox | None = None
        if take_up_um is not None:
            self.take_up = QDoubleSpinBox(self)
            self.take_up.setRange(0.0, 1000.0)
            self.take_up.setDecimals(1)
            self.take_up.setValue(take_up_um)
            self.take_up.setSpecialValueText("Off")
            self.take_up.setToolTip(
                "The stage goes this far past a position whenever it would change "
                "direction, so that it always arrives from the same side and "
                "backlash does not shift rows against each other.\nRows are then "
                "all scanned in the same direction. Use more than the backlash of "
                "the stage. 0 turns this off."
            )
            self._spins["take_up_um"] = self.take_up
            layout.addRow("Backlash take-up (µm)", self.take_up)
        layout.addRow("Position anchor", self.anchor)
        for spin in self._spins.values():
            spin.valueChanged.connect(self.changed)
        self.anchor.currentIndexChanged.connect(self.changed)

    def set_stage(self, name: str, problem: str = "") -> None:
        """Show the stage in use, or why there is none."""
        self.stage_name = name
        self.stage.setText(name or "Not set")
        self.stage.setToolTip(problem)

    def parameters(self) -> dict[str, Any]:
        return {
            **{key: spin.value() for key, spin in self._spins.items()},
            "anchor": self.anchor.currentText(),
        }

    def set_parameters(self, parameters: Mapping[str, Any]) -> None:
        """Apply parameters validated by `parse_parameters`; missing keys are kept."""
        for key, spin in self._spins.items():
            if key in parameters:
                spin.setValue(parameters[key])
        if "anchor" in parameters:
            self.anchor.setCurrentText(parameters["anchor"])
        self.changed.emit()

    @staticmethod
    def _spin(value: float) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(0.001, 1_000_000.0)
        spin.setDecimals(3)
        spin.setSingleStep(1.0)
        spin.setValue(value)
        return spin

    def scan_area(self) -> ScanArea:
        return ScanArea(
            self.width.value(),
            self.height.value(),
            self.step.value(),
            self.anchor.currentText(),  # type: ignore[arg-type]
            take_up_um=0.0 if self.take_up is None else self.take_up.value(),
        )


class _TiltGroup(QGroupBox):
    """Settings and result of the tilt correction."""

    changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Tilt correction", parent)
        self.enabled = QCheckBox("Correct sample tilt during mapping", self)
        self.enabled.setToolTip(
            "Keep the sample in focus with the piezo Z stage. The tilt is checked "
            "before the map if that was not done yet for this scan area."
        )
        self.sweep_step = QDoubleSpinBox(self)
        self.sweep_step.setRange(0.001, 1000.0)
        self.sweep_step.setDecimals(3)
        self.sweep_step.setValue(1.0)
        self.sweep_step.setToolTip(
            "Step of the piezo Z sweeps that look for the highest signal. Use no "
            "more than the depth of focus."
        )
        self.stages = QLabel(self)
        self.pattern = QLabel(self)
        self.pattern.setToolTip("Can be changed in the Settings")
        self.z_range = QLabel(self)
        self.check_button = QPushButton("Check tilt", self)
        self.result = QLabel("Not checked", self)
        for label in (self.stages, self.result):
            label.setWordWrap(True)
        layout = QFormLayout(self)
        layout.addRow(self.enabled)
        layout.addRow("Focus sweep step (µm)", self.sweep_step)
        layout.addRow("Z stages", self.stages)
        layout.addRow("Piezo Z range", self.z_range)
        layout.addRow("Leveling points", self.pattern)
        layout.addRow(self.check_button, self.result)
        self.enabled.toggled.connect(self.changed)
        self.sweep_step.valueChanged.connect(self.changed)

    def set_checking(self, checking: bool) -> None:
        """Show whether a tilt check is running: then the button stops it."""
        self.check_button.setText("Stop tilt check" if checking else "Check tilt")
        self.check_button.setToolTip(
            "Stop the tilt check and move the stages back to where they were"
            if checking
            else ""
        )
        for widget in (self.enabled, self.sweep_step):
            widget.setEnabled(not checking)


@dataclass(frozen=True)
class _Conditions:
    """What the integration times depend on."""

    light: tuple[object, ...]
    """Objective, excitation device and spectrometer."""
    scan: tuple[object, ...]
    """Where to look for the brightest position, and which times are wanted."""
    others: frozenset[str] | None = None
    """Other light sources that are on. None if that was not read."""
    positions: StagePositions | None = None
    """None if they were not read."""

    def fit(self, now: _Conditions) -> bool:
        """Return whether a time that was found under these conditions fits now."""
        return (
            self.light == now.light
            and self.scan == now.scan
            and (None in (self.others, now.others) or self.others == now.others)
            and (
                self.positions is None
                or now.positions is None
                or self.positions.near(now.positions)
            )
        )


@dataclass(frozen=True)
class _KnownTime:
    """Integration time of one excitation power."""

    step: PowerStep
    conditions: _Conditions
    by_hand: bool = False
    """Whether the user typed it. It is used until the objective or laser changes."""


class _SweepGroup(QGroupBox):
    """Excitation powers of a sweep, and settings to find the integration times."""

    changed = Signal()
    """Emitted when a setting changes."""
    timeTyped = Signal(float, float)
    """Emitted with a power and the time in ms typed for it, or 0 if it is no time."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Power sweep and automatic integration time", parent)
        self.times: dict[float, _KnownTime] = {}
        """The last integration time that was found or typed for each power."""
        self.found_text = ""
        """Where the integration times were found, to show it."""
        self.enabled = QCheckBox("Record one map per excitation power", self)
        self.enabled.setToolTip(
            "The maps are recorded one after the other, from the lowest to the "
            "highest power, each with its own background.\nThe integration time of "
            "every power is found before the first map starts."
        )
        self.powers = QLineEdit(self)
        self.powers.setPlaceholderText("0.1, 0.5, 1, 5")
        self.powers.setToolTip(
            "Values for the PowerSetpoint of the excitation device (mW for Coherent "
            "lasers)"
        )
        self.wait = QDoubleSpinBox(self)
        self.wait.setRange(0.0, 3600.0)
        self.wait.setDecimals(1)
        self.wait.setValue(10.0)
        self.wait.setToolTip(
            "Time that the laser gets to become stable after its power was changed, "
            "or after it was switched on"
        )
        self.target = QSpinBox(self)
        self.target.setRange(10, 90)
        self.target.setValue(60)
        self.target.setToolTip(
            "How high the strongest peak should be, compared with the highest value "
            "that the spectrometer can measure"
        )
        self.longest = QDoubleSpinBox(self)
        self.longest.setRange(0.01, 1_000_000.0)
        self.longest.setDecimals(2)
        self.longest.setValue(10_000.0)
        self.longest.setToolTip(
            "Used where the signal is too weak to reach the target level"
        )
        self.table = QTableWidget(0, 3, self)
        self.table.setHorizontalHeaderLabels(
            ["Power (mW)", "Integration time (ms)", "Strongest peak"]
        )
        self.table.setToolTip(
            "Integration times are found when they are needed. You can also type them."
        )
        # (an empty header counts as False)
        if (header := self.table.verticalHeader()) is not None:
            header.hide()
        if (header := self.table.horizontalHeader()) is not None:
            header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setMinimumHeight(self.table.fontMetrics().lineSpacing() * 10)
        self.find_button = QPushButton("Find integration time", self)
        self.find_button.setToolTip(
            "Compare the corners, edges and center of the scan area, and find the "
            "integration time that reaches the target level at the brightest one"
        )
        self.result = QLabel(self)
        self.result.setWordWrap(True)

        layout = QFormLayout(self)
        layout.addRow(self.enabled)
        layout.addRow("Excitation powers (mW)", self.powers)
        layout.addRow("Wait after a power change (s)", self.wait)
        layout.addRow("Target level (%)", self.target)
        layout.addRow("Longest integration time (ms)", self.longest)
        layout.addRow(self.table)
        layout.addRow(self.find_button, self.result)
        self.enabled.toggled.connect(self._on_toggled)
        self.enabled.toggled.connect(self.changed)
        self.powers.textChanged.connect(self.changed)
        self.wait.valueChanged.connect(self.changed)
        self.target.valueChanged.connect(self.changed)
        self.longest.valueChanged.connect(self.changed)
        self.table.itemChanged.connect(self._on_item_changed)
        self._on_toggled(False)

    def power_list(self) -> list[float]:
        """Return the powers, lowest first. Raise ValueError if there are none."""
        if powers := parse_powers(self.powers.text()):
            return powers
        raise ValueError(
            "Type the excitation powers of the sweep, for example 0.1, 0.5, 1, 5"
        )

    def known(self, now: _Conditions) -> dict[float, PowerStep]:
        """Return the integration times that can be used now, for each power."""
        return {
            power: time.step
            for power, time in self.times.items()
            if (
                time.conditions.light == now.light
                if time.by_hand
                else time.conditions.fit(now)
            )
        }

    def forget_found(self) -> None:
        """Forget all integration times that were not typed by hand."""
        self.times = {p: time for p, time in self.times.items() if time.by_hand}
        self.found_text = ""

    def show_times(self, known: Mapping[float, PowerStep]) -> None:
        """Show the powers, and the integration times that can be used now."""
        text = self.found_text
        powers: list[float] = []
        if self.enabled.isChecked():
            try:
                powers = self.power_list()
            except ValueError as exc:
                text = str(exc)
        self.result.setText(text)
        blocker = QSignalBlocker(self.table)
        self.table.setRowCount(len(powers))
        for row, power in enumerate(powers):
            step = known.get(power)
            texts = [f"{power:g}", "", ""]
            if step is not None:
                level = "by hand" if step.level is None else f"{step.level:.0%}"
                texts[1:] = [f"{step.exposure_ms:g}", level]
            for column, cell in enumerate(texts):
                item = self.table.item(row, column)
                if item is None:
                    item = QTableWidgetItem()
                    if column != 1:
                        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    self.table.setItem(row, column, item)
                item.setText(cell)
        blocker.unblock()

    def _on_toggled(self, enabled: bool) -> None:
        self.powers.setEnabled(enabled)
        self.table.setVisible(enabled)
        self.find_button.setText(f"Find integration time{'s' if enabled else ''}")

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        power = self.power_list()[item.row()]
        try:
            exposure = float(item.text().replace(",", "."))
        except ValueError:
            exposure = 0.0
        self.timeTyped.emit(power, exposure if math.isfinite(exposure) else 0.0)


class _Section(QWidget):
    """A group box that collapses to its title line when that line is clicked."""

    toggled = Signal(bool)
    """Emitted with whether the section is expanded, when the user changes that."""

    def __init__(
        self,
        group: QGroupBox,
        key: str,
        parent: QWidget | None = None,
        *,
        off_when_collapsed: bool = False,
    ) -> None:
        super().__init__(parent)
        self.key = key
        """Name of the section in `Settings.pl_map_collapsed`."""
        self.group = group
        self._title = group.title()
        self._off_when_collapsed = off_when_collapsed
        group.setTitle("")  # the header shows it
        # (not checkable: a checked button would look pressed)
        self.header = QToolButton(self)
        self.header.setAutoRaise(True)
        self.header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        font = self.header.font()
        font.setBold(True)
        self.header.setFont(font)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.header)
        layout.addWidget(group)
        self._expanded = True
        self.set_expanded(True)
        self.header.clicked.connect(self._on_clicked)

    def expanded(self) -> bool:
        """Return whether the group box is shown, rather than only its title."""
        return self._expanded

    def set_expanded(self, expanded: bool) -> None:
        """Expand or collapse the section, without emitting `toggled`."""
        self._expanded = expanded
        self.group.setVisible(expanded)
        self.header.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
        )
        off = self._off_when_collapsed and not expanded
        self.header.setText(f"{self._title} (off)" if off else self._title)
        tip = "Click to collapse" if expanded else "Click to show"
        if self._off_when_collapsed:
            tip += ". Not used while collapsed."
        self.header.setToolTip(tip)

    def _on_clicked(self) -> None:
        self.set_expanded(not self._expanded)
        self.toggled.emit(self._expanded)


_Worker = (
    _PLMapWorker
    | _PLBackgroundWorker
    | _PLTiltCheckWorker
    | _PLExposureWorker
    | _PLQueueWorker
)


class PLMappingWidget(QWidget):
    """Configure and run nested Sample/Spectro photoluminescence mapping.

    With a power sweep, one map is recorded for every excitation power. Such sweeps can
    also be put in a queue, to record them with several objectives in one go.
    """

    def __init__(
        self,
        *,
        parent: QWidget | None = None,
        mmcore: CMMCorePlus | None = None,
    ) -> None:
        super().__init__(parent)
        self._mmc = mmcore or CMMCorePlus.instance()
        self._worker: _Worker | None = None
        # Last tilt check, what it was made for (see `_tilt_key`) and when
        # (`time.monotonic`).
        self._tilt: tuple[tuple[object, ...], TiltResult, float] | None = None
        self._tilt_key_pending: tuple[object, ...] = ()
        # XY stages that must stay put for the last tilt check to apply.
        self._tilt_xy: dict[str, tuple[float, float]] = {}
        self._tilt_xy_pending: dict[str, tuple[float, float]] = {}
        # Light with which integration times were found, and the conditions then.
        self._light: tuple[_Conditions, LightState] | None = None
        self._conditions_pending: _Conditions | None = None
        # What to do once the running worker is complete.
        self._next: Callable[[], None] | None = None
        self._acquiring = False
        self._task = "Mapping"
        self._warnings: list[str] = []
        # What is recorded now, and how long that takes.
        self._results: list[SetupResults] = []
        self._part: Task | None = None
        self._single: tuple[MapSize, float] | None = None
        self._left: TimeLeft | None = None
        # How long the measurement takes that is to follow the next tilt check.
        self._following_s: float | None = None
        self._timing = Timing(Settings.instance().pl_map_timing)
        self._watched_window: QWidget | None = None
        self._restoring = True  # until the widget is complete
        self.mode = QComboBox(self)
        self.mode.addItem("Sample + Spectro", "spectro")
        self.mode.addItem("Sample + Piezo (high accuracy)", "piezo")
        self.mode.addItem("Piezo only", "piezo_only")
        self.mode.setToolTip(
            "Sample + Spectro: XY stage grid with a Spectro stage grid at each "
            "position.\nSample + Piezo: XY stage coarse grid with a piezo XY "
            "fine grid at each position; the Spectro stage stays still.\n"
            "Piezo only: a single piezo XY grid; the Sample and Spectro stages "
            "stay still."
        )
        self.sample_group = _StageScanGroup("Sample scan", self, take_up_um=20.0)
        self.spectro_group = _StageScanGroup("Spectro scan", self, take_up_um=20.0)
        self.piezo_group = _StageScanGroup(
            "Piezo scan", self, width_um=1.0, height_um=1.0, step_um=0.1
        )
        self.tilt_group = _TiltGroup(self)
        self.sweep_group = _SweepGroup(self)
        self.queue_group = QueueGroup(self)
        self.queue_group.set_timing(self._timing)
        # Sections that can be collapsed to their title line. A collapsed tilt
        # correction or power sweep is not used; its settings are kept.
        self.tilt_section = _Section(
            self.tilt_group, "tilt", self, off_when_collapsed=True
        )
        self.sweep_section = _Section(
            self.sweep_group, "sweep", self, off_when_collapsed=True
        )
        self.queue_section = _Section(self.queue_group, "queue", self)
        self._sections = (self.tilt_section, self.sweep_section, self.queue_section)
        collapsed = Settings.instance().pl_map_collapsed
        for section in self._sections:
            section.set_expanded(section.key not in collapsed)
            section.toggled.connect(self._on_section_toggled)
        self.excitation = QComboBox(self)
        self.sample_name = QLineEdit(self)
        self.sample_name.setPlaceholderText("P2137")
        self.exposure = QDoubleSpinBox(self)
        self.exposure.setRange(0.001, 1_000_000.0)
        self.exposure.setDecimals(2)
        self.exposure.setValue(float(self._mmc.getExposure()))
        self.exposure.setSuffix(" ms")
        self.exposure.setToolTip(
            "Used for single maps, for backgrounds and for tilt checks. In a power "
            "sweep every power has its own."
        )
        self.integrated_scans = QSpinBox(self)
        self.integrated_scans.setRange(1, 100_000)
        self.integrated_scans.setValue(
            max(1, int(Settings.instance().accumulation_number))
        )
        self.integrated_scans.setToolTip(
            "Number of spectra summed at every map position"
        )
        self.note = QPlainTextEdit(self)
        self.note.setPlaceholderText("Free-text note saved with the map")
        self.note.setTabChangesFocus(True)
        self.note.setFixedHeight(self.note.fontMetrics().lineSpacing() * 4 + 12)
        self.path = QLineEdit(self)
        self.browse_button = QPushButton("Browse…", self)
        self.start_button = QPushButton("Start mapping", self)
        self.background_button = QPushButton("Get background", self)
        self.cancel_button = QPushButton("Cancel", self)
        self.cancel_button.setEnabled(False)
        self.import_button = QPushButton("Import parameters…", self)
        self.import_button.setToolTip("Load scan parameters from a JSON file")
        self.export_button = QPushButton("Export parameters…", self)
        self.export_button.setToolTip(
            "Save the current scan parameters to a JSON file.\nSet such a file in "
            "Settings > Default PL map parameters to load it on every startup."
        )
        self.time_label = QLabel(self)
        self.time_label.setWordWrap(True)
        self.progress = QProgressBar(self)
        self.status = QLabel("Ready", self)
        self.status.setWordWrap(True)

        output_row = QHBoxLayout()
        output_row.addWidget(self.path)
        output_row.addWidget(self.browse_button)
        form = QFormLayout()
        form.addRow("Sample name", self.sample_name)
        form.addRow("Integration time", self.exposure)
        form.addRow("Scans to integrate", self.integrated_scans)
        form.addRow("Excitation device", self.excitation)
        form.addRow("Note", self.note)
        form.addRow("HDF5 output", output_row)
        buttons = QHBoxLayout()
        buttons.addWidget(self.start_button)
        buttons.addWidget(self.background_button)
        buttons.addWidget(self.cancel_button)
        mode_row = QFormLayout()
        mode_row.addRow("Map mode", self.mode)
        parameter_buttons = QHBoxLayout()
        parameter_buttons.addWidget(self.import_button)
        parameter_buttons.addWidget(self.export_button)
        layout = QVBoxLayout(self)
        layout.addLayout(parameter_buttons)
        layout.addLayout(mode_row)
        layout.addWidget(self.sample_group)
        layout.addWidget(self.spectro_group)
        layout.addWidget(self.piezo_group)
        layout.addWidget(self.tilt_section)
        layout.addWidget(self.sweep_section)
        layout.addLayout(form)
        layout.addLayout(buttons)
        layout.addWidget(self.time_label)
        layout.addWidget(self.progress)
        layout.addWidget(self.status)
        layout.addWidget(self.queue_section)
        # Room to spare goes to the queue table, or (when the queue is collapsed) is
        # left empty at the bottom, rather than spread between the rows.
        self._layout = layout
        self._tail = QSpacerItem(
            0, 0, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding
        )
        layout.addItem(self._tail)
        self._fit_layout()

        self.browse_button.clicked.connect(self._choose_path)
        self.start_button.clicked.connect(self.start_mapping)
        self.background_button.clicked.connect(self.get_background)
        self.tilt_group.check_button.clicked.connect(self._on_check_button)
        self.sweep_group.find_button.clicked.connect(lambda: self.find_times())
        self.sweep_group.timeTyped.connect(self._on_time_typed)
        self.queue_group.add_button.clicked.connect(lambda: self.add_to_queue())
        self.queue_group.start_button.clicked.connect(lambda: self.start_queue())
        self.cancel_button.clicked.connect(self.cancel_mapping)
        self.import_button.clicked.connect(lambda: self.import_parameters())
        self.export_button.clicked.connect(lambda: self.export_parameters())
        self.mode.currentIndexChanged.connect(self._on_mode_changed)
        self._on_mode_changed()
        # Excitation device to select once it is loaded.
        self._preferred_excitation = ""
        self.excitation.activated.connect(self._on_excitation_chosen)
        self._mmc.events.systemConfigurationLoaded.connect(self._on_config_loaded)
        self._mmc.events.configSet.connect(self._on_preset_selected)
        if isinstance(self._mmc, GuardedCore):
            self._mmc.guard_signals.homed.connect(self._on_homed)
        settings_events().changed.connect(self._on_settings_changed)
        self.refresh_devices()

        # Parameters persist between sessions: the settings are updated on every
        # change and written to disk shortly after the last one.
        self._flush_timer = QTimer(self)
        self._flush_timer.setSingleShot(True)
        self._flush_timer.setInterval(500)
        self._flush_timer.timeout.connect(lambda: Settings.instance().flush())
        try:
            self._load_startup_parameters()
        finally:
            self._restoring = False
        for changed in (
            self.mode.currentIndexChanged,
            self.sample_group.changed,
            self.spectro_group.changed,
            self.piezo_group.changed,
            self.tilt_group.changed,
            self.sweep_group.changed,
            self.exposure.valueChanged,
            self.integrated_scans.valueChanged,
        ):
            changed.connect(self._remember_parameters)
            changed.connect(self._update_time)
        self.sample_name.textChanged.connect(self._remember_parameters)
        self.note.textChanged.connect(self._remember_parameters)
        self.path.textChanged.connect(self._remember_parameters)
        # Keeps the time left, or the time at which a map would end, up to date.
        self._clock = QTimer(self)
        self._clock.setInterval(_CLOCK_IDLE_MS)
        self._clock.timeout.connect(self._update_time)
        self._clock.start()
        self._update_time()

    def refresh_devices(self, *_: object) -> None:
        """Refresh stages and excitation choices after hardware config changes."""
        self.refresh_stages()
        devices = list(self._mmc.getLoadedDevices())
        previous_excitation = self.excitation.currentText()
        self.excitation.clear()
        excitations = [
            str(device) for device in devices if str(device).casefold() != "core"
        ]
        self.excitation.addItems(excitations)
        for name in (self._preferred_excitation, previous_excitation):
            if name and name in excitations:
                self.excitation.setCurrentText(name)
                break

    def refresh_stages(self) -> None:
        """Read which stages to use from the Settings and show them."""
        stages = read_pl_stages(self._mmc)
        for group, role in (
            (self.sample_group, "sample_xy"),
            (self.spectro_group, "spectro_xy"),
            (self.piezo_group, "piezo_xy"),
        ):
            group.set_stage(getattr(stages, role), stages.problems.get(role, ""))
        tilt = self.tilt_group
        text = (
            f"Piezo Z: {stages.piezo_z or 'not set'}, "
            f"Focus Z: {stages.focus_z or 'not set'}"
        )
        notes = [
            stages.problems[role]
            for role in ("piezo_z", "focus_z")
            if role in stages.problems
        ]
        # A tilt check may move Focus Z towards the sample.
        if (
            stages.focus_z
            and isinstance(self._mmc, GuardedCore)
            and self._mmc.protected_z_stage() != stages.focus_z
        ):
            text += " (not protected)"
            notes.append(
                f"Moves of {stages.focus_z} towards the sample are not checked. "
                'Select it as "Z stage to protect" in the Settings.'
            )
        tilt.stages.setText(text)
        tilt.stages.setToolTip("\n".join(notes))
        tilt.pattern.setText(TILT_PATTERNS[Settings.instance().pl_map_tilt_pattern])
        if stages.piezo_z:
            try:
                low, high, source = piezo_z_range(
                    self._mmc, stages.piezo_z, self._z_range_fallback()
                )
                tilt.z_range.setText(f"{low:g} to {high:g} µm ({source})")
            except ValueError as exc:
                tilt.z_range.setText(str(exc))
        else:
            tilt.z_range.setText("")
        self._update_time()

    @staticmethod
    def _z_range_fallback() -> tuple[float, float]:
        settings = Settings.instance()
        return (settings.pl_map_piezo_z_min_um, settings.pl_map_piezo_z_max_um)

    def _on_settings_changed(self, names: frozenset[str]) -> None:
        prefixes = (
            "pl_map_tilt",
            "pl_map_piezo",
            PL_STAGE_SETTING_PREFIX,
            "protected_z_stage",
        )
        if any(name.startswith(prefixes) for name in names):
            self.refresh_stages()

    def _on_excitation_chosen(self, *_: object) -> None:
        self._preferred_excitation = self.excitation.currentText()
        self._remember_parameters()
        self._update_time()

    def _on_preset_selected(self, group: str, *_: object) -> None:
        # While a queue runs, this may be called in its thread
        if group in OBJECTIVE_GROUPS and not self._acquiring:
            self._update_time()

    def _on_config_loaded(self) -> None:
        self._forget_positions("a config file was loaded")
        self.refresh_devices()

    def _on_homed(self, stage: str) -> None:
        self._forget_positions(f"{stage} was homed")

    def _forget_positions(self, reason: str) -> None:
        """Forget what relies on stage positions, which may mean another place now.

        Going to a stored Focus Z position could drive the objective into the sample.
        """
        if self._acquiring:
            self.cancel_mapping()
        self._tilt = None
        self._light = None
        self.tilt_group.result.setText("Not checked")
        self.sweep_group.forget_found()
        if self.queue_group.results:
            self.queue_group.clear()
            message = f"The queue was emptied, because {reason}"
            self._warnings.append(message)  # shown again if a worker is canceled
            self.status.setText(message)
        self._update_time()

    # ----------------------------- parameters -----------------------------

    def parameters(self) -> dict[str, Any]:
        """Return the widget's parameters as a JSON-serialisable dict."""
        return {
            "format": PARAMETERS_FORMAT,
            "version": PARAMETERS_VERSION,
            "mode": self.current_mode(),
            "sample_scan": self.sample_group.parameters(),
            "spectro_scan": self.spectro_group.parameters(),
            "piezo_scan": self.piezo_group.parameters(),
            "tilt_correction": self.tilt_group.enabled.isChecked(),
            "focus_sweep_step_um": self.tilt_group.sweep_step.value(),
            "power_sweep": self.sweep_group.enabled.isChecked(),
            "sweep_powers": self.sweep_group.powers.text(),
            "power_wait_s": self.sweep_group.wait.value(),
            "target_level_percent": self.sweep_group.target.value(),
            "longest_exposure_ms": self.sweep_group.longest.value(),
            "exposure_ms": self.exposure.value(),
            "integrated_scans": self.integrated_scans.value(),
            "excitation_device": (
                self.excitation.currentText() or self._preferred_excitation
            ),
            "sample_name": self.sample_name.text(),
            "note": self.note.toPlainText(),
            "output_path": self.path.text(),
        }

    def set_parameters(self, parameters: Mapping[str, Any]) -> None:
        """Validate and apply parameters; keys that are missing are left as they are.

        Raise ValueError (and change nothing) if any value is invalid.  An excitation
        device that is not loaded yet is selected once it is.
        """
        params = parse_parameters(dict(parameters))
        if "mode" in params:
            self.mode.setCurrentIndex(self.mode.findData(params["mode"]))
        for key, group in zip(
            _SCAN_KEYS,
            (self.sample_group, self.spectro_group, self.piezo_group),
            strict=True,
        ):
            if key in params:
                group.set_parameters(params[key])
        if "tilt_correction" in params:
            self.tilt_group.enabled.setChecked(params["tilt_correction"])
        if "focus_sweep_step_um" in params:
            self.tilt_group.sweep_step.setValue(params["focus_sweep_step_um"])
        if "power_sweep" in params:
            self.sweep_group.enabled.setChecked(params["power_sweep"])
        if "sweep_powers" in params:
            self.sweep_group.powers.setText(params["sweep_powers"])
        if "power_wait_s" in params:
            self.sweep_group.wait.setValue(params["power_wait_s"])
        if "target_level_percent" in params:
            self.sweep_group.target.setValue(params["target_level_percent"])
        if "longest_exposure_ms" in params:
            self.sweep_group.longest.setValue(params["longest_exposure_ms"])
        if "exposure_ms" in params:
            self.exposure.setValue(params["exposure_ms"])
        if "integrated_scans" in params:
            self.integrated_scans.setValue(params["integrated_scans"])
        if excitation := params.get("excitation_device"):
            self._preferred_excitation = excitation
            if self.excitation.findText(excitation) >= 0:
                self.excitation.setCurrentText(excitation)
        if "sample_name" in params:
            self.sample_name.setText(params["sample_name"])
        if "note" in params:
            self.note.setPlainText(params["note"])
        if "output_path" in params:
            self.path.setText(params["output_path"])
        self._remember_parameters()

    def import_parameters(self, path: str | Path | None = None) -> bool:
        """Load parameters from a JSON file (ask for it if `path` is None)."""
        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                self,
                "Import PL map parameters",
                str(Path(self.path.text()).parent) if self.path.text() else "",
                "PL map parameters (*.json);;All files (*)",
            )
            if not path:
                return False
        try:
            self.set_parameters(read_parameters_file(path))
        except (OSError, ValueError) as exc:
            self.status.setText(f"Could not import parameters: {exc}")
            return False
        self.status.setText(f"Imported parameters from {Path(path).name}")
        return True

    def export_parameters(self, path: str | Path | None = None) -> bool:
        """Save the parameters to a JSON file (ask for it if `path` is None)."""
        if path is None:
            path, _ = QFileDialog.getSaveFileName(
                self,
                "Export PL map parameters",
                str(Path(self.path.text()).with_suffix(".json"))
                if self.path.text()
                else "pl_map_parameters.json",
                "PL map parameters (*.json)",
            )
            if not path:
                return False
        path = Path(path)
        if not path.suffix:
            path = path.with_suffix(".json")
        try:
            write_parameters_file(path, self.parameters())
        except OSError as exc:
            self.status.setText(f"Could not export parameters: {exc}")
            return False
        self.status.setText(f"Exported parameters to {path.name}")
        return True

    def _load_startup_parameters(self) -> None:
        """Load the default parameters file from settings, else the last session."""
        settings = Settings.instance()
        if default_file := settings.pl_map_default_parameters_file:
            if self.import_parameters(default_file):
                self.status.setText(f"Loaded default parameters from {default_file}")
                return
            # keep the import error visible, and fall back to the last session
            error = self.status.text()
        else:
            error = ""
        if settings.pl_map_parameters:
            try:
                self.set_parameters(settings.pl_map_parameters)
            except ValueError as exc:
                logger.warning("Ignoring saved PL map parameters: %s", exc)
        self.status.setText(error or "Ready")

    def _remember_parameters(self, *_: object) -> None:
        """Store the parameters in the settings so the next session restores them."""
        if self._restoring:
            return
        if Settings.instance().update(pl_map_parameters=self.parameters()):
            self._flush_timer.start()

    def _flush_parameters(self) -> None:
        self._remember_parameters()
        if self._flush_timer.isActive():
            self._flush_timer.stop()
            Settings.instance().flush()

    def current_mode(self) -> MapMode:
        """Return the selected map mode ("spectro", "piezo" or "piezo_only")."""
        data = self.mode.currentData()
        return data if data in ("piezo", "piezo_only") else "spectro"

    def _on_mode_changed(self, *_: object) -> None:
        mode = self.current_mode()
        piezo = mode != "spectro"
        self.sample_group.setVisible(mode != "piezo_only")
        self.spectro_group.setVisible(not piezo)
        self.piezo_group.setVisible(piezo)
        self.background_button.setToolTip(
            "Take one background spectrum at the current Spectro position with "
            "the excitation switched off (background number 0)"
            if piezo
            else "Scan only the Spectro stage with the excitation switched off "
            "and save one numbered background spectrum per Spectro position"
        )

    def _on_section_toggled(self, *_: object) -> None:
        """Remember which sections are collapsed, and show what that changes."""
        settings = Settings.instance()
        known = {section.key for section in self._sections}
        collapsed = {
            section.key for section in self._sections if not section.expanded()
        }
        # keep the names that this version does not know
        if settings.update(
            pl_map_collapsed=collapsed | (settings.pl_map_collapsed - known)
        ):
            self._flush_timer.start()
        self._fit_layout()
        self._update_time()

    def _fit_layout(self) -> None:
        """Give the room that is left to the queue, or to the space at the bottom."""
        queue = self.queue_section.expanded()
        self._layout.setStretchFactor(self.queue_section, int(queue))
        self._layout.setStretch(self._layout.indexOf(self._tail), int(not queue))

    def _choose_path(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save PL map", self.path.text(), "HDF5 files (*.h5)"
        )
        if path:
            self.path.setText(path)

    def _configuration(self, *, light: bool = True, save: bool = True) -> PLMapConfig:
        """Return the current settings. Raise ValueError if they are not complete.

        The excitation device is needed only if `light`, the output file if `save`.
        """
        mode = self.current_mode()
        stages = read_pl_stages(self._mmc)
        if mode == "spectro":
            stages.require("sample_xy", "spectro_xy")
        elif mode == "piezo":
            stages.require("sample_xy", "piezo_xy")
        else:
            stages.require("piezo_xy")
        if light and not self.excitation.currentText():
            raise ValueError("Select an excitation device")
        output = self.path.text().strip()
        if save and not output:
            raise ValueError("Choose an HDF5 output file")
        if Path(output).suffix.casefold() != ".h5":
            output += ".h5"
        config = PLMapConfig(
            sample_stage=stages.sample_xy,
            spectro_stage=stages.spectro_xy,
            sample_area=self.sample_group.scan_area(),
            spectro_area=self.spectro_group.scan_area(),
            exposure_ms=self.exposure.value(),
            excitation_device=self.excitation.currentText(),
            output_path=Path(output),
            sample_name=self.sample_name.text().strip(),
            integrated_scans=self.integrated_scans.value(),
            note=self.note.toPlainText().strip(),
            mode=mode,
            piezo_stage=stages.piezo_xy,
            piezo_area=self.piezo_group.scan_area(),
            piezo_z_stage=stages.piezo_z,
            focus_z_stage=stages.focus_z,
        )
        if config.moves_sample and config.sample_stage == config.inner_scan()[1]:
            raise ValueError("Choose two different XY stages")
        return config

    def _uses_tilt(self) -> bool:
        return self.tilt_section.expanded() and self.tilt_group.enabled.isChecked()

    def _uses_sweep(self) -> bool:
        return self.sweep_section.expanded() and self.sweep_group.enabled.isChecked()

    # -------------------------------- actions --------------------------------

    def start_mapping(self) -> None:
        """Record a map with the current settings, or one per power of the sweep."""
        self._attempt(lambda: self._prepare(self._start_map, measuring=True))

    def _start_map(self, config: PLMapConfig, steps: tuple[PowerStep, ...]) -> None:
        if steps:
            results = [SetupResults(self._setup(config, steps))]
            self._start_queue_worker(results, config, "Mapping")
        else:
            self._start_worker(_PLMapWorker(self._mmc, config), config, "Mapping")

    def check_tilt(self) -> None:
        """Measure the tilt of the sample over the scan area."""

        def start() -> None:
            try:
                self._start_tilt_check(self._configuration(light=False, save=False))
            except (ValueError, OSError, RuntimeError) as exc:
                # Also next to the button, as the status line is far below it.
                self.tilt_group.result.setText(f"Could not start: {exc}")
                raise

        self._attempt(start)

    def find_times(self) -> None:
        """Find the integration time of the current power, or of all in the sweep."""

        def find(config: PLMapConfig) -> None:
            group = self.sweep_group
            sweep = self._uses_sweep()
            self._find_times(config, group.power_list() if sweep else None)

        self._attempt(lambda: self._with_tilt(self._configuration(save=False), find))

    def _attempt(self, action: Callable[[], None]) -> None:
        """Do what the user asked for, or say why that is not possible."""
        self._next = None
        self._warnings = []
        self._go_on(action)

    def _go_on(self, action: Callable[[], None]) -> None:
        try:
            action()
        except (ValueError, OSError, RuntimeError) as exc:
            self.status.setText(str(exc))

    # -------------------- what has to be known before a map --------------------

    def _prepare(
        self,
        then: Callable[[PLMapConfig, tuple[PowerStep, ...]], None],
        *,
        measuring: bool = False,
    ) -> None:
        """Call `then` with the settings, and with every map of the power sweep.

        The tilt is checked and the integration times are found before that, unless
        they are known.  Without a power sweep, there are no steps.  `measuring` says
        whether `then` records the maps, for the time that is shown.
        """
        config = self._configuration()
        if self._uses_sweep():
            powers = self.sweep_group.power_list()
            _check_powers(self._mmc, config.excitation_device, powers)
        measure_s: float | None = None
        if measuring:
            with suppress(ValueError, RuntimeError):
                measure_s = self._estimate(config)[1]
        self._with_tilt(
            config, lambda config: self._with_times(config, then), measure_s
        )

    def _with_tilt(
        self,
        config: PLMapConfig,
        then: Callable[[PLMapConfig], None],
        measure_s: float | None = None,
    ) -> None:
        """Call `then` with the tilt in the settings, if it has to be corrected.

        A tilt check that is valid is used again if it is recent, else the user is
        asked whether to check again.  `measure_s` is how long what follows takes, if
        it is a measurement.
        """
        if not self._uses_tilt():
            then(config)
            return
        again = ""  # why a tilt check that was made is not used
        if not (problem := self._tilt_problem(config)):
            assert self._tilt is not None
            age = self._tilt_age()
            use = True if age < TILT_REUSE_S else self._confirm_tilt_reuse(age)
            if use is None:
                self.status.setText("Nothing was started")
                return
            if use:
                then(replace(config, tilt=self._tilt[1]))
                return
        elif self._tilt is not None:
            again = problem
            logger.info("The tilt is checked again: %s", problem)
            self._warnings.append(f"the tilt was checked again, as {problem}")
        self._start_tilt_check(config, measure_s, again=again)

        def go_on() -> None:
            assert self._tilt is not None
            then(replace(config, tilt=self._tilt[1]))

        self._next = go_on

    def _tilt_age(self) -> float:
        """Return how many seconds ago the tilt was checked (infinite if never)."""
        if self._tilt is None:
            return math.inf
        return time.monotonic() - self._tilt[2]

    def _confirm_tilt_reuse(self, age_s: float) -> bool | None:
        """Ask whether to use an older tilt check again.

        Return True to use it, False to check the tilt again and None to cancel.
        """
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Check the tilt again?")
        box.setText(
            f"The tilt was checked {format_duration(age_s)} ago. The sample may have "
            "drifted since. Check the tilt again first?"
        )
        again = box.addButton("Check again", QMessageBox.ButtonRole.AcceptRole)
        use = box.addButton("Use it", QMessageBox.ButtonRole.RejectRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(again)
        box.exec()
        clicked = box.clickedButton()
        if clicked == again:
            return False
        return True if clicked == use else None

    def _with_times(
        self,
        config: PLMapConfig,
        then: Callable[[PLMapConfig, tuple[PowerStep, ...]], None],
    ) -> None:
        """Call `then` with the power and the integration time of every map."""
        group = self.sweep_group
        if not self._uses_sweep():
            then(config, ())
            return
        powers = group.power_list()
        known = group.known(self._conditions(config, read=True))

        def go_on() -> None:
            steps = (known.get(power) or group.times[power].step for power in powers)
            then(config, tuple(steps))

        if missing := [power for power in powers if power not in known]:
            self._find_times(config, missing)
            self._next = go_on
        else:
            go_on()

    def _find_times(self, config: PLMapConfig, powers: Sequence[float] | None) -> None:
        group = self.sweep_group
        worker = _PLExposureWorker(
            self._mmc,
            config,
            powers=powers,
            target=group.target.value() / 100,
            longest_ms=group.longest.value(),
            wait_s=group.wait.value(),
        )
        worker.found.connect(self._on_times_found)
        self._conditions_pending = self._conditions(config, read=True)
        self._start_worker(worker, config, "Integration time search")

    def _on_times_found(self, found: FoundTimes) -> None:
        conditions, group = self._conditions_pending, self.sweep_group
        assert conditions is not None
        self._light = (conditions, found.light)
        x, y = found.brightest_um
        group.found_text = f"Found at X {x:.1f}, Y {y:.1f} µm"
        camera = str(self._mmc.getCameraDevice())
        # the longest one last, as it tells most about how long a spectrum takes
        for item in sorted(found.times, key=lambda item: item.exposure_ms):
            self._timing.learn_scan(camera, item.exposure_ms, item.seconds_per_scan)
            if item.power is None:
                self.exposure.setValue(item.exposure_ms)
                group.found_text = (
                    f"{item.exposure_ms:g} ms, strongest peak at {item.level:.0%}. "
                    f"{group.found_text}"
                )
            else:
                step = PowerStep(
                    item.power, item.exposure_ms, item.level, item.seconds_per_scan
                )
                group.times[item.power] = _KnownTime(step, conditions)
        if min(item.level for item in found.times) < group.target.value() / 200:
            group.found_text += ". The signal is weak"

    def _on_time_typed(self, power: float, exposure_ms: float) -> None:
        """Use the integration time that the user typed, or forget it if it is none."""
        times = self.sweep_group.times
        times.pop(power, None)
        with suppress(ValueError):
            if exposure_ms > 0:
                conditions = self._conditions(self._configuration(save=False))
                step = PowerStep(power, exposure_ms)
                times[power] = _KnownTime(step, conditions, by_hand=True)
        self._update_time()

    def _conditions(self, config: PLMapConfig, *, read: bool = False) -> _Conditions:
        """Return what the integration times depend on.

        Unless `read`, what has to be read from the devices is left out.
        """
        mmc, group = self._mmc, self.sweep_group
        light = (
            current_objective(mmc, cached=not read),
            config.excitation_device,
            str(mmc.getCameraDevice()),
        )
        scan = (
            self._uses_tilt(),
            config.sample_area if config.moves_sample else config.piezo_area,
            group.target.value(),
            group.longest.value(),
        )
        if not read:
            return _Conditions(light, scan)
        return _Conditions(
            light,
            scan,
            LightState.read(mmc).on() - {config.excitation_device},
            StagePositions.read(mmc, read_pl_stages(mmc)),
        )

    def _setup(self, config: PLMapConfig, steps: tuple[PowerStep, ...]) -> MapSetup:
        """Return the maps to record where the stages are now.

        Raise an error if anything would keep them from being recorded later, when
        nobody is there to solve it.
        """
        mmc, laser = self._mmc, config.excitation_device
        plan = _plan_scan(mmc, config)
        _check_powers(mmc, laser, [step.power for step in steps])
        shortest, longest = _exposure_limits(mmc, math.inf)
        for step in steps:
            if not shortest <= step.exposure_ms <= longest:
                raise ValueError(
                    f"The integration time must be {shortest:g} to {longest:g} ms, not "
                    f"{step.exposure_ms:g} ms"
                )
        _wavelength_calibration.wavelength_axis(mmc, int(mmc.getImageWidth()))
        _wavelength_calibration.sensitivity_table(mmc)
        if config.tilt is not None:
            _PiezoFocus(mmc, config.piezo_z_stage, config.tilt).check(plan.corners())
        check_output(config.output_path)

        light = LightState.read(mmc)
        now = self._conditions(config, read=True)
        if self._light is not None and self._light[0].fit(now):
            # the laser may have been switched off since, to protect the sample
            light = self._light[1]
        light.require(laser)
        stages = read_pl_stages(mmc)
        return MapSetup(
            config=config,
            steps=steps,
            size=self._map_size(config),
            stages=stages,
            positions=StagePositions.read(mmc, stages),
            objective=current_objective(mmc),
            light=light,
            dark_correction=bool(_dark_correction(mmc)),
            wait_s=self.sweep_group.wait.value(),
            sweep_step_um=self.tilt_group.sweep_step.value(),
        )

    # --------------------------------- queue ---------------------------------

    def add_to_queue(self) -> None:
        """Add the maps to the queue, to record them where the stages are now."""

        def prepare() -> None:
            read_pl_stages(self._mmc).require("focus_z")
            if not current_objective(self._mmc)[0]:
                raise ValueError(
                    "The objective is not known, so the queue could not change to it "
                    f"later. Select it in the {' or '.join(OBJECTIVE_GROUPS)} group"
                )
            self._prepare(self._add_setup)

        self._attempt(prepare)

    def _add_setup(self, config: PLMapConfig, steps: tuple[PowerStep, ...]) -> None:
        if not steps:
            power = _get_power(self._mmc, config.excitation_device)
            steps = (PowerStep(power, config.exposure_ms),)
        setup = self._setup(config, steps)
        self.queue_group.add(setup)
        self.path.setText(str(config.output_path))
        self.status.setText(f"Added {setup.name} to the queue{self._warning_text()}")

    def start_queue(self) -> None:
        """Record all maps of the queue that are not recorded yet."""
        self._attempt(self._start_queue)

    def _start_queue(self) -> None:
        group = self.queue_group
        if not group.results:
            raise ValueError("Add a setup to the queue first")
        retract = Settings.instance().pl_map_retract_um
        if retract is None:
            raise ValueError(
                'Set "Lower Focus Z to change objectives by" in the Settings first. It '
                "must be far enough for every objective to turn without touching the "
                "sample"
            )
        results = group.results
        if not any(result.left() for result in results):
            # everything again
            results = [SetupResults(result.setup) for result in results]
        for result in results:
            check_output(result.setup.config.output_path)
        check_disk_space(
            [
                (
                    result.setup.config.output_path,
                    result.setup.size.file_bytes * len(result.left()),
                )
                for result in results
            ]
        )
        worker = _PLQueueWorker(
            self._mmc,
            [result.setup for result in results],
            retract_um=retract,
            done=group.done() if results is group.results else (),
        )
        seconds = sum(self._part_seconds(results, worker))
        if not self._confirm_queue(
            describe_queue(self._mmc, results, retract_um=retract, seconds=seconds)
        ):
            self.status.setText("The queue was not started")
            return
        group.results = results
        self._start_queue_worker(results, None, "Queue", worker)

    def _confirm_queue(self, text: str) -> bool:
        """Ask whether to start the queue."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Start the queue?")
        box.setText(text)
        start = box.addButton("Start", QMessageBox.ButtonRole.AcceptRole)
        box.setDefaultButton(box.addButton(QMessageBox.StandardButton.Cancel))
        box.exec()
        return bool(box.clickedButton() == start)

    def _start_queue_worker(
        self,
        results: list[SetupResults],
        config: PLMapConfig | None,
        task: str,
        worker: _PLQueueWorker | None = None,
    ) -> None:
        """Record several maps. Without a `worker`, stay at the current position."""
        if worker is None:
            setups = [result.setup for result in results]
            worker = _PLQueueWorker(self._mmc, setups, retract_um=None)
        worker.taskStarted.connect(self._on_part_started)
        worker.mapChanged.connect(self._on_map_changed)
        self._results = results
        self._start_worker(worker, config, task)
        self.queue_group.refresh()

    def _on_part_started(self, part: Task) -> None:
        self._part = part
        self.progress.setValue(0)
        if self._left is not None and isinstance(self._worker, _PLQueueWorker):
            self._left.start(self._worker.tasks.index(part))
        self._update_time()

    def _on_map_changed(self, setup: int, step: int, outcome: MapOutcome) -> None:
        self._results[setup].outcomes[step] = outcome
        self.queue_group.refresh()
        self.status.setToolTip("\n".join(r.details() for r in self._results))

    # ----------------------------- estimated times -----------------------------

    def _map_size(self, config: PLMapConfig) -> MapSize:
        """Return what a map consists of."""
        mmc = self._mmc
        _, inner_stage, inner_area = config.inner_scan()
        return MapSize(
            sample_points=config.sample_area.points if config.moves_sample else 1,
            inner_points=inner_area.points,
            background_points=1 if config.uses_piezo else inner_area.points,
            scans=config.integrated_scans,
            camera=str(mmc.getCameraDevice()),
            sample_stage=config.sample_stage if config.moves_sample else "",
            inner_stage=inner_stage,
            inner_stepper=not config.uses_piezo,
            focus_points=self._focus_points(config) if self._uses_tilt() else 0,
            pixels=int(mmc.getImageWidth()),
        )

    def _focus_points(self, config: PLMapConfig) -> int:
        """Return the number of spectra that are needed to find the focus once."""
        low, high, _ = piezo_z_range(
            self._mmc, config.piezo_z_stage, self._z_range_fallback()
        )
        return focus_count((low, high), self.tilt_group.sweep_step.value())

    def _tilt_check_seconds(self, config: PLMapConfig) -> float:
        """Return about how long it takes to check the tilt."""
        pattern = Settings.instance().pl_map_tilt_pattern
        points = len(check_points(np.arange(2), np.arange(2), pattern))
        low, high, _ = piezo_z_range(
            self._mmc, config.piezo_z_stage, self._z_range_fallback()
        )
        step = self.tilt_group.sweep_step.value()
        spectra = tilt_check_count((low, high), step, points)
        scan = self._timing.scan_s(str(self._mmc.getCameraDevice()), config.exposure_ms)
        return spectra * (PIEZO_MOVE_S + config.integrated_scans * scan)

    def _tilt_needed(self, config: PLMapConfig) -> bool:
        """Return whether the tilt is (probably) checked before a map."""
        if not self._uses_tilt():
            return False
        if self._tilt_problem(config):
            return True
        # "Check again" is what the user is offered first
        return self._tilt_age() >= TILT_REUSE_S

    def _estimate(
        self, config: PLMapConfig
    ) -> tuple[float, float, dict[float, PowerStep]]:
        """Return how long the tilt check and the maps take, and the integration times.

        The tilt check takes 0 s if it is not needed.  The longest integration time
        is assumed for powers without one.
        """
        size, timing, group = self._map_size(config), self._timing, self.sweep_group
        tilt_s = self._tilt_check_seconds(config) if self._tilt_needed(config) else 0.0
        if not self._uses_sweep():
            return tilt_s, size.map_s(timing, config.exposure_ms), {}
        known = group.known(self._conditions(config))
        seconds = 0.0
        for power in group.power_list():
            step = known.get(power) or PowerStep(power, group.longest.value())
            parts = step_seconds(size, timing, step, group.wait.value())
            seconds += sum(parts.values())
        return tilt_s, seconds, known

    @staticmethod
    def _split_times(tilt_s: float, measure_s: float) -> str:
        """Return how a total duration splits up, if there is a tilt check."""
        if not tilt_s:
            return ""
        return (
            f" ({format_duration(tilt_s)} for tilt check + "
            f"{format_duration(measure_s)} for measurement)"
        )

    def _update_time(self, *_: object) -> None:
        """Show how long it takes: what is running, or else the current settings."""
        if self._restoring:
            return
        self._show_tilt()
        if self._acquiring:
            self.time_label.setText(self._describe_time_left())
            return
        known: dict[float, PowerStep] = {}
        text = ""
        # there is no estimate as long as a setting is missing
        with suppress(ValueError, RuntimeError):
            config = self._configuration(light=False, save=False)
            tilt_s, measure_s, known = self._estimate(config)
            seconds = tilt_s + measure_s
            duration = format_duration(seconds) + self._split_times(tilt_s, measure_s)
            group = self.sweep_group
            if self._uses_sweep() and set(group.power_list()) - known.keys():
                text = (
                    f"Estimated time: at most {duration}, as the integration times "
                    "are not known yet"
                )
            else:
                text = f"Estimated time: {duration}, ends about {format_end(seconds)}"
        self.time_label.setText(text)
        self.sweep_group.show_times(known)
        self.queue_group.update_total()

    def _part_seconds(
        self, results: Sequence[SetupResults], worker: _PLQueueWorker
    ) -> list[float]:
        """Return the estimated duration of every part of a queue."""
        return [
            results[part.setup].setup.task_s(self._timing, part)
            for part in worker.tasks
        ]

    def _time_left(
        self, worker: _Worker, config: PLMapConfig | None
    ) -> TimeLeft | None:
        """Return the time left for a worker that starts now. None if not known."""
        if isinstance(worker, _PLQueueWorker):
            return TimeLeft(self._part_seconds(self._results, worker))
        if config is None or isinstance(worker, _PLExposureWorker):
            return None
        durations: list[float]
        if isinstance(worker, _PLTiltCheckWorker):
            # and the measurement that follows, if one does
            following = self._following_s
            durations = [self._tilt_check_seconds(config)]
            durations += [] if following is None else [max(following, 1.0)]
        else:
            size = self._map_size(config)
            estimate = (
                size.map_s if isinstance(worker, _PLMapWorker) else size.background_s
            )
            durations = [estimate(self._timing, config.exposure_ms)]
        left = TimeLeft(durations)
        left.start(0)
        return left

    def _activity(self) -> str:
        """Return what is running, in a few words."""
        worker, part = self._worker, self._part
        if isinstance(worker, _PLTiltCheckWorker):
            return "Checking tilt"
        if isinstance(worker, _PLExposureWorker):
            return "Finding integration times"
        if isinstance(worker, _PLBackgroundWorker):
            return "Measuring background"
        if isinstance(worker, _PLQueueWorker) and part is not None:
            if part.kind == "focus":
                return "Refocusing"
            if part.kind == "background":
                return "Measuring background"
        return "Measuring"

    def _describe_time_left(self) -> str:
        """Return what is running and how long it takes until it is done."""
        left, part, worker = self._left, self._part, self._worker
        activity = self._activity()
        if left is None:
            return activity
        total = left.total()
        following = total - left.task()
        split = ""
        # (it is at least a second if there is one)
        if isinstance(worker, _PLTiltCheckWorker) and following >= 0.5:
            # a measurement follows the tilt check
            split = self._split_times(left.task(), following)
        text = f"{format_duration(total)} left{split}, ends about {format_end(total)}"
        if not isinstance(worker, _PLQueueWorker) or part is None:
            return f"{activity}: {text}"
        setup = self._results[part.setup].setup
        if part.kind == "setup":
            now = f"Going to {setup.name}"
        else:
            maps = [
                (number, step)
                for number, result in enumerate(self._results)
                for step in range(len(result.setup.steps))
            ]
            name = format_power(setup.steps[part.step].power)
            if setup.objective[1]:
                name = f"{setup.objective[1]}, {name}"
            seconds = left.until(worker.tasks.index(replace(part, kind="map")))
            now = (
                f"{activity}: Map {maps.index((part.setup, part.step)) + 1} of "
                f"{len(maps)} ({name}), {format_duration(seconds)} left"
            )
        return f"{now}. {self._task}: {text}"

    def _on_timed(self, times: MapTimes) -> None:
        """Remember how long the parts of a map took, for better estimates."""
        worker = self._worker
        if isinstance(worker, _PLQueueWorker) and self._part is not None:
            setup = self._results[self._part.setup].setup
            size, exposure = setup.size, setup.steps[self._part.step].exposure_ms
        elif self._single is not None:
            size, exposure = self._single
        else:
            return
        size.learn(self._timing, exposure, times)
        if isinstance(worker, _PLQueueWorker) and self._left is not None:
            self._left.set_durations(self._part_seconds(self._results, worker))
        self.queue_group.set_timing(self._timing)
        if Settings.instance().update(pl_map_timing=dict(self._timing.values)):
            self._flush_timer.start()

    # ------------------------------- tilt check -------------------------------

    def _is_checking_tilt(self) -> bool:
        return isinstance(self._worker, _PLTiltCheckWorker) and (
            self._worker.isRunning()
        )

    def _on_check_button(self, *_: object) -> None:
        if self._is_checking_tilt():
            self.stop_tilt_check()
        else:
            self.check_tilt()

    def stop_tilt_check(self) -> None:
        """Stop a running tilt check; it moves the stages back where they were.

        A map that was to start after the check is not started.
        """
        if not self._is_checking_tilt():
            return
        self.cancel_mapping()  # also drops what was to follow the check
        self.tilt_group.check_button.setEnabled(False)  # until the stages are back
        self.status.setText("Stopping the tilt check and moving the stages back")

    def _start_tilt_check(
        self, config: PLMapConfig, measure_s: float | None = None, *, again: str = ""
    ) -> None:
        """Start a tilt check. `measure_s` is how long a measurement after it takes.

        `again` says why the last tilt check is not used, if there is one.
        """
        read_pl_stages(self._mmc).require("piezo_z", "focus_z")
        if config.piezo_z_stage == config.focus_z_stage:
            raise ValueError("Piezo Z and Focus Z must be different stages")
        worker = _PLTiltCheckWorker(
            self._mmc,
            config,
            pattern=Settings.instance().pl_map_tilt_pattern,
            sweep_step_um=self.tilt_group.sweep_step.value(),
            z_range_fallback=self._z_range_fallback(),
        )
        worker.checked.connect(self._on_tilt_checked)
        self._tilt = None
        self._tilt_key_pending = self._tilt_key(config)
        self._tilt_xy_pending = self._tilt_stage_positions(config)
        self.refresh_stages()
        self.tilt_group.result.setText(
            f"Checking again, as {again}…" if again else "Checking…"
        )
        self._following_s = measure_s
        try:
            self._start_worker(worker, config, "Tilt check")
        finally:
            self._following_s = None

    @staticmethod
    def _tilt_key(config: PLMapConfig) -> tuple[object, ...]:
        """Return the settings for which a tilt check is valid."""
        return (
            config.mode,
            config.sample_stage,
            config.piezo_z_stage,
            config.focus_z_stage,
            config.sample_area,
            config.inner_scan()[2],
            Settings.instance().pl_map_tilt_pattern,
        )

    def _tilt_problem(self, config: PLMapConfig) -> str:
        """Return why the last tilt check does not apply (any more); "" if it does."""
        if self._tilt is None:
            return "the tilt was not checked yet"
        now = self._tilt_stage_positions(config)
        same_stages = now.keys() == self._tilt_xy.keys()
        if self._tilt[0] != self._tilt_key(config) or not same_stages:
            return "the scan or the stages changed since the last check"
        for stage, (x, y) in now.items():
            x0, y0 = self._tilt_xy[stage]
            moved = max(abs(x - x0), abs(y - y0))
            if moved > POSITION_TOLERANCE_UM:
                return f"{stage} moved by {moved:.2f} µm since the last check"
        focus_z = self._mmc.getPosition(config.focus_z_stage)
        moved = focus_z - self._tilt[1].focus_z_um
        if abs(moved) > STILL_UM:
            return (
                f"{config.focus_z_stage} moved by {moved:+.2f} µm since the last check"
            )
        return ""

    def _tilt_stage_positions(
        self, config: PLMapConfig
    ) -> dict[str, tuple[float, float]]:
        """Return where the XY stages are that a tilt check is measured relative to.

        Its plane is in sample-plane positions around them: if one of them moves, the
        plane no longer matches the sample.  In piezo-only mode that includes the
        piezo XY stage, which moves the sample.
        """
        stages = [config.sample_stage]
        if not config.moves_sample:
            stages.append(config.inner_scan()[1])
        positions: dict[str, tuple[float, float]] = {}
        for stage in stages:
            if (xy := _optional_xy(self._mmc, stage)) is not None:
                positions[stage] = xy
        return positions

    def _on_tilt_checked(self, result: TiltResult) -> None:
        self._tilt = (self._tilt_key_pending, result, time.monotonic())
        self._show_tilt()

    def _show_tilt(self) -> None:
        """Show the last tilt check, and how long ago it was made."""
        if self._tilt is None:
            return
        age = format_duration(self._tilt_age())
        text = f"{self._tilt[1].describe()} (checked {age} ago)"
        self._tilt_xy = self._tilt_xy_pending
        self.tilt_group.result.setText(text)

    # -------------------------------- workers --------------------------------

    def get_background(self) -> None:
        """Acquire one background spectrum per Spectro stage position."""

        def start() -> None:
            config = self._configuration()
            worker = _PLBackgroundWorker(self._mmc, config)
            self._start_worker(worker, config, "Background")

        self._attempt(start)

    def _start_worker(
        self,
        worker: _Worker,
        config: PLMapConfig | None,
        task: str,
    ) -> None:
        """Start a worker. Raise ValueError if the spectrometer is in use."""
        if self._mmc.mda.is_running():
            raise ValueError("Wait until the running acquisition is done, or cancel it")
        if self._worker is not None:
            # It may still be in the last lines of its run method.
            self._worker.wait()
        if self._mmc.isSequenceRunning():  # live mode
            self._mmc.stopSequenceAcquisition()
        saves = not isinstance(worker, _PLTiltCheckWorker | _PLExposureWorker)
        if saves and config is not None:
            self.path.setText(str(config.output_path))
        self.progress.setValue(0)
        worker.progressChanged.connect(self._on_progress)
        worker.failed.connect(self._on_failed)
        worker.statusChanged.connect(self._on_finished)
        if isinstance(worker, _PLMapWorker | _PLExposureWorker):
            worker.warning.connect(self._on_warning)
        self._single = None
        if isinstance(worker, _PLMapWorker | _PLQueueWorker):
            worker.timed.connect(self._on_timed)
            if config is not None:
                self._single = (self._map_size(config), config.exposure_ms)
        self._left = self._time_left(worker, config)
        self._part = None
        self._worker = worker
        self._task = task
        self._set_acquiring(True)
        self.status.setText(f"{task} in progress")
        self.status.setToolTip("")
        self._update_time()
        worker.start()

    def cancel_mapping(self) -> None:
        """Request cancellation between stage positions."""
        self._next = None
        if self._worker is not None:
            self._worker.cancel()
            self.status.setText("Canceling after the current spectrum")

    def _on_progress(self, done: int, total: int) -> None:
        self.progress.setMaximum(total)
        self.progress.setValue(done)
        if self._left is not None:
            self._left.progress(done, total)

    def _on_warning(self, message: str) -> None:
        if message not in self._warnings:
            self._warnings.append(message)
        self.status.setText(f"{self._task} in progress. Warning: {message}")

    def _warning_text(self) -> str:
        """Return all warnings, to add them to the status."""
        return f" (warning: {'; '.join(self._warnings)})" if self._warnings else ""

    def _on_finished(self, status: str) -> None:
        self._set_acquiring(False)
        results, self._results = self._results, []
        summary = summarize(results)
        if status == "error":
            text = self.status.text()
            if not text.startswith("Error:"):
                text = f"{self._task} failed"
            self.status.setText(f"{text}. {summary}" if summary else text)
        else:
            text = f"{self._task} {status}"
            text += f": {summary}" if summary else ""
            self.status.setText(text + self._warning_text())
        if self._task == "Tilt check" and self._tilt is None:
            if status == "error" and self.status.text().startswith("Error:"):
                # Next to the button, as the status line is far below it.
                reason = self.status.text().removeprefix("Error:").strip()
                self.tilt_group.result.setText(f"Failed: {reason}")
            else:
                self.tilt_group.result.setText("Not checked")
        self._update_time()
        following, self._next = self._next, None
        if following is not None and status == "complete":
            self._go_on(following)

    def _on_failed(self, message: str) -> None:
        self.status.setText(f"Error: {message}")

    def _set_acquiring(self, acquiring: bool) -> None:
        self._acquiring = acquiring
        self._clock.setInterval(_CLOCK_RUNNING_MS if acquiring else _CLOCK_IDLE_MS)
        keep_awake(acquiring)
        self._watch_window(acquiring)
        self.queue_group.set_acquiring(acquiring)
        self.start_button.setEnabled(not acquiring)
        self.background_button.setEnabled(not acquiring)
        self.import_button.setEnabled(not acquiring)
        self.cancel_button.setEnabled(acquiring)
        self.mode.setEnabled(not acquiring)
        for group in (
            self.sample_group,
            self.spectro_group,
            self.piezo_group,
            self.tilt_group,
            self.sweep_group,
        ):
            group.setEnabled(not acquiring)
        # Collapsing a section switches it off: not while something is recorded.
        for section in self._sections:
            section.header.setEnabled(not acquiring)
        # During a tilt check its button stays usable, to stop it.
        checking = acquiring and isinstance(self._worker, _PLTiltCheckWorker)
        if checking:
            self.tilt_group.setEnabled(True)
        self.tilt_group.check_button.setEnabled(True)
        self.tilt_group.set_checking(checking)
        self.excitation.setEnabled(not acquiring)
        self.sample_name.setEnabled(not acquiring)
        self.exposure.setEnabled(not acquiring)
        self.integrated_scans.setEnabled(not acquiring)
        self.note.setEnabled(not acquiring)
        self.path.setEnabled(not acquiring)
        self.browse_button.setEnabled(not acquiring)

    def _watch_window(self, watch: bool) -> None:
        """Ask before the main window is closed (see `eventFilter`), or stop that."""
        if self._watched_window is not None:
            self._watched_window.removeEventFilter(self)
            self._watched_window = None
        if not watch:
            return
        window = self.window() or self
        while (parent := window.parentWidget()) is not None:
            window = parent.window() or parent
        if window is not self:
            window.installEventFilter(self)
            self._watched_window = window

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """Don't let the program close while something is recorded, unless confirmed.

        The lasers would stay on.
        """
        if (
            event.type() == QEvent.Type.Close
            and watched is self._watched_window
            and self._worker is not None
            and self._worker.isRunning()
        ):
            if not self._confirm_close():
                event.ignore()
                return True
            self._stop()
        return bool(super().eventFilter(watched, event))

    def _confirm_close(self) -> bool:
        """Ask whether to stop what is running and close the program."""
        answer = QMessageBox.question(
            self,
            "Close the program?",
            f"{self._task} is still in progress. Stop it and close the program?",
        )
        return bool(answer == QMessageBox.StandardButton.Yes)

    def _stop(self) -> None:
        """Cancel what is running, and wait until it has stopped."""
        self._next = None
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait()

    def closeEvent(self, event: QCloseEvent) -> None:
        self._flush_parameters()
        self._stop()
        super().closeEvent(event)
