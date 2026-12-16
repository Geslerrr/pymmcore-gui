from __future__ import annotations

import json
import logging
import math
import re
import threading
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, get_args

import numpy as np
from pymmcore_plus import CMMCorePlus, DeviceType
from useq import GridWidthHeight, MDAEvent, MDASequence

from pymmcore_gui import _wavelength_calibration
from pymmcore_gui._hdf5_writer import HDF5PLBackgroundWriter, HDF5PLMapWriter
from pymmcore_gui._qt.QtCore import QThread, QTimer, Signal
from pymmcore_gui._qt.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from pymmcore_gui._settings import Settings, settings_events
from pymmcore_gui._stage_guard import GuardedCore
from pymmcore_gui.widgets.CustomWidgets._pl_stages import (
    PL_STAGES_GROUP,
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

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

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


def _acquire_spectrum(mmc: CMMCorePlus, integrated_scans: int) -> np.ndarray:
    """Snap and sum `integrated_scans` spectra at the current positions."""
    spectrum_sum: np.ndarray | None = None
    for _ in range(max(1, integrated_scans)):
        mmc.snapImage()
        frame = np.asarray(mmc.getImage(), dtype=np.float64)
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
                    return str(mmc.getStateLabel(device, int(value)))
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


def _excitation_properties(mmc: CMMCorePlus, device: str) -> tuple[dict[str, str], str]:
    """Snapshot excitation device properties and return its configured power."""
    properties: dict[str, str] = {}
    for name in mmc.getDevicePropertyNames(device):
        key = str(name)
        properties[key] = str(mmc.getProperty(device, key))
    power_property = _EXCITATION_POWER_PROPERTY.casefold()
    power = next(
        (
            value
            for name, value in properties.items()
            if name.casefold() == power_property
        ),
        None,
    )
    if power is None:
        raise ValueError(
            f"Excitation device {device!r} has no "
            f"{_EXCITATION_POWER_PROPERTY!r} property"
        )
    return properties, power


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
            properties, power = _excitation_properties(mmc, excitation)
            power_property = next(
                name
                for name in properties
                if name.casefold() == _EXCITATION_POWER_PROPERTY.casefold()
            )
            dark = _DarkExcitation(mmc, excitation, power_property)
            dark.apply(power)
        mmc.setProperty(camera, "DarkCorrection", "On")  # returns once it is recorded
    except Exception as exc:
        errors.append(str(exc))
    finally:
        if dark is not None:
            errors += dark.restore()
    return "; ".join(errors)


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
        sample_xy = mmc.getXYPosition(cfg.sample_stage)
        sample_center = (float(sample_xy[0]), float(sample_xy[1]))
    else:
        # The sample stage stays put; its position is only recorded.
        fixed_xy = (
            _optional_xy(mmc, cfg.sample_stage)
            if cfg.sample_stage != inner_stage
            else None
        )
        sample_center = fixed_xy if fixed_xy is not None else (0.0, 0.0)
    inner_xy = mmc.getXYPosition(inner_stage)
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

    def check(self, corners: list[tuple[float, float]]) -> None:
        """Raise ValueError if the focus is out of reach anywhere on the map."""
        low, high = self._tilt.piezo_z_range_um
        heights = [self._tilt.plane.z(x, y) for x, y in corners]
        if min(heights) < low - 1e-6 or max(heights) > high + 1e-6:
            raise ValueError(
                f"The tilt correction needs piezo Z positions from {min(heights):.2f} "
                f"to {max(heights):.2f} µm, outside its range of {low:g} to {high:g} "
                "µm. Check the tilt again"
            )

    def move(self, position: tuple[float, float]) -> float:
        """Focus at a sample-plane position. Return the piezo Z position."""
        z = self._tilt.plane.z(*position)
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


class _PLMapWorker(QThread):
    """Acquire a two-stage PL scan and write its sample-plane map."""

    progressChanged = Signal(int, int)
    statusChanged = Signal(str)
    failed = Signal(str)
    warning = Signal(str)

    def __init__(self, mmc: CMMCorePlus, config: PLMapConfig) -> None:
        super().__init__()
        self._mmc = mmc
        self._config = config
        self._cancel = threading.Event()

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
                focus.check(plan.corners())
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
                    sample_mover.move(sample_px, sample_py)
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
                    spectrum_sum = _acquire_spectrum(self._mmc, integrated_scans)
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
                    )
                    done += 1
                    self.progressChanged.emit(done, total)
                if current_status == "canceled":
                    break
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
            power_property = next(
                name
                for name in excitation_properties
                if name.casefold() == _EXCITATION_POWER_PROPERTY.casefold()
            )
            integrated_scans = max(1, int(cfg.integrated_scans))
            piezo_mode = cfg.uses_piezo
            points: list[tuple[int, int, float, float]]
            if piezo_mode:
                position = _optional_xy(self._mmc, cfg.spectro_stage)
                x0, y0 = position if position is not None else (math.nan, math.nan)
                points = [(0, 0, x0, y0)]
                spectro_shape = (1, 1)
            else:
                spectro_xy = self._mmc.getXYPosition(cfg.spectro_stage)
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
        center: tuple[float, float] | None = None
        mover = StageMover(
            mmc,
            cfg.sample_stage,
            take_up_um=cfg.sample_area.take_up_um,
            approach=cfg.sample_area.approach,
        )
        try:
            plan = _plan_scan(mmc, cfg)
            low, high, _ = piezo_z_range(mmc, cfg.piezo_z_stage, self._z_range_fallback)
            mmc.setExposure(cfg.exposure_ms)
            check = TiltCheck(
                TiltStages(
                    move_xy=mover.move,
                    get_piezo_z=lambda: float(mmc.getPosition(cfg.piezo_z_stage)),
                    move_piezo_z=lambda z: move_z(
                        mmc, cfg.piezo_z_stage, z, stepper=False
                    ),
                    get_focus_z=lambda: float(mmc.getPosition(cfg.focus_z_stage)),
                    move_focus_z=lambda z: move_z(
                        mmc, cfg.focus_z_stage, z, stepper=True
                    ),
                    measure=lambda: float(
                        _acquire_spectrum(mmc, cfg.integrated_scans).sum()
                    ),
                ),
                points=check_points(plan.sample_x, plan.sample_y, self._pattern),
                corners=plan.corners(),
                center=plan.sample_center,
                z_range=(low, high),
                sweep_step_um=self._sweep_step,
                focus_sign=focus_direction(mmc, cfg.piezo_z_stage, cfg.focus_z_stage),
                progress=self.progressChanged.emit,
                canceled=self._cancel.is_set,
            )
            center = plan.sample_center
            result = check.run()
        except TiltCheckCanceled:
            status = "canceled"
        except Exception as exc:
            status = "error"
            self.failed.emit(str(exc))
        finally:
            if center is not None:
                try:
                    mover.move(*center)
                except Exception as exc:
                    # A map must not start around the wrong position.
                    logger.exception("Could not return the sample stage")
                    if status != "error":
                        status = "error"
                        self.failed.emit(str(exc))
            if result is not None and status == "complete":
                self.checked.emit(result)
            self.statusChanged.emit(status)


PARAMETERS_FORMAT = "pymmcore-gui/pl-map-parameters"
PARAMETERS_VERSION = 1
_ANCHORS: tuple[str, ...] = get_args(Anchor)
_MODES: tuple[str, ...] = get_args(MapMode)
_SCAN_KEYS = ("sample_scan", "spectro_scan", "piezo_scan")
_TEXT_KEYS = ("excitation_device", "sample_name", "note", "output_path")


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
    if "tilt_correction" in data:
        if not isinstance(data["tilt_correction"], bool):
            raise ValueError("tilt_correction must be true or false")
        result["tilt_correction"] = data["tilt_correction"]
    if "focus_sweep_step_um" in data:
        result["focus_sweep_step_um"] = _positive_number(
            data["focus_sweep_step_um"], "focus_sweep_step_um"
        )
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


_Worker = _PLMapWorker | _PLBackgroundWorker | _PLTiltCheckWorker


class PLMappingWidget(QWidget):
    """Configure and run nested Sample/Spectro photoluminescence mapping."""

    def __init__(
        self,
        *,
        parent: QWidget | None = None,
        mmcore: CMMCorePlus | None = None,
    ) -> None:
        super().__init__(parent)
        self._mmc = mmcore or CMMCorePlus.instance()
        self._worker: _Worker | None = None
        # Last tilt check and what it was made for (see `_tilt_key`).
        self._tilt: tuple[tuple[object, ...], TiltResult] | None = None
        self._tilt_key_pending: tuple[object, ...] = ()
        # Map to start once the running tilt check is complete.
        self._map_after_check: PLMapConfig | None = None
        self._task = "Mapping"
        self._warning = ""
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
        self.excitation = QComboBox(self)
        self.sample_name = QLineEdit(self)
        self.sample_name.setPlaceholderText("P2137")
        self.exposure = QDoubleSpinBox(self)
        self.exposure.setRange(0.001, 1_000_000.0)
        self.exposure.setDecimals(2)
        self.exposure.setValue(float(self._mmc.getExposure()))
        self.exposure.setSuffix(" ms")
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
        layout.addWidget(self.tilt_group)
        layout.addLayout(form)
        layout.addLayout(buttons)
        layout.addWidget(self.progress)
        layout.addWidget(self.status)

        self.browse_button.clicked.connect(self._choose_path)
        self.start_button.clicked.connect(self.start_mapping)
        self.background_button.clicked.connect(self.get_background)
        self.tilt_group.check_button.clicked.connect(lambda: self.check_tilt())
        self.cancel_button.clicked.connect(self.cancel_mapping)
        self.import_button.clicked.connect(lambda: self.import_parameters())
        self.export_button.clicked.connect(lambda: self.export_parameters())
        self.mode.currentIndexChanged.connect(self._on_mode_changed)
        self._on_mode_changed()
        # Excitation device to select once it is loaded.
        self._preferred_excitation = ""
        self.excitation.activated.connect(self._on_excitation_chosen)
        self._mmc.events.systemConfigurationLoaded.connect(self.refresh_devices)
        self._mmc.events.configDefined.connect(self._on_config_changed)
        self._mmc.events.configDeleted.connect(self._on_config_changed)
        self._mmc.events.configGroupDeleted.connect(self._on_config_changed)
        settings_events().changed.connect(self._on_settings_changed)
        self.refresh_devices()

        # Parameters persist between sessions: the settings are updated on every
        # change and written to disk shortly after the last one.
        self._flush_timer = QTimer(self)
        self._flush_timer.setSingleShot(True)
        self._flush_timer.setInterval(500)
        self._flush_timer.timeout.connect(lambda: Settings.instance().flush())
        self._restoring = True
        try:
            self._load_startup_parameters()
        finally:
            self._restoring = False
        self.mode.currentIndexChanged.connect(self._remember_parameters)
        for group in (
            self.sample_group,
            self.spectro_group,
            self.piezo_group,
            self.tilt_group,
        ):
            group.changed.connect(self._remember_parameters)
        self.exposure.valueChanged.connect(self._remember_parameters)
        self.integrated_scans.valueChanged.connect(self._remember_parameters)
        self.sample_name.textChanged.connect(self._remember_parameters)
        self.note.textChanged.connect(self._remember_parameters)
        self.path.textChanged.connect(self._remember_parameters)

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
        """Read which stages to use from the config file and show them."""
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

    @staticmethod
    def _z_range_fallback() -> tuple[float, float]:
        settings = Settings.instance()
        return (settings.pl_map_piezo_z_min_um, settings.pl_map_piezo_z_max_um)

    def _on_config_changed(self, group: str, *_: object) -> None:
        if group == PL_STAGES_GROUP:
            self.refresh_stages()

    def _on_settings_changed(self, names: frozenset[str]) -> None:
        prefixes = ("pl_map_tilt", "pl_map_piezo", "protected_z_stage")
        if any(name.startswith(prefixes) for name in names):
            self.refresh_stages()

    def _on_excitation_chosen(self, *_: object) -> None:
        self._preferred_excitation = self.excitation.currentText()
        self._remember_parameters()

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
        # A single piezo scan is too small for the tilt to matter.
        self.tilt_group.setVisible(mode != "piezo_only")
        self.background_button.setToolTip(
            "Take one background spectrum at the current Spectro position with "
            "the excitation switched off (background number 0)"
            if piezo
            else "Scan only the Spectro stage with the excitation switched off "
            "and save one numbered background spectrum per Spectro position"
        )

    def _choose_path(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save PL map", self.path.text(), "HDF5 files (*.h5)"
        )
        if path:
            self.path.setText(path)

    def _configuration(self, *, acquire: bool = True) -> PLMapConfig:
        """Return the current settings. Raise ValueError if they are not complete.

        If not `acquire`, what is needed only to save spectra may be missing.
        """
        mode = self.current_mode()
        stages = read_pl_stages(self._mmc)
        if mode == "spectro":
            stages.require("sample_xy", "spectro_xy")
        elif mode == "piezo":
            stages.require("sample_xy", "piezo_xy")
        else:
            stages.require("piezo_xy")
        if acquire and not self.excitation.currentText():
            raise ValueError("Select an excitation device")
        output = self.path.text().strip()
        if acquire and not output:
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
        return (
            self.tilt_group.enabled.isChecked() and self.current_mode() != "piezo_only"
        )

    def start_mapping(self) -> None:
        """Validate settings and begin a background acquisition."""
        try:
            config = self._configuration()
            if self._uses_tilt():
                tilt = self._valid_tilt(config)
                if tilt is None:
                    self._start_tilt_check(config)
                    self._map_after_check = config
                    return
                config = replace(config, tilt=tilt)
        except (ValueError, FileExistsError) as exc:
            self.status.setText(str(exc))
            return
        self._start_map(config)

    def _start_map(self, config: PLMapConfig) -> None:
        self._start_worker(_PLMapWorker(self._mmc, config), config, "Mapping")

    def check_tilt(self) -> None:
        """Measure the tilt of the sample over the scan area."""
        try:
            self._start_tilt_check(self._configuration(acquire=False))
        except ValueError as exc:
            self.status.setText(str(exc))

    def _start_tilt_check(self, config: PLMapConfig) -> None:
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
        self._map_after_check = None
        self._tilt = None
        self._tilt_key_pending = self._tilt_key(config)
        self.refresh_stages()
        self.tilt_group.result.setText("Checking…")
        self._start_worker(worker, config, "Tilt check")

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

    def _valid_tilt(self, config: PLMapConfig) -> TiltResult | None:
        """Return the last tilt check if it still applies, else None."""
        if self._tilt is None or self._tilt[0] != self._tilt_key(config):
            return None
        result = self._tilt[1]
        x, y = self._mmc.getXYPosition(config.sample_stage)
        moved = max(abs(x - result.center_um[0]), abs(y - result.center_um[1]))
        refocused = abs(self._mmc.getPosition(config.focus_z_stage) - result.focus_z_um)
        if moved > POSITION_TOLERANCE_UM or refocused > STILL_UM:
            return None
        return result

    def _on_tilt_checked(self, result: TiltResult) -> None:
        self._tilt = (self._tilt_key_pending, result)
        self.tilt_group.result.setText(result.describe())

    def get_background(self) -> None:
        """Acquire one background spectrum per Spectro stage position."""
        try:
            config = self._configuration()
        except (ValueError, FileExistsError) as exc:
            self.status.setText(str(exc))
            return
        self._start_worker(_PLBackgroundWorker(self._mmc, config), config, "Background")

    def _start_worker(
        self,
        worker: _Worker,
        config: PLMapConfig,
        task: str,
    ) -> None:
        if self._worker is not None:
            # It may still be in the last lines of its run method.
            self._worker.wait()
        if not isinstance(worker, _PLTiltCheckWorker):
            self.path.setText(str(config.output_path))
        self.progress.setValue(0)
        worker.progressChanged.connect(self._on_progress)
        worker.failed.connect(self._on_failed)
        worker.statusChanged.connect(self._on_finished)
        if isinstance(worker, _PLMapWorker):
            worker.warning.connect(self._on_warning)
        self._warning = ""
        self._worker = worker
        self._task = task
        self._set_acquiring(True)
        self.status.setText(f"{task} in progress")
        worker.start()

    def cancel_mapping(self) -> None:
        """Request cancellation between stage positions."""
        self._map_after_check = None
        if self._worker is not None:
            self._worker.cancel()
            self.status.setText("Canceling after the current spectrum")

    def _on_progress(self, done: int, total: int) -> None:
        self.progress.setMaximum(total)
        self.progress.setValue(done)

    def _on_warning(self, message: str) -> None:
        self._warning = message
        self.status.setText(f"{self._task} in progress. Warning: {message}")

    def _on_finished(self, status: str) -> None:
        self._set_acquiring(False)
        suffix = f" (warning: {self._warning})" if self._warning else ""
        if status == "complete":
            self.status.setText(f"{self._task} complete{suffix}")
        elif status == "canceled":
            self.status.setText(f"{self._task} canceled{suffix}")
        elif status == "error" and not self.status.text().startswith("Error:"):
            self.status.setText(f"{self._task} failed")
        if self._task == "Tilt check" and self._tilt is None:
            self.tilt_group.result.setText("Not checked")
        pending, self._map_after_check = self._map_after_check, None
        if pending is not None and status == "complete" and self._tilt is not None:
            self._start_map(replace(pending, tilt=self._tilt[1]))

    def _on_failed(self, message: str) -> None:
        self.status.setText(f"Error: {message}")

    def _set_acquiring(self, acquiring: bool) -> None:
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
        ):
            group.setEnabled(not acquiring)
        self.excitation.setEnabled(not acquiring)
        self.sample_name.setEnabled(not acquiring)
        self.exposure.setEnabled(not acquiring)
        self.integrated_scans.setEnabled(not acquiring)
        self.note.setEnabled(not acquiring)
        self.path.setEnabled(not acquiring)
        self.browse_button.setEnabled(not acquiring)

    def closeEvent(self, event: QCloseEvent) -> None:
        self._flush_parameters()
        self._map_after_check = None
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait()
        super().closeEvent(event)
