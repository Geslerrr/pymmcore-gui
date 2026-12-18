from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np

if TYPE_CHECKING:
    from useq import MDAEvent, MDASequence

# How often a PL map is saved to disk while it is recorded, in seconds.
FLUSH_INTERVAL_S = 30.0


class HDF5MDAWriter:
    """Incrementally write MDA frames and metadata to one HDF5 file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._file: h5py.File | None = None
        self._data: h5py.Dataset | None = None
        self._valid: h5py.Dataset | None = None
        self._records: h5py.Dataset | None = None
        self._sequence_axes: tuple[str, ...] = ()
        self._grid_map: dict[int, tuple[int, int]] = {}
        self._is_spectral_grid = False
        self._x_coords: h5py.Dataset | None = None
        self._y_coords: h5py.Dataset | None = None

    def sequenceStarted(self, sequence: MDASequence, metadata: dict) -> None:
        """Create datasets from the sequence shape and camera summary metadata."""
        image_info = metadata["image_infos"][0]
        frame_shape = tuple(int(x) for x in image_info["plane_shape"])
        dtype = np.dtype(image_info["dtype"])

        sizes = sequence.sizes
        axes = tuple(
            str(axis)
            for axis in sequence.axis_order
            if int(sizes.get(str(axis), 0)) > 0
        )
        axis_sizes = {str(axis): int(size) for axis, size in sizes.items() if size > 0}
        self._sequence_axes = axes

        self.path.parent.mkdir(parents=True, exist_ok=True)
        h5_file = h5py.File(self.path, "x")
        self._file = h5_file
        entry = h5_file.create_group("entry")
        entry.attrs["schema"] = "pymmcore-gui-mda-hdf5"
        entry.attrs["schema_version"] = "1.0"
        entry.attrs["status"] = "acquiring"

        metadata_group = entry.create_group("metadata")
        metadata_group.create_dataset(
            "summary_json",
            data=json.dumps(metadata, default=_json_default),
            dtype=h5py.string_dtype("utf-8"),
        )
        self._records = metadata_group.create_dataset(
            "frame_records",
            shape=(0,),
            maxshape=(None,),
            chunks=(128,),
            dtype=h5py.string_dtype("utf-8"),
        )

        data_group = entry.create_group("data")
        map_axes: tuple[str, ...] = ()
        shape_axes = axes
        shape = tuple(axis_sizes[axis] for axis in axes) + frame_shape
        valid_shape = tuple(axis_sizes[axis] for axis in axes)

        grid_plan = sequence.grid_plan
        if (
            grid_plan is not None
            and len(frame_shape) == 2
            and frame_shape[0] == 1
            and "g" in axes
        ):
            grid_positions = list(grid_plan)
            if grid_positions and all(
                pos.row is not None and pos.col is not None for pos in grid_positions
            ):
                n_rows = max(int(pos.row) for pos in grid_positions) + 1
                n_columns = max(int(pos.col) for pos in grid_positions) + 1
                self._grid_map = {
                    index: (int(pos.row), int(pos.col))
                    for index, pos in enumerate(grid_positions)
                }
                shape_axes = tuple(
                    replacement
                    for axis in axes
                    for replacement in (
                        ("scan_y", "scan_x") if axis == "g" else (axis,)
                    )
                )
                shape = (
                    *tuple(
                        size
                        for axis in axes
                        for size in (
                            (n_rows, n_columns) if axis == "g" else (axis_sizes[axis],)
                        )
                    ),
                    frame_shape[-1],
                )
                valid_shape = tuple(shape[: len(shape_axes)])
                map_axes = (
                    *tuple(
                        replacement
                        for axis in axes
                        for replacement in (
                            ("scan_y", "scan_x") if axis == "g" else (axis,)
                        )
                    ),
                    "pixel",
                )
                self._is_spectral_grid = True

                axes_group = entry.create_group("axes")
                pixel_axis = axes_group.create_dataset(
                    "pixel", data=np.arange(frame_shape[-1], dtype=np.uint16)
                )
                pixel_axis.attrs["units"] = "pixel"
                x_coords = axes_group.create_dataset(
                    "scan_x_um", shape=(n_columns,), dtype=np.float64, fillvalue=np.nan
                )
                y_coords = axes_group.create_dataset(
                    "scan_y_um", shape=(n_rows,), dtype=np.float64, fillvalue=np.nan
                )
                self._x_coords = x_coords
                self._y_coords = y_coords
                x_coords.attrs["units"] = "um"
                y_coords.attrs["units"] = "um"

        chunks = tuple(1 for _ in shape_axes) + shape[len(shape_axes) :]
        data = data_group.create_dataset(
            "spectra" if self._is_spectral_grid else "frames",
            shape=shape,
            dtype=dtype,
            chunks=chunks or None,
            fillvalue=0,
        )
        self._data = data
        self._valid = data_group.create_dataset(
            "valid",
            shape=valid_shape,
            dtype=np.bool_,
            chunks=tuple(1 for _ in valid_shape) or None,
            fillvalue=False,
        )
        frame_axes = (
            ("y", "pixel")
            if len(frame_shape) == 2 and frame_shape[0] == 1
            else ("y", "x")
            if len(frame_shape) == 2
            else ("y", "x", "component")
        )
        data.attrs["axes"] = json.dumps(map_axes or (*shape_axes, *frame_axes))
        data.attrs["camera_label"] = str(image_info.get("camera_label", ""))

    def frameReady(self, image: np.ndarray, event: MDAEvent, metadata: dict) -> None:
        """Write one frame at the sequence index reported by the MDA event."""
        h5_file = self._file
        data = self._data
        valid = self._valid
        records = self._records
        if h5_file is None or data is None or valid is None or records is None:
            raise RuntimeError("HDF5 writer received a frame before sequenceStarted")

        frame = np.asarray(image)
        if self._is_spectral_grid:
            grid_index = int(event.index["g"])
            row, column = self._grid_map[grid_index]
            data_index = tuple(
                idx
                for axis in self._sequence_axes
                for idx in (
                    (row, column) if axis == "g" else (int(event.index.get(axis, 0)),)
                )
            )
            data[data_index] = frame.reshape(-1)
            valid[data_index] = True
            x_coords = self._x_coords
            y_coords = self._y_coords
            if x_coords is not None and event.x_pos is not None:
                x_coords[column] = event.x_pos
            if y_coords is not None and event.y_pos is not None:
                y_coords[row] = event.y_pos
        else:
            data_index = tuple(
                int(event.index.get(axis, 0)) for axis in self._sequence_axes
            )
            data[data_index] = frame
            valid[data_index] = True

        record = {"index": dict(event.index), "event": event, "metadata": metadata}
        records.resize((len(records) + 1,))
        records[-1] = json.dumps(record, default=_json_default)

    def sequenceCanceled(self, sequence: MDASequence) -> None:
        """Mark canceled acquisitions in the HDF5 metadata."""
        self._close_file(status="canceled")

    def sequenceFinished(self, sequence: MDASequence) -> None:
        """Flush and close the file after the last frame has been delivered."""
        self._close_file()

    def _close_file(self, status: str | None = None) -> None:
        """Flush, annotate, and close the active file if one exists."""
        h5_file = self._file
        if h5_file is not None:
            if status is not None:
                h5_file["entry"].attrs["status"] = status
            elif h5_file["entry"].attrs["status"] == "acquiring":
                h5_file["entry"].attrs["status"] = "complete"
            h5_file.flush()
            h5_file.close()
            self._file = None
            self._data = None
            self._valid = None
            self._records = None


class HDF5PLMapWriter:
    """Append one sample-plane PL map to an HDF5 file.

    What was written is saved to disk every `FLUSH_INTERVAL_S` seconds. If the program
    is stopped from outside, only the spectra since then are lost.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        x_um: np.ndarray,
        y_um: np.ndarray,
        sequence: MDASequence,
        metadata: dict[str, Any],
        magnification: float,
        spectro_start_um: tuple[float, float],
        spectro_shape: tuple[int, int] | None = None,
        inner_name: str = "spectro",
    ) -> None:
        self.path = Path(path)
        self.x_um = np.asarray(x_um, dtype=np.float64)
        self.y_um = np.asarray(y_um, dtype=np.float64)
        self.sequence = sequence
        self.metadata = metadata
        self.magnification = float(magnification)
        self.spectro_start_um = spectro_start_um
        self.spectro_shape = spectro_shape
        # Name of the inner (fine) scan stage: "spectro" or "piezo".
        # `spectro_start_um` / `magnification` are its start and offset divisor.
        self.inner_name = inner_name
        self._file: h5py.File | None = None
        self._map: h5py.Group | None = None
        self._data: h5py.Dataset | None = None
        self._valid: h5py.Dataset | None = None
        self._background_number: h5py.Dataset | None = None
        self._saturated: h5py.Dataset | None = None
        self._records: h5py.Dataset | None = None
        self._wavelengths: np.ndarray | None = None
        self._last_flush = 0.0

    def start(
        self,
        first_spectrum: np.ndarray,
        wavelengths: np.ndarray | None,
        sensitivity: np.ndarray | None = None,
    ) -> None:
        """Create map datasets using the first acquired spectrum's dtype.

        `sensitivity` is stored as `axes/intensity_factor`, one factor per pixel. The
        spectra themselves are not corrected.
        """
        spectrum = _spectrum_vector(first_spectrum)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        h5_file = h5py.File(self.path, "a")
        self._file = h5_file
        self._wavelengths = wavelengths
        entry = h5_file.require_group("entry")
        if "schema" not in entry.attrs:
            entry.attrs["schema"] = "pymmcore-gui-mda-hdf5"
        if "schema_version" not in entry.attrs:
            entry.attrs["schema_version"] = "2.0"
        maps = entry.require_group("maps")
        map_number = 1
        while f"map_{map_number:04d}" in maps:
            map_number += 1
        map_group = maps.create_group(f"map_{map_number:04d}")
        self._map = map_group
        map_group.attrs["status"] = "acquiring"
        map_group.attrs["mode"] = f"sample_{self.inner_name}"
        map_group.attrs["background"] = _latest_matching_background(
            entry, self.spectro_shape, spectrum.size, self.metadata.get("exposure_ms")
        )
        metadata_group = map_group.create_group("metadata")
        metadata_group.create_dataset(
            "summary_json",
            data=json.dumps(self.metadata, default=_json_default),
            dtype=h5py.string_dtype("utf-8"),
        )
        metadata_group.create_dataset(
            "useq_sequence_json",
            data=json.dumps(
                self.sequence.model_dump(mode="json"), default=_json_default
            ),
            dtype=h5py.string_dtype("utf-8"),
        )
        self._records = metadata_group.create_dataset(
            "frame_records",
            shape=(0,),
            maxshape=(None,),
            chunks=(128,),
            dtype=h5py.string_dtype("utf-8"),
        )
        data_group = map_group.create_group("data")
        shape = (self.y_um.size, self.x_um.size, spectrum.size)
        data = data_group.create_dataset(
            "spectra",
            shape=shape,
            dtype=spectrum.dtype,
            chunks=(1, 1, spectrum.size),
            fillvalue=0,
        )
        self._data = data
        data.attrs["axes"] = json.dumps(["y", "x", "wavelength"])
        self._valid = data_group.create_dataset(
            "valid",
            shape=shape[:-1],
            dtype=np.bool_,
            chunks=(1, 1),
            fillvalue=False,
        )
        # Row of `entry/backgrounds/background_NNNN/data/spectra` to subtract
        # from each map point (-1 where no spectrum was written).
        self._background_number = data_group.create_dataset(
            "background_number",
            shape=shape[:-1],
            dtype=np.int32,
            chunks=(1, 1),
            fillvalue=-1,
        )
        # Spectra whose strongest peak is cut off, because the spectrometer was full
        self._saturated = data_group.create_dataset(
            "saturated",
            shape=shape[:-1],
            dtype=np.bool_,
            chunks=(1, 1),
            fillvalue=False,
        )
        axes = map_group.create_group("axes")
        for name, coords in (("x_um", self.x_um), ("y_um", self.y_um)):
            dataset = axes.create_dataset(name, data=coords)
            dataset.attrs["units"] = "um"
        _create_spectral_axis(axes, wavelengths, spectrum.size)
        if sensitivity is not None:
            factor = axes.create_dataset("intensity_factor", data=sensitivity)
            factor.attrs["usage"] = "corrected = (spectra - background) * factor"
        self._flush()

    def write(
        self,
        spectrum: np.ndarray,
        *,
        sample_index: tuple[int, int],
        spectro_index: tuple[int, int],
        sample_position: tuple[float, float],
        spectro_position: tuple[float, float],
        event: MDAEvent,
        background_index: tuple[int, int] | None = None,
        saturated: bool = False,
    ) -> None:
        """Write a spectrum and its dual-stage coordinates.

        `spectro_index` / `spectro_position` refer to the inner scan stage.
        `background_index` is the spectro grid index whose background applies;
        it defaults to `spectro_index`.  `saturated` tells whether the spectrometer
        was full in any of the scans.
        """
        if self._data is None or self._valid is None or self._records is None:
            raise RuntimeError("PL map writer has not been started")
        vector = _spectrum_vector(spectrum)
        position = tuple(
            sample_position[axis]
            + (spectro_position[axis] - self.spectro_start_um[axis])
            / self.magnification
            for axis in (0, 1)
        )
        xi = int(np.argmin(np.abs(self.x_um - position[0])))
        yi = int(np.argmin(np.abs(self.y_um - position[1])))
        x_matches = np.isclose(self.x_um[xi], position[0], atol=1e-8, rtol=0)
        y_matches = np.isclose(self.y_um[yi], position[1], atol=1e-8, rtol=0)
        if not x_matches or not y_matches:
            raise ValueError(
                f"Combined sample-plane position {position} is not on the output grid"
            )
        index = (yi, xi)
        self._data[index] = vector
        self._valid[index] = True
        number = (
            background_number(
                spectro_index if background_index is None else background_index,
                self.spectro_shape,
            )
            if self.spectro_shape is not None
            else -1
        )
        if self._background_number is not None:
            self._background_number[index] = number
        if self._saturated is not None:
            self._saturated[index] = saturated
        record = {
            "index": dict(event.index),
            "background_number": number,
            "saturated": saturated,
            "event": event,
            "sample_position_um": sample_position,
            f"{self.inner_name}_position_um": spectro_position,
            "sample_plane_position_um": position,
        }
        self._records.resize((len(self._records) + 1,))
        self._records[-1] = json.dumps(record, default=_json_default)
        if time.monotonic() - self._last_flush > FLUSH_INTERVAL_S:
            self._flush()

    def _flush(self) -> None:
        """Save everything to disk, so that it can be read after a crash."""
        if self._file is not None:
            self._file.flush()
        self._last_flush = time.monotonic()

    def close(self, status: str = "complete", error: str | None = None) -> None:
        """Flush and close the map file with its final acquisition status."""
        if self._file is None:
            return
        if self._map is not None:
            self._map.attrs["status"] = status
            if error:
                self._map.attrs["error"] = error
        self._file.flush()
        self._file.close()
        self._file = None
        self._map = None
        self._data = None
        self._valid = None
        self._background_number = None
        self._saturated = None
        self._records = None


class HDF5PLBackgroundWriter:
    """Append one set of per-spectro-position background spectra to an HDF5 file.

    Row `n` of `data/spectra` is the background for spectro grid index
    `(y, x)` with `n == background_number((y, x), spectro_shape)`.  PL maps in
    the same file store that number for every map point.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        spectro_shape: tuple[int, int],
        metadata: dict[str, Any],
    ) -> None:
        self.path = Path(path)
        self.spectro_shape = (int(spectro_shape[0]), int(spectro_shape[1]))
        self.metadata = metadata
        self._file: h5py.File | None = None
        self._group: h5py.Group | None = None
        self._data: h5py.Dataset | None = None
        self._valid: h5py.Dataset | None = None
        self._positions: h5py.Dataset | None = None

    def start(self, first_spectrum: np.ndarray, wavelengths: np.ndarray | None) -> None:
        """Create background datasets using the first spectrum's shape and dtype."""
        spectrum = _spectrum_vector(first_spectrum)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        h5_file = h5py.File(self.path, "a")
        self._file = h5_file
        entry = h5_file.require_group("entry")
        if "schema" not in entry.attrs:
            entry.attrs["schema"] = "pymmcore-gui-mda-hdf5"
        if "schema_version" not in entry.attrs:
            entry.attrs["schema_version"] = "2.0"
        backgrounds = entry.require_group("backgrounds")
        number = 1
        while f"background_{number:04d}" in backgrounds:
            number += 1
        group = backgrounds.create_group(f"background_{number:04d}")
        self._group = group
        group.attrs["status"] = "acquiring"
        group.attrs["spectro_shape_yx"] = self.spectro_shape
        group.create_group("metadata").create_dataset(
            "summary_json",
            data=json.dumps(self.metadata, default=_json_default),
            dtype=h5py.string_dtype("utf-8"),
        )
        rows, columns = self.spectro_shape
        count = rows * columns
        data_group = group.create_group("data")
        data = data_group.create_dataset(
            "spectra",
            shape=(count, spectrum.size),
            dtype=spectrum.dtype,
            chunks=(1, spectrum.size),
            fillvalue=0,
        )
        self._data = data
        data.attrs["axes"] = json.dumps(["background_number", "wavelength"])
        self._valid = data_group.create_dataset(
            "valid", shape=(count,), dtype=np.bool_, fillvalue=False
        )
        data_group.create_dataset("number", data=np.arange(count, dtype=np.int32))
        spectro_index = data_group.create_dataset(
            "spectro_index",
            data=np.array(
                [(y, x) for y in range(rows) for x in range(columns)], dtype=np.int32
            ).reshape(count, 2),
        )
        spectro_index.attrs["axes"] = json.dumps(["y", "x"])
        self._positions = data_group.create_dataset(
            "spectro_position_um",
            shape=(count, 2),
            dtype=np.float64,
            fillvalue=np.nan,
        )
        self._positions.attrs["axes"] = json.dumps(["x", "y"])
        self._positions.attrs["units"] = "um"
        _create_spectral_axis(group.create_group("axes"), wavelengths, spectrum.size)

    def write(
        self,
        spectrum: np.ndarray,
        *,
        spectro_index: tuple[int, int],
        spectro_position: tuple[float, float],
    ) -> int:
        """Write one background spectrum and return its background number."""
        if self._data is None or self._valid is None or self._positions is None:
            raise RuntimeError("PL background writer has not been started")
        number = background_number(spectro_index, self.spectro_shape)
        self._data[number] = _spectrum_vector(spectrum)
        self._positions[number] = spectro_position
        self._valid[number] = True
        return number

    def close(self, status: str = "complete", error: str | None = None) -> None:
        """Flush and close the file with the final acquisition status."""
        if self._file is None:
            return
        if self._group is not None:
            self._group.attrs["status"] = status
            if error:
                self._group.attrs["error"] = error
        self._file.flush()
        self._file.close()
        self._file = None
        self._group = None
        self._data = None
        self._valid = None
        self._positions = None


class HDF5SweepWriter:
    """Append one stage sweep of spectra to an HDF5 file.

    Stored like the PL maps and backgrounds, under `entry/sweeps/sweep_NNNN`:

    - `data/spectra` (step, wavelength): one spectrum per sweep step
    - `data/valid` (step,): True where a spectrum was written
    - `data/position_um` (step,): the stage position read back at each step
    - `axes/position_um` (step,): the planned stage positions
    - `axes/wavelength_nm`, or `axes/pixel` without a matching calibration
    - `metadata/summary_json`, plus one JSON `metadata/frame_records` entry per step

    The group's `status` attribute ends as complete, canceled, failed, or
    stage_limit (the stage couldn't reach the next position). For the last two,
    the `error` attribute says why.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        positions_um: np.ndarray | list[float],
        metadata: dict[str, Any],
    ) -> None:
        self.path = Path(path)
        self.positions_um = np.asarray(positions_um, dtype=np.float64)
        self.metadata = metadata
        self._file: h5py.File | None = None
        self._group: h5py.Group | None = None
        self._data: h5py.Dataset | None = None
        self._valid: h5py.Dataset | None = None
        self._positions: h5py.Dataset | None = None
        self._records: h5py.Dataset | None = None

    def start(self, first_spectrum: np.ndarray, wavelengths: np.ndarray | None) -> None:
        """Create the sweep datasets using the first spectrum's size and dtype."""
        spectrum = _spectrum_vector(first_spectrum)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        h5_file = h5py.File(self.path, "a")
        self._file = h5_file
        entry = h5_file.require_group("entry")
        if "schema" not in entry.attrs:
            entry.attrs["schema"] = "pymmcore-gui-mda-hdf5"
        if "schema_version" not in entry.attrs:
            entry.attrs["schema_version"] = "2.0"
        sweeps = entry.require_group("sweeps")
        number = 1
        while f"sweep_{number:04d}" in sweeps:
            number += 1
        group = sweeps.create_group(f"sweep_{number:04d}")
        self._group = group
        group.attrs["status"] = "acquiring"
        group.attrs["mode"] = "stage_sweep"
        metadata_group = group.create_group("metadata")
        metadata_group.create_dataset(
            "summary_json",
            data=json.dumps(self.metadata, default=_json_default),
            dtype=h5py.string_dtype("utf-8"),
        )
        self._records = metadata_group.create_dataset(
            "frame_records",
            shape=(0,),
            maxshape=(None,),
            chunks=(128,),
            dtype=h5py.string_dtype("utf-8"),
        )
        count = self.positions_um.size
        data_group = group.create_group("data")
        data = data_group.create_dataset(
            "spectra",
            shape=(count, spectrum.size),
            dtype=spectrum.dtype,
            chunks=(1, spectrum.size),
            fillvalue=0,
        )
        self._data = data
        data.attrs["axes"] = json.dumps(["step", "wavelength"])
        self._valid = data_group.create_dataset(
            "valid", shape=(count,), dtype=np.bool_, fillvalue=False
        )
        self._positions = data_group.create_dataset(
            "position_um", shape=(count,), dtype=np.float64, fillvalue=np.nan
        )
        self._positions.attrs["units"] = "um"
        axes = group.create_group("axes")
        planned = axes.create_dataset("position_um", data=self.positions_um)
        planned.attrs["units"] = "um"
        _create_spectral_axis(axes, wavelengths, spectrum.size)

    def write(
        self,
        spectrum: np.ndarray,
        *,
        step: int,
        position_um: float,
        record: dict[str, Any] | None = None,
    ) -> None:
        """Write the spectrum of one step, with extra details in `record`."""
        if (
            self._file is None
            or self._data is None
            or self._valid is None
            or self._positions is None
            or self._records is None
        ):
            raise RuntimeError("Sweep writer has not been started")
        self._data[step] = _spectrum_vector(spectrum)
        self._positions[step] = position_um
        self._valid[step] = True
        details = {"step": step, "position_um": position_um, **(record or {})}
        self._records.resize((len(self._records) + 1,))
        self._records[-1] = json.dumps(details, default=_json_default)
        self._file.flush()  # a sweep is slow: keep the steps so far if the app quits

    def close(self, status: str = "complete", error: str | None = None) -> None:
        """Flush and close the file with the final acquisition status."""
        if self._file is None:
            return
        if self._group is not None:
            self._group.attrs["status"] = status
            if error:
                self._group.attrs["error"] = error
        self._file.flush()
        self._file.close()
        self._file = None
        self._group = None
        self._data = None
        self._valid = None
        self._positions = None
        self._records = None


def background_number(
    spectro_index: tuple[int, int], spectro_shape: tuple[int, int]
) -> int:
    """Return the row-major background number of a spectro grid index (y, x)."""
    y_index, x_index = int(spectro_index[0]), int(spectro_index[1])
    rows, columns = int(spectro_shape[0]), int(spectro_shape[1])
    if not (0 <= y_index < rows and 0 <= x_index < columns):
        raise ValueError(
            f"Spectro index {(y_index, x_index)} is outside grid {(rows, columns)}"
        )
    return y_index * columns + x_index


def _latest_matching_background(
    entry: h5py.Group,
    spectro_shape: tuple[int, int] | None,
    n_pixels: int,
    exposure_ms: float | None = None,
) -> str:
    """Return the path of the newest complete background fitting this map, or ''.

    One with the same integration time is preferred. If there is none, the newest one
    with any other integration time is returned.
    """
    backgrounds = entry.get("backgrounds")
    if backgrounds is None or spectro_shape is None:
        return ""
    other = ""
    expected = (int(spectro_shape[0]) * int(spectro_shape[1]), int(n_pixels))
    for name in sorted(backgrounds, reverse=True):
        group = backgrounds[name]
        spectra = group.get("data/spectra")
        shape_attr = group.attrs.get("spectro_shape_yx")
        if (
            group.attrs.get("status") == "complete"
            and spectra is not None
            and spectra.shape == expected
            and shape_attr is not None
            and tuple(int(v) for v in shape_attr) == tuple(spectro_shape)
        ):
            if exposure_ms is None or _has_exposure(group, exposure_ms):
                return str(group.name)
            other = other or str(group.name)
    return other


def _has_exposure(group: h5py.Group, exposure_ms: float) -> bool:
    """Return whether a background was recorded with an integration time."""
    try:
        exposure = json.loads(group["metadata/summary_json"][()])["exposure_ms"]
        return math.isclose(exposure, exposure_ms, rel_tol=1e-6)
    except (KeyError, TypeError, ValueError):
        return False


def _create_spectral_axis(
    axes: h5py.Group, wavelengths: np.ndarray | None, n_pixels: int
) -> None:
    """Store the calibrated wavelength axis, or a pixel axis when uncalibrated."""
    calibrated = wavelengths is not None and wavelengths.size == n_pixels
    axis_name = "wavelength_nm" if calibrated else "pixel"
    axis_values = wavelengths if calibrated else np.arange(n_pixels)
    dataset = axes.create_dataset(axis_name, data=axis_values)
    dataset.attrs["units"] = "nm" if calibrated else "pixel"


def _spectrum_vector(image: np.ndarray) -> np.ndarray:
    """Validate and flatten a single-row spectrometer image."""
    array = np.asarray(image)
    if array.ndim == 2 and array.shape[0] == 1:
        return array[0]
    if array.ndim == 1:
        return array
    raise ValueError(f"Expected a one-row spectrum; received image shape {array.shape}")


def _json_default(value: Any) -> Any:
    """Convert common NumPy and useq metadata values to JSON-compatible values."""
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return str(value)
