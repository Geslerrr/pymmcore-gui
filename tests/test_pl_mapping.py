from __future__ import annotations

import json
from typing import TYPE_CHECKING

import h5py
import numpy as np
from pymmcore_plus import DeviceType
from useq import MDAEvent, MDASequence

from pymmcore_gui._hdf5_writer import HDF5PLMapWriter
from pymmcore_gui.widgets._pl_mapping import (
    PLMapConfig,
    PLMappingWidget,
    ScanArea,
    _combined_sample_axes,
    _objective_magnification,
    _PLMapWorker,
    _scan_order,
    build_mda_sequence,
    scan_axes,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def test_scan_axes_center_and_corner_include_endpoint() -> None:
    centered = ScanArea(5, 4, 2, "Center")
    x_axis, y_axis = scan_axes(centered, (10, 20))
    np.testing.assert_allclose(x_axis, [7.5, 9.5, 11.5, 12.5])
    np.testing.assert_allclose(y_axis, [18, 20, 22])

    corner = ScanArea(5, 4, 2, "Upper right")
    x_axis, y_axis = scan_axes(corner, (10, 20))
    np.testing.assert_allclose(x_axis, [5, 7, 9, 10])
    np.testing.assert_allclose(y_axis, [16, 18, 20])
    path = list(_scan_order(x_axis, y_axis, corner.anchor))
    assert path[0] == (2, 3, 10.0, 20.0)
    assert path[4] == (1, 0, 5.0, 18.0)


def test_objective_magnification_accepts_x_on_either_side() -> None:
    core = _FakeCore()
    core.getCurrentConfig = lambda _group: "X100 objective"  # type: ignore[method-assign]
    assert _objective_magnification(core) == 100
    core.getCurrentConfig = lambda _group: "Nikon objective 100X"  # type: ignore[method-assign]
    assert _objective_magnification(core) == 100


def test_pl_map_writer_stores_flat_axes_and_appends_maps(tmp_path: Path) -> None:
    path = tmp_path / "pl-map.h5"
    config = PLMapConfig(
        "Sample",
        "Spectro",
        ScanArea(1, 1, 1, "Center"),
        ScanArea(1, 1, 1, "Center"),
        20,
        "Excitation",
        path,
    )
    sequence = build_mda_sequence(config, (2, 2), (2, 2))
    assert isinstance(sequence, MDASequence)
    writer = HDF5PLMapWriter(
        path,
        x_um=np.array([0, 1]),
        y_um=np.array([2, 3]),
        sequence=sequence,
        metadata={"excitation_device": "Excitation", "objective_magnification": 100},
        magnification=100,
        spectro_start_um=(5, 6),
    )
    writer.start(np.zeros((1, 3), dtype=np.uint16), np.array([500, 501, 502]))
    writer.write(
        np.array([[11, 12, 13]], dtype=np.uint16),
        sample_index=(1, 0),
        spectro_index=(0, 1),
        sample_position=(1, 3),
        spectro_position=(5, 6),
        event=MDAEvent(
            index={"sample_y": 1, "sample_x": 0, "spectro_y": 0, "spectro_x": 1},
            exposure=20,
            metadata={"sample_position_um": (1, 3), "spectro_position_um": (5, 6)},
        ),
    )
    writer.close()

    with h5py.File(path, "r") as h5_file:
        spectra = h5_file["entry/maps/map_0001/data/spectra"]
        assert spectra.shape == (2, 2, 3)
        assert spectra.dtype == np.dtype("uint16")
        assert json.loads(spectra.attrs["axes"]) == [
            "y",
            "x",
            "wavelength",
        ]
        np.testing.assert_array_equal(spectra[1, 1], [11, 12, 13])
        assert h5_file["entry/maps/map_0001/data/valid"][1, 1]
        np.testing.assert_array_equal(
            h5_file["entry/maps/map_0001/axes/wavelength_nm"], [500, 501, 502]
        )
        assert h5_file["entry/maps/map_0001/axes/x_um"].attrs["units"] == "um"
        record = json.loads(h5_file["entry/maps/map_0001/metadata/frame_records"][0])
        assert record["sample_position_um"] == [1, 3]
        assert record["sample_plane_position_um"] == [1, 3]
        assert record["event"]["exposure"] == 20
        assert record["event"]["metadata"]["spectro_position_um"] == [5, 6]
        sequence_metadata = json.loads(
            h5_file["entry/maps/map_0001/metadata/useq_sequence_json"][()]
        )
        assert (
            sequence_metadata["metadata"]["pymmcore_gui"]["excitation_device"]
            == "Excitation"
        )
        assert h5_file["entry/maps/map_0001"].attrs["status"] == "complete"

    writer = HDF5PLMapWriter(
        path,
        x_um=np.array([0]),
        y_um=np.array([0]),
        sequence=sequence,
        metadata={"sample_name": "P2137"},
        magnification=100,
        spectro_start_um=(0, 0),
    )
    writer.start(np.zeros((1, 3), dtype=np.uint16), None)
    writer.close()
    with h5py.File(path, "r") as h5_file:
        assert "map_0001" in h5_file["entry/maps"]
        assert "map_0002" in h5_file["entry/maps"]
        summary = json.loads(
            h5_file["entry/maps/map_0002/metadata/summary_json"][()]
        )
        assert summary["sample_name"] == "P2137"


class _FakeCore:
    def __init__(self) -> None:
        self.moves: list[tuple[str, float, float]] = []
        self.exposures: list[float] = []
        self.after_image: Callable[[], None] | None = None

    def getXYPosition(self, _device: str) -> tuple[float, float]:
        return (0.0, 0.0)

    def setExposure(self, exposure: float) -> None:
        self.exposures.append(exposure)

    def getCameraDevice(self) -> str:
        return "Spectrometer"

    def getDevicePropertyNames(self, _device: str) -> list[str]:
        return (
            ["Wavelengths"]
            if _device == "Spectrometer"
            else ["PowerSetpoint", "Mode"]
        )

    def getProperty(self, _device: str, _name: str) -> str:
        return {
            "Wavelengths": "500,501,502",
            "PowerSetpoint": "12.5",
            "Mode": "CW",
        }[_name]

    def getCurrentConfig(self, group: str) -> str:
        if group == "Objectives":
            raise RuntimeError("no such group")
        return "Nikon 100X Plan Fluor"

    def getConfigData(self, _group: str, _preset: str) -> list[object]:
        return []

    def setXYPosition(self, device: str, x: float, y: float) -> None:
        self.moves.append((device, x, y))

    def waitForDevice(self, _device: str) -> None:
        pass

    def snapImage(self) -> None:
        pass

    def getImage(self) -> np.ndarray:
        if self.after_image is not None:
            self.after_image()
        return np.array([[1, 2, 3]], dtype=np.uint16)

    def getImageWidth(self) -> int:
        return 3

    def getImageHeight(self) -> int:
        return 1

    def getBytesPerPixel(self) -> int:
        return 2


def test_pl_map_worker_moves_both_stages_for_each_spectrum(tmp_path: Path) -> None:
    path = tmp_path / "worker-map.h5"
    config = PLMapConfig(
        "Sample",
        "Spectro",
        ScanArea(1, 1, 1, "Center"),
        ScanArea(1, 1, 1, "Center"),
        10,
        "Excitation",
        path,
    )
    core = _FakeCore()
    worker = _PLMapWorker(core, config)  # type: ignore[arg-type]
    worker.run()

    assert core.exposures == [10]
    assert sum(device == "Sample" for device, *_ in core.moves) == 4
    assert sum(device == "Spectro" for device, *_ in core.moves) == 16
    with h5py.File(path, "r") as h5_file:
        map_group = h5_file["entry/maps/map_0001"]
        assert map_group["data/valid"][...].all()
        assert map_group["data/spectra"].shape == (4, 4, 3)
        assert len(map_group["metadata/frame_records"]) == 16
        metadata = json.loads(map_group["metadata/summary_json"][()])
        assert metadata["objective_magnification"] == 100
        assert metadata["excitation_power"] == "12.5"
        assert metadata["excitation_device_properties"] == {
            "PowerSetpoint": "12.5",
            "Mode": "CW",
        }
        np.testing.assert_array_equal(
            map_group["axes/wavelength_nm"], [500, 501, 502]
        )
        np.testing.assert_allclose(
            map_group["axes/x_um"], [-0.505, -0.495, 0.495, 0.505]
        )


def test_pl_map_worker_integrates_scans_and_saves_note(tmp_path: Path) -> None:
    path = tmp_path / "integrated-map.h5"
    config = PLMapConfig(
        "Sample",
        "Spectro",
        ScanArea(1, 1, 1, "Center"),
        ScanArea(1, 1, 1, "Center"),
        10,
        "Excitation",
        path,
        integrated_scans=3,
        note="cryostat at 4 K\nsecond line",
    )
    _PLMapWorker(_FakeCore(), config).run()  # type: ignore[arg-type]

    with h5py.File(path, "r") as h5_file:
        map_group = h5_file["entry/maps/map_0001"]
        np.testing.assert_array_equal(map_group["data/spectra"][0, 0], [3, 6, 9])
        metadata = json.loads(map_group["metadata/summary_json"][()])
        assert metadata["integrated_scans"] == 3
        assert metadata["note"] == "cryostat at 4 K\nsecond line"


def test_pl_map_worker_records_cancel_after_current_spectrum(tmp_path: Path) -> None:
    path = tmp_path / "canceled-map.h5"
    config = PLMapConfig(
        "Sample",
        "Spectro",
        ScanArea(1, 1, 1, "Center"),
        ScanArea(1, 1, 1, "Center"),
        10,
        "Excitation",
        path,
    )
    core = _FakeCore()
    worker = _PLMapWorker(core, config)  # type: ignore[arg-type]
    core.after_image = worker.cancel
    worker.run()

    with h5py.File(path, "r") as h5_file:
        assert h5_file["entry/maps/map_0001"].attrs["status"] == "canceled"
        assert h5_file["entry/maps/map_0001/data/valid"][...].sum() == 1


def test_pl_map_worker_records_stage_error(tmp_path: Path) -> None:
    path = tmp_path / "failed-map.h5"
    config = PLMapConfig(
        "Sample",
        "Spectro",
        ScanArea(1, 1, 1, "Center"),
        ScanArea(1, 1, 1, "Center"),
        10,
        "Excitation",
        path,
    )
    core = _FakeCore()

    def fail_move(device: str, _x: float, _y: float) -> None:
        if device == "Sample":
            raise RuntimeError("sample stage failed")

    core.setXYPosition = fail_move  # type: ignore[method-assign]
    _PLMapWorker(core, config).run()  # type: ignore[arg-type]

    with h5py.File(path, "r") as h5_file:
        assert h5_file["entry/maps/map_0001"].attrs["status"] == "error"
        assert h5_file["entry/maps/map_0001"].attrs["error"] == "sample stage failed"


def test_missing_objective_fails_before_stage_movement(tmp_path: Path) -> None:
    path = tmp_path / "missing-objective.h5"
    config = PLMapConfig(
        "Sample",
        "Spectro",
        ScanArea(1, 1, 1, "Center"),
        ScanArea(1, 1, 1, "Center"),
        10,
        "Excitation",
        path,
    )
    core = _FakeCore()
    core.getCurrentConfig = lambda _group: ""  # type: ignore[method-assign]
    worker = _PLMapWorker(core, config)  # type: ignore[arg-type]
    worker.run()

    assert not core.moves
    assert not path.exists()


def test_duplicate_combined_positions_are_rejected() -> None:
    sample = np.array([-0.5, 0.5])
    spectro = np.array([-50.0, 50.0])
    with np.testing.assert_raises_regex(ValueError, "duplicate sample-plane"):
        _combined_sample_axes(sample, sample, spectro, spectro, (0, 0), 100)


def test_pl_mapping_widget_refreshes_devices(qtbot, mmcore, monkeypatch) -> None:
    widget = PLMappingWidget(mmcore=mmcore)
    qtbot.addWidget(widget)
    monkeypatch.setattr(
        mmcore,
        "getLoadedDevicesOfType",
        lambda device_type: (
            ["Sample", "Spectro"] if device_type == DeviceType.XYStage else []
        ),
    )
    monkeypatch.setattr(mmcore, "getLoadedDevices", lambda: ["Excitation", "Camera"])

    widget.refresh_devices()

    assert [widget.sample_group.stage.itemText(i) for i in range(2)] == [
        "Sample",
        "Spectro",
    ]
    assert [widget.excitation.itemText(i) for i in range(2)] == [
        "Excitation",
        "Camera",
    ]
    assert widget.sample_name.placeholderText() == "P2137"

    widget.integrated_scans.setValue(5)
    widget.note.setPlainText("  test note  ")
    widget.path.setText("map")
    config = widget._configuration()
    assert config.integrated_scans == 5
    assert config.note == "test note"
