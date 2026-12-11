from __future__ import annotations

import json
from typing import TYPE_CHECKING

import h5py
import numpy as np
import pytest
from pymmcore_plus import DeviceType
from useq import MDAEvent, MDASequence

from pymmcore_gui import _wavelength_calibration
from pymmcore_gui._hdf5_writer import HDF5PLBackgroundWriter, HDF5PLMapWriter
from pymmcore_gui._wavelength_calibration import load_wavelength_calibration
from pymmcore_gui.widgets.CustomWidgets._pl_mapping import (
    PLMapConfig,
    PLMappingWidget,
    ScanArea,
    _combined_sample_axes,
    _objective_magnification,
    _PLBackgroundWorker,
    _PLMapWorker,
    _scan_order,
    build_mda_sequence,
    parse_parameters,
    read_parameters_file,
    scan_axes,
    write_parameters_file,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from pymmcore_gui._settings import Settings


@pytest.fixture(autouse=True)
def calibration_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the wavelength calibration at a 3-pixel file matching `_FakeCore`."""
    path = tmp_path / "wvl_cal.csv"
    path.write_text("500\n501\n502\n[EndOfFile]\n")
    monkeypatch.setattr(_wavelength_calibration, "WAVELENGTH_CALIBRATION_FILE", path)
    return path


def _config(path: Path, **kwargs: object) -> PLMapConfig:
    return PLMapConfig(
        "Sample",
        "Spectro",
        ScanArea(1, 1, 1, "Center"),
        ScanArea(1, 1, 1, "Center"),
        10,
        "Excitation",
        path,
        **kwargs,  # type: ignore[arg-type]
    )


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
        summary = json.loads(h5_file["entry/maps/map_0002/metadata/summary_json"][()])
        assert summary["sample_name"] == "P2137"


class _FakeCore:
    def __init__(self) -> None:
        self.moves: list[tuple[str, float, float]] = []
        self.exposures: list[float] = []
        self.properties = {"PowerSetpoint": "12.5", "Mode": "CW"}
        self.property_calls: list[tuple[str, str, str]] = []
        self.after_image: Callable[[], None] | None = None

    def getXYPosition(self, _device: str) -> tuple[float, float]:
        return (0.0, 0.0)

    def setExposure(self, exposure: float) -> None:
        self.exposures.append(exposure)

    def getCameraDevice(self) -> str:
        return "Spectrometer"

    def getDevicePropertyNames(self, _device: str) -> list[str]:
        return list(self.properties)

    def getProperty(self, _device: str, _name: str) -> str:
        return self.properties[_name]

    def setProperty(self, device: str, name: str, value: object) -> None:
        self.property_calls.append((device, name, str(value)))
        self.properties[name] = str(value)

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
        # Dark (power 0) frames differ from illuminated ones.
        if float(self.properties["PowerSetpoint"]) == 0:
            return np.array([[0, 1, 0]], dtype=np.uint16)
        return np.array([[1, 2, 3]], dtype=np.uint16)

    def getImageWidth(self) -> int:
        return 3

    def getDeviceType(self, _device: str) -> DeviceType:
        return DeviceType.Generic

    def hasPropertyLimits(self, _device: str, _name: str) -> bool:
        return False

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
    # One extra move per stage returns it to its starting position.
    assert sum(device == "Sample" for device, *_ in core.moves) == 5
    assert sum(device == "Spectro" for device, *_ in core.moves) == 17
    assert set(core.moves[-2:]) == {("Sample", 0.0, 0.0), ("Spectro", 0.0, 0.0)}
    with h5py.File(path, "r") as h5_file:
        map_group = h5_file["entry/maps/map_0001"]
        assert map_group["data/valid"][...].all()
        assert map_group["data/spectra"].shape == (4, 4, 3)
        assert len(map_group["metadata/frame_records"]) == 16
        metadata = json.loads(map_group["metadata/summary_json"][()])
        assert metadata["objective_magnification"] == 100
        assert metadata["spectro_grid_shape"] == [2, 2]
        assert map_group.attrs["background"] == ""
        numbers = map_group["data/background_number"][...]
        assert sorted(np.unique(numbers)) == [0, 1, 2, 3]
        for raw in map_group["metadata/frame_records"]:
            record = json.loads(raw)
            index = record["index"]
            expected = index["spectro_y"] * 2 + index["spectro_x"]
            assert record["background_number"] == expected
            x_um, y_um = record["sample_plane_position_um"]
            xi = int(np.argmin(np.abs(map_group["axes/x_um"][...] - x_um)))
            yi = int(np.argmin(np.abs(map_group["axes/y_um"][...] - y_um)))
            assert numbers[yi, xi] == expected
        assert metadata["excitation_power"] == "12.5"
        assert metadata["excitation_device_properties"] == {
            "PowerSetpoint": "12.5",
            "Mode": "CW",
        }
        np.testing.assert_array_equal(map_group["axes/wavelength_nm"], [500, 501, 502])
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


def test_duplicate_combined_positions_are_counted() -> None:
    sample = np.array([-0.5, 0.5])
    spectro = np.array([-50.0, 50.0])
    x, y, duplicates = _combined_sample_axes(
        sample, sample, spectro, spectro, (0, 0), 100
    )
    np.testing.assert_allclose(x, [-1.0, 0.0, 1.0])
    np.testing.assert_allclose(y, [-1.0, 0.0, 1.0])
    assert duplicates == 16 - 9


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


def test_wavelength_calibration_loader(tmp_path: Path, calibration_file: Path) -> None:
    np.testing.assert_array_equal(load_wavelength_calibration(), [500, 501, 502])
    np.testing.assert_array_equal(load_wavelength_calibration(2), [500, 501])
    with pytest.raises(ValueError, match="has 3 values"):
        load_wavelength_calibration(4)
    with pytest.raises(FileNotFoundError, match=r"missing.csv"):
        load_wavelength_calibration(path=tmp_path / "missing.csv")
    bad = tmp_path / "bad.csv"
    bad.write_text("500\nnot-a-number\n")
    with pytest.raises(ValueError, match="Could not read"):
        load_wavelength_calibration(path=bad)
    bad.write_text("")
    with pytest.raises(ValueError, match="empty"):
        load_wavelength_calibration(path=bad)


def test_packaged_wavelength_calibration_is_readable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.undo()
    values = load_wavelength_calibration()
    assert values.size == 3648
    assert np.all(np.diff(values) > 0)


@pytest.mark.parametrize("worker_cls", [_PLMapWorker, _PLBackgroundWorker])
@pytest.mark.parametrize("problem", ["missing", "too short"])
def test_workers_fail_without_usable_calibration(
    tmp_path: Path, calibration_file: Path, worker_cls: type, problem: str
) -> None:
    if problem == "missing":
        calibration_file.unlink()
    else:
        calibration_file.write_text("500\n501\n")
    path = tmp_path / "no-calibration.h5"
    core = _FakeCore()
    worker = worker_cls(core, _config(path))
    errors: list[str] = []
    statuses: list[str] = []
    worker.failed.connect(errors.append)
    worker.statusChanged.connect(statuses.append)
    worker.run()

    assert statuses == ["error"]
    assert "alibration" in errors[0]
    assert not core.moves
    assert not core.property_calls
    assert not path.exists()


def test_pl_background_writer_numbers_spectro_positions(tmp_path: Path) -> None:
    path = tmp_path / "background.h5"
    writer = HDF5PLBackgroundWriter(path, spectro_shape=(2, 3), metadata={"a": 1})
    writer.start(np.zeros((1, 3)), np.array([500.0, 501.0, 502.0]))
    assert (
        writer.write(
            np.array([[7.0, 8.0, 9.0]]), spectro_index=(1, 2), spectro_position=(4, 5)
        )
        == 5
    )
    with pytest.raises(ValueError, match="outside grid"):
        writer.write(np.zeros(3), spectro_index=(2, 0), spectro_position=(0, 0))
    writer.close()
    writer = HDF5PLBackgroundWriter(path, spectro_shape=(1, 1), metadata={})
    writer.start(np.zeros((1, 3)), None)
    writer.close("canceled")

    with h5py.File(path, "r") as h5_file:
        group = h5_file["entry/backgrounds/background_0001"]
        assert group.attrs["status"] == "complete"
        assert list(group.attrs["spectro_shape_yx"]) == [2, 3]
        assert group["data/spectra"].shape == (6, 3)
        np.testing.assert_array_equal(group["data/spectra"][5], [7, 8, 9])
        np.testing.assert_array_equal(group["data/number"], np.arange(6))
        np.testing.assert_array_equal(group["data/spectro_index"][5], [1, 2])
        np.testing.assert_array_equal(group["data/spectro_position_um"][5], [4, 5])
        assert group["data/valid"][...].tolist() == [False] * 5 + [True]
        np.testing.assert_array_equal(group["axes/wavelength_nm"], [500, 501, 502])
        assert json.loads(group["metadata/summary_json"][()]) == {"a": 1}
        second = h5_file["entry/backgrounds/background_0002"]
        assert second.attrs["status"] == "canceled"


def test_pl_background_worker_scans_spectro_stage_only(tmp_path: Path) -> None:
    path = tmp_path / "background-map.h5"
    config = _config(path, integrated_scans=2)
    core = _FakeCore()
    # The objective is not needed for a background scan.
    core.getCurrentConfig = lambda _group: ""  # type: ignore[method-assign]
    progress: list[tuple[int, int]] = []
    worker = _PLBackgroundWorker(core, config)  # type: ignore[arg-type]
    worker.progressChanged.connect(lambda done, total: progress.append((done, total)))
    worker.run()

    assert progress[-1] == (4, 4)
    assert all(device == "Spectro" for device, *_ in core.moves)
    assert len(core.moves) == 5
    assert core.moves[-1] == ("Spectro", 0.0, 0.0)
    assert core.property_calls == [
        ("Excitation", "PowerSetpoint", "0"),
        ("Excitation", "PowerSetpoint", "12.5"),
    ]
    with h5py.File(path, "r") as h5_file:
        group = h5_file["entry/backgrounds/background_0001"]
        assert group.attrs["status"] == "complete"
        assert group["data/valid"][...].all()
        np.testing.assert_array_equal(group["data/spectra"][...], [[0, 2, 0]] * 4)
        np.testing.assert_array_equal(
            group["data/spectro_index"], [[0, 0], [0, 1], [1, 0], [1, 1]]
        )
        np.testing.assert_allclose(
            group["data/spectro_position_um"],
            [[-0.5, -0.5], [0.5, -0.5], [-0.5, 0.5], [0.5, 0.5]],
        )
        metadata = json.loads(group["metadata/summary_json"][()])
        assert metadata["excitation_power_before"] == "12.5"
        assert metadata["spectro_grid_shape"] == [2, 2]
        assert metadata["integrated_scans"] == 2

    # A map taken afterwards refers to this background.
    _PLMapWorker(_FakeCore(), _config(path)).run()  # type: ignore[arg-type]
    with h5py.File(path, "r") as h5_file:
        map_group = h5_file["entry/maps/map_0001"]
        assert map_group.attrs["status"] == "complete"
        assert map_group.attrs["background"] == "/entry/backgrounds/background_0001"

    # A background with a different spectro grid is not linked.
    other = tmp_path / "other.h5"
    wide = PLMapConfig(
        "Sample",
        "Spectro",
        ScanArea(1, 1, 1, "Center"),
        ScanArea(2, 1, 1, "Center"),
        10,
        "Excitation",
        other,
    )
    _PLBackgroundWorker(_FakeCore(), wide).run()  # type: ignore[arg-type]
    _PLMapWorker(_FakeCore(), _config(other)).run()  # type: ignore[arg-type]
    with h5py.File(other, "r") as h5_file:
        assert h5_file["entry/backgrounds/background_0001/data/spectra"].shape == (6, 3)
        assert h5_file["entry/maps/map_0001"].attrs["background"] == ""


def test_pl_background_worker_restores_power_on_cancel_and_error(
    tmp_path: Path,
) -> None:
    path = tmp_path / "background-interrupted.h5"
    core = _FakeCore()
    worker = _PLBackgroundWorker(core, _config(path))  # type: ignore[arg-type]
    core.after_image = worker.cancel
    worker.run()
    assert core.properties["PowerSetpoint"] == "12.5"
    assert core.moves[-1] == ("Spectro", 0.0, 0.0)

    core = _FakeCore()
    moves = 0

    def fail_second_move(_device: str, _x: float, _y: float) -> None:
        nonlocal moves
        moves += 1
        if moves == 2:
            raise RuntimeError("spectro stage failed")

    core.setXYPosition = fail_second_move  # type: ignore[method-assign]
    _PLBackgroundWorker(core, _config(path)).run()  # type: ignore[arg-type]
    assert core.properties["PowerSetpoint"] == "12.5"
    assert moves == 3  # includes the return to the starting position

    with h5py.File(path, "r") as h5_file:
        backgrounds = h5_file["entry/backgrounds"]
        assert backgrounds["background_0001"].attrs["status"] == "canceled"
        assert backgrounds["background_0001/data/valid"][...].sum() == 1
        assert backgrounds["background_0002"].attrs["status"] == "error"
        assert backgrounds["background_0002"].attrs["error"] == "spectro stage failed"


def test_pl_mapping_widget_background_button(qtbot, mmcore) -> None:
    widget = PLMappingWidget(mmcore=mmcore)
    qtbot.addWidget(widget)
    assert widget.background_button.text() == "Get background"

    widget.path.clear()
    widget.get_background()
    assert widget._worker is None
    assert widget.status.text() != "Ready"

    widget._set_acquiring(True)
    assert not widget.background_button.isEnabled()
    assert widget.cancel_button.isEnabled()
    widget._task = "Background"
    widget._on_finished("complete")
    assert widget.background_button.isEnabled()
    assert widget.status.text() == "Background complete"


def _piezo_config(path: Path, **kwargs: object) -> PLMapConfig:
    """2x2 coarse XY grid (1 µm) with a 2x2 piezo grid (0.2 µm) at each point."""
    return _config(
        path,
        mode="piezo",
        piezo_stage="Piezo",
        piezo_area=ScanArea(0.2, 0.2, 0.2, "Center"),
        **kwargs,
    )


def test_pl_map_worker_piezo_mode(tmp_path: Path) -> None:
    path = tmp_path / "piezo-map.h5"
    core = _FakeCore()
    # Piezo mode does not need the objective magnification.
    core.getCurrentConfig = lambda _group: ""  # type: ignore[method-assign]
    worker = _PLMapWorker(core, _piezo_config(path))  # type: ignore[arg-type]
    worker.run()

    devices = [device for device, *_ in core.moves]
    assert devices.count("Sample") == 5
    assert devices.count("Piezo") == 17
    assert "Spectro" not in devices
    assert set(core.moves[-2:]) == {("Sample", 0.0, 0.0), ("Piezo", 0.0, 0.0)}
    with h5py.File(path, "r") as h5_file:
        map_group = h5_file["entry/maps/map_0001"]
        assert map_group.attrs["status"] == "complete"
        assert map_group.attrs["mode"] == "sample_piezo"
        assert map_group["data/valid"][...].all()
        # Piezo offsets are added 1:1 to the sample positions.
        np.testing.assert_allclose(map_group["axes/x_um"], [-0.6, -0.4, 0.4, 0.6])
        np.testing.assert_allclose(map_group["axes/y_um"], [-0.6, -0.4, 0.4, 0.6])
        assert (map_group["data/background_number"][...] == 0).all()
        records = [json.loads(r) for r in map_group["metadata/frame_records"]]
        assert len(records) == 16
        assert all(r["background_number"] == 0 for r in records)
        assert "piezo_position_um" in records[0]
        assert set(records[0]["index"]) == {
            "sample_y",
            "sample_x",
            "piezo_y",
            "piezo_x",
        }
        metadata = json.loads(map_group["metadata/summary_json"][()])
        assert metadata["map_mode"] == "piezo"
        assert metadata["piezo_stage"] == "Piezo"
        assert metadata["inner_offset_scale"] == 1.0
        assert metadata["objective_magnification"] is None
        assert metadata["spectro_grid_shape"] == [1, 1]
        sequence = json.loads(map_group["metadata/useq_sequence_json"][()])
        details = sequence["metadata"]["pymmcore_gui"]
        assert details["mode"] == "piezo"
        assert details["piezo_shape_yx"] == [2, 2]


def test_piezo_mode_warns_about_overlapping_grids(tmp_path: Path) -> None:
    path = tmp_path / "overlap.h5"
    core = _FakeCore()
    config = _config(
        path,
        mode="piezo",
        piezo_stage="Piezo",
        piezo_area=ScanArea(1, 1, 1, "Center"),
    )
    errors: list[str] = []
    warnings: list[str] = []
    worker = _PLMapWorker(core, config)  # type: ignore[arg-type]
    worker.failed.connect(errors.append)
    worker.warning.connect(warnings.append)
    worker.run()
    assert not errors
    assert "overlap" in warnings[0]
    with h5py.File(path, "r") as h5_file:
        map_group = h5_file["entry/maps/map_0001"]
        assert map_group.attrs["status"] == "complete"
        # 16 spectra on a 3x3 image; every spectrum is still recorded.
        assert map_group["data/spectra"].shape[:2] == (3, 3)
        assert len(map_group["metadata/frame_records"]) == 16


def test_piezo_only_mode_keeps_sample_stage_still(tmp_path: Path) -> None:
    path = tmp_path / "piezo-only.h5"
    core = _FakeCore()
    core.getCurrentConfig = lambda _group: ""  # type: ignore[method-assign]
    config = _config(
        path,
        mode="piezo_only",
        piezo_stage="Piezo",
        piezo_area=ScanArea(0.2, 0.2, 0.2, "Center"),
    )
    assert config.uses_piezo and not config.moves_sample
    errors: list[str] = []
    worker = _PLMapWorker(core, config)  # type: ignore[arg-type]
    worker.failed.connect(errors.append)
    worker.run()

    assert not errors
    devices = [device for device, *_ in core.moves]
    assert set(devices) == {"Piezo"}
    assert devices.count("Piezo") == 5  # 4 points + return to start
    with h5py.File(path, "r") as h5_file:
        map_group = h5_file["entry/maps/map_0001"]
        assert map_group.attrs["status"] == "complete"
        assert map_group["data/valid"][...].all()
        np.testing.assert_allclose(map_group["axes/x_um"], [-0.1, 0.1])
        assert (map_group["data/background_number"][...] == 0).all()
        metadata = json.loads(map_group["metadata/summary_json"][()])
        assert metadata["map_mode"] == "piezo_only"
        assert metadata["sample_stage_moved"] is False

    # Same stage for sample and piezo is fine when the sample does not move.
    same = _config(
        tmp_path / "same.h5",
        mode="piezo_only",
        piezo_stage="Sample",
        piezo_area=ScanArea(0.2, 0.2, 0.2, "Center"),
    )
    errors.clear()
    worker = _PLMapWorker(_FakeCore(), same)  # type: ignore[arg-type]
    worker.failed.connect(errors.append)
    worker.run()
    assert not errors

    # The background is a single spectrum, as in piezo mode.
    bg_core = _FakeCore()
    _PLBackgroundWorker(bg_core, config).run()  # type: ignore[arg-type]
    assert not bg_core.moves


def test_piezo_mode_requires_distinct_piezo_stage(tmp_path: Path) -> None:
    errors: list[str] = []
    config = _config(
        tmp_path / "same.h5",
        mode="piezo",
        piezo_stage="Sample",
        piezo_area=ScanArea(0.2, 0.2, 0.2, "Center"),
    )
    worker = _PLMapWorker(_FakeCore(), config)  # type: ignore[arg-type]
    worker.failed.connect(errors.append)
    worker.run()
    assert errors == ["Sample and Piezo must be different XY stages"]

    with pytest.raises(ValueError, match="piezo XY stage"):
        _config(tmp_path / "x.h5", mode="piezo").inner_scan()


def test_piezo_background_is_single_spectrum_and_linked(tmp_path: Path) -> None:
    path = tmp_path / "piezo-background.h5"
    # A spectro-mode background (2x2) must not be linked to a piezo map.
    _PLBackgroundWorker(_FakeCore(), _config(path)).run()  # type: ignore[arg-type]
    _PLMapWorker(_FakeCore(), _piezo_config(path)).run()  # type: ignore[arg-type]

    core = _FakeCore()
    _PLBackgroundWorker(core, _piezo_config(path)).run()  # type: ignore[arg-type]
    assert not core.moves
    assert core.property_calls == [
        ("Excitation", "PowerSetpoint", "0"),
        ("Excitation", "PowerSetpoint", "12.5"),
    ]
    _PLMapWorker(_FakeCore(), _piezo_config(path)).run()  # type: ignore[arg-type]
    _PLMapWorker(_FakeCore(), _config(path)).run()  # type: ignore[arg-type]

    with h5py.File(path, "r") as h5_file:
        piezo_bg = h5_file["entry/backgrounds/background_0002"]
        assert piezo_bg.attrs["status"] == "complete"
        assert piezo_bg["data/spectra"].shape == (1, 3)
        np.testing.assert_array_equal(piezo_bg["data/spectra"][0], [0, 1, 0])
        np.testing.assert_array_equal(piezo_bg["data/spectro_position_um"][0], [0, 0])
        metadata = json.loads(piezo_bg["metadata/summary_json"][()])
        assert metadata["map_mode"] == "piezo"
        maps = h5_file["entry/maps"]
        assert maps["map_0001"].attrs["background"] == ""
        assert (
            maps["map_0002"].attrs["background"] == "/entry/backgrounds/background_0002"
        )
        # A spectro map links to the spectro background, not the piezo one.
        assert (
            maps["map_0003"].attrs["background"] == "/entry/backgrounds/background_0001"
        )


def test_pl_mapping_widget_piezo_mode(qtbot, mmcore, monkeypatch) -> None:
    widget = PLMappingWidget(mmcore=mmcore)
    qtbot.addWidget(widget)
    widget.show()
    monkeypatch.setattr(
        mmcore,
        "getLoadedDevicesOfType",
        lambda device_type: (
            ["Sample", "Spectro", "Piezo"] if device_type == DeviceType.XYStage else []
        ),
    )
    monkeypatch.setattr(mmcore, "getLoadedDevices", lambda: ["Excitation"])
    widget.refresh_devices()

    assert widget.current_mode() == "spectro"
    assert widget.spectro_group.isVisible()
    assert not widget.piezo_group.isVisible()

    widget.mode.setCurrentIndex(widget.mode.findData("piezo"))
    assert widget.current_mode() == "piezo"
    assert not widget.spectro_group.isVisible()
    assert widget.piezo_group.isVisible()
    assert widget.piezo_group.step.value() == pytest.approx(0.1)

    widget.piezo_group.stage.setCurrentText("Piezo")
    widget.path.setText("piezo-map")
    config = widget._configuration()
    assert config.mode == "piezo"
    assert config.piezo_stage == "Piezo"
    assert config.piezo_area == ScanArea(1.0, 1.0, 0.1, "Center")
    assert config.inner_scan()[1] == "Piezo"

    widget.piezo_group.stage.clear()
    with pytest.raises(ValueError, match="piezo XY stage"):
        widget._configuration()

    widget.mode.setCurrentIndex(widget.mode.findData("piezo_only"))
    assert widget.current_mode() == "piezo_only"
    assert not widget.sample_group.isVisible()
    assert widget.piezo_group.isVisible()
    widget.refresh_devices()
    widget.piezo_group.stage.setCurrentText("Piezo")
    widget.sample_group.stage.clear()
    assert widget._configuration().mode == "piezo_only"

    widget._task = "Mapping"
    widget._on_warning("scans overlap")
    widget._on_finished("complete")
    assert widget.status.text() == "Mapping complete (warning: scans overlap)"

    widget._set_acquiring(True)
    assert not widget.mode.isEnabled()
    assert not widget.piezo_group.isEnabled()
    widget._set_acquiring(False)
    assert widget.mode.isEnabled()


class _FakeShutterCore(_FakeCore):
    """Excitation is a shutter device (e.g. Coherent Cube) that rejects 0 mW."""

    def __init__(self) -> None:
        super().__init__()
        self.shutter_open = True
        self.autoshutter = True

    def getDeviceType(self, _device: str) -> DeviceType:
        return DeviceType.Shutter

    def getShutterDevice(self) -> str:
        return "Excitation"

    def getAutoShutter(self) -> bool:
        return self.autoshutter

    def setAutoShutter(self, state: bool) -> None:
        self.autoshutter = state

    def getShutterOpen(self, _device: str) -> bool:
        return self.shutter_open

    def setShutterOpen(self, _device: str, state: bool) -> None:
        self.shutter_open = state

    def setProperty(self, device: str, name: str, value: object) -> None:
        if name == "PowerSetpoint" and float(str(value)) == 0:
            raise RuntimeError("Invalid property value: PowerSetpoint")
        super().setProperty(device, name, value)

    def getImage(self) -> np.ndarray:
        if self.after_image is not None:
            self.after_image()
        if self.autoshutter:
            self.shutter_open = True  # snapImage would reopen the shutter
        if not self.shutter_open:
            return np.array([[0, 1, 0]], dtype=np.uint16)
        return np.array([[1, 2, 3]], dtype=np.uint16)


def test_pl_background_closes_shutter_excitation(tmp_path: Path) -> None:
    path = tmp_path / "shutter-background.h5"
    core = _FakeShutterCore()
    errors: list[str] = []
    worker = _PLBackgroundWorker(core, _piezo_config(path))  # type: ignore[arg-type]
    worker.failed.connect(errors.append)
    worker.run()

    assert not errors
    assert core.property_calls == []  # power is left alone
    assert core.shutter_open
    assert core.autoshutter
    with h5py.File(path, "r") as h5_file:
        group = h5_file["entry/backgrounds/background_0001"]
        assert group.attrs["status"] == "complete"
        np.testing.assert_array_equal(group["data/spectra"][0], [0, 1, 0])
        metadata = json.loads(group["metadata/summary_json"][()])
        assert metadata["excitation_power_during"] == "shutter closed"


def test_pl_background_uses_power_lower_limit(tmp_path: Path) -> None:
    core = _FakeCore()
    core.hasPropertyLimits = lambda _d, _n: True  # type: ignore[method-assign]
    core.getPropertyLowerLimit = lambda _d, _n: 0.5  # type: ignore[attr-defined]
    _PLBackgroundWorker(core, _piezo_config(tmp_path / "b.h5")).run()  # type: ignore[arg-type]
    assert core.property_calls == [
        ("Excitation", "PowerSetpoint", "0.5"),
        ("Excitation", "PowerSetpoint", "12.5"),
    ]


def _xy_stage_devices(mmcore, monkeypatch: pytest.MonkeyPatch, stages: list[str]):
    monkeypatch.setattr(
        mmcore,
        "getLoadedDevicesOfType",
        lambda device_type: stages if device_type == DeviceType.XYStage else [],
    )
    monkeypatch.setattr(mmcore, "getLoadedDevices", lambda: ["Laser", "Camera"])


def test_parse_parameters_validates_values() -> None:
    assert parse_parameters({"mode": "piezo", "unknown": 1}) == {"mode": "piezo"}
    assert parse_parameters({"sample_scan": {"width_um": 5, "anchor": "Center"}}) == {
        "sample_scan": {"width_um": 5.0, "anchor": "Center"}
    }
    for bad in (
        [],
        {},
        {"format": "something else", "mode": "piezo"},
        {"version": 99, "mode": "piezo"},
        {"mode": "sideways"},
        {"sample_scan": {"step_um": 0}},
        {"sample_scan": {"width_um": "wide"}},
        {"piezo_scan": {"anchor": "Middle"}},
        {"integrated_scans": 0},
        {"exposure_ms": -1},
        {"note": 5},
    ):
        with pytest.raises(ValueError):
            parse_parameters(bad)


def test_pl_mapping_parameters_export_import_roundtrip(
    qtbot, mmcore, monkeypatch, tmp_path: Path
) -> None:
    _xy_stage_devices(mmcore, monkeypatch, ["XY", "Spectro", "Piezo"])
    widget = PLMappingWidget(mmcore=mmcore)
    qtbot.addWidget(widget)
    widget.mode.setCurrentIndex(widget.mode.findData("piezo"))
    widget.sample_group.width.setValue(40)
    widget.piezo_group.stage.setCurrentText("Piezo")
    widget.piezo_group.step.setValue(0.05)
    widget.piezo_group.anchor.setCurrentText("Lower left")
    widget.exposure.setValue(123)
    widget.integrated_scans.setValue(4)
    widget.excitation.setCurrentText("Laser")
    widget.sample_name.setText("S1")
    widget.path.setText(str(tmp_path / "map.h5"))
    file = tmp_path / "params.json"
    assert widget.export_parameters(file)
    exported = json.loads(file.read_text(encoding="utf-8"))
    assert exported["format"] == "pymmcore-gui/pl-map-parameters"
    assert exported["mode"] == "piezo"
    assert exported["piezo_scan"]["stage"] == "Piezo"

    other = PLMappingWidget(mmcore=mmcore)
    qtbot.addWidget(other)
    assert other.import_parameters(file)
    assert other.parameters() == widget.parameters()
    assert other.current_mode() == "piezo"
    assert other.piezo_group.isVisibleTo(other)
    assert other.piezo_group.anchor.currentText() == "Lower left"
    assert other.integrated_scans.value() == 4

    # a bad file changes nothing and reports the error
    file.write_text('{"mode": "piezo", "exposure_ms": "slow"}', encoding="utf-8")
    assert not other.import_parameters(file)
    assert other.status.text().startswith("Could not import parameters")
    assert other.exposure.value() == 123
    assert not other.import_parameters(tmp_path / "missing.json")


def test_pl_mapping_parameters_persist_between_sessions(
    qtbot, mmcore, monkeypatch, settings: Settings
) -> None:
    _xy_stage_devices(mmcore, monkeypatch, ["XY", "Spectro", "Piezo"])
    widget = PLMappingWidget(mmcore=mmcore)
    qtbot.addWidget(widget)
    widget.spectro_group.height.setValue(7)
    widget.note.setPlainText("keep me")
    assert settings.pl_map_parameters["spectro_scan"]["height_um"] == 7
    assert settings.pl_map_parameters["note"] == "keep me"

    restored = PLMappingWidget(mmcore=mmcore)
    qtbot.addWidget(restored)
    assert restored.parameters() == widget.parameters()


def test_pl_mapping_stage_restored_after_config_load(
    qtbot, mmcore, monkeypatch, settings: Settings
) -> None:
    settings.pl_map_parameters = {"piezo_scan": {"stage": "Piezo"}}
    _xy_stage_devices(mmcore, monkeypatch, ["XY"])
    widget = PLMappingWidget(mmcore=mmcore)
    qtbot.addWidget(widget)
    # not loaded yet: remembered, and still saved as the piezo stage
    assert widget.parameters()["piezo_scan"]["stage"] == "XY"
    assert widget.piezo_group.preferred_stage == "Piezo"

    _xy_stage_devices(mmcore, monkeypatch, ["XY", "Piezo"])
    widget.refresh_devices()
    assert widget.piezo_group.stage.currentText() == "Piezo"


def test_pl_mapping_default_parameters_file_wins_on_startup(
    qtbot, mmcore, monkeypatch, settings: Settings, tmp_path: Path
) -> None:
    _xy_stage_devices(mmcore, monkeypatch, ["XY", "Spectro"])
    settings.pl_map_parameters = {"exposure_ms": 50.0, "sample_name": "last"}
    defaults = tmp_path / "defaults.json"
    write_parameters_file(defaults, {"exposure_ms": 250.0, "mode": "piezo_only"})
    assert read_parameters_file(defaults) == {
        "exposure_ms": 250.0,
        "mode": "piezo_only",
    }
    settings.pl_map_default_parameters_file = defaults

    widget = PLMappingWidget(mmcore=mmcore)
    qtbot.addWidget(widget)
    assert widget.exposure.value() == 250
    assert widget.current_mode() == "piezo_only"
    assert widget.sample_name.text() == ""
    assert "defaults.json" in widget.status.text()

    # an unreadable default file falls back to the last session, with an error
    settings.pl_map_default_parameters_file = tmp_path / "gone.json"
    fallback = PLMappingWidget(mmcore=mmcore)
    qtbot.addWidget(fallback)
    assert fallback.exposure.value() == 50
    assert fallback.sample_name.text() == "last"
    assert fallback.status.text().startswith("Could not import parameters")
