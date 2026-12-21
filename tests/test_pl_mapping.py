from __future__ import annotations

import json
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np
import pytest
from pymmcore_plus import DeviceType
from useq import MDAEvent, MDASequence

from pymmcore_gui import _wavelength_calibration
from pymmcore_gui._hdf5_writer import HDF5PLBackgroundWriter, HDF5PLMapWriter
from pymmcore_gui._settings import Settings
from pymmcore_gui._stage_guard import install_stage_guard
from pymmcore_gui._wavelength_calibration import load_wavelength_calibration
from pymmcore_gui.widgets._config_groups import ConfigGroupsWidget
from pymmcore_gui.widgets.CustomWidgets import _pl_mapping, _pl_stages
from pymmcore_gui.widgets.CustomWidgets._pl_mapping import (
    PLMapConfig,
    PLMappingWidget,
    ScanArea,
    _combined_sample_axes,
    _objective_magnification,
    _PLBackgroundWorker,
    _PLMapWorker,
    _PLTiltCheckWorker,
    _scan_order,
    build_mda_sequence,
    parse_parameters,
    read_parameters_file,
    scan_axes,
    write_parameters_file,
)
from pymmcore_gui.widgets.CustomWidgets._pl_stages import (
    PL_STAGE_ROLES,
    PL_STAGES_GROUP,
    StageMover,
    move_z,
    read_pl_stages,
)
from pymmcore_gui.widgets.CustomWidgets._pl_tilt import TiltPlane, TiltResult

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from pymmcore_plus import CMMCorePlus
    from pytestqt.qtbot import QtBot


@pytest.fixture(autouse=True)
def calibration_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the wavelength calibration at a 3-pixel file matching `_FakeCore`."""
    path = tmp_path / "wvl_cal.csv"
    path.write_text("500\n501\n502\n[EndOfFile]\n")
    monkeypatch.setattr(_wavelength_calibration, "WAVELENGTH_CALIBRATION_FILE", path)
    return path


@pytest.fixture(autouse=True)
def settle_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    """Don't wait between the position readings of a stage."""
    monkeypatch.setattr(_pl_stages, "SETTLE_POLL_S", 0)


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


@pytest.mark.parametrize(("prop", "value"), [("Label", "Nikon 20X"), ("State", "3")])
def test_objective_label_of_a_preset(
    mmcore: CMMCorePlus, prop: str, value: str
) -> None:
    for group in ("Objective", "Objectives"):
        if group in mmcore.getAvailableConfigGroups():
            mmcore.deleteConfigGroup(group)
    mmcore.defineStateLabel("Objective", 3, "Nikon 20X")
    mmcore.defineConfig("Objective", "small spot", "Objective", prop, value)
    mmcore.setConfig("Objective", "small spot")
    mmcore.waitForSystem()
    assert _pl_mapping._objective_label(mmcore) == "Nikon 20X"
    assert _pl_mapping._objective_magnification(mmcore) == 20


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
        self.xy: dict[str, tuple[float, float]] = {}
        self.z: dict[str, float] = {}
        self.z_moves: list[tuple[str, float]] = []

    def getXYPosition(self, device: str) -> tuple[float, float]:
        return self.xy.get(device, (0.0, 0.0))

    def getPosition(self, device: str) -> float:
        return self.z.get(device, 0.0)

    def setPosition(self, device: str, z: float) -> None:
        self.z_moves.append((device, z))
        self.z[device] = z

    def getFocusDirection(self, _device: str) -> int:
        return 0

    def hasProperty(self, _device: str, _name: str) -> bool:
        return False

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
        self.xy[device] = (x, y)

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

    def getImageBitDepth(self) -> int:
        return 16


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


def test_pl_map_stores_sums_far_above_16_bits(tmp_path: Path) -> None:
    """Spectra of 16 bits are added up in Python and stored without being cut off."""

    class FullCore(_FakeCore):
        def getImage(self) -> np.ndarray:
            return np.array([[65535, 65535, 1]], dtype=np.uint16)

    path = tmp_path / "big-sums.h5"
    config = PLMapConfig(
        "Sample",
        "Spectro",
        ScanArea(1, 1, 1, "Center"),
        ScanArea(1, 1, 1, "Center"),
        10,
        "Excitation",
        path,
        integrated_scans=1000,
    )
    _PLMapWorker(FullCore(), config).run()  # type: ignore[arg-type]

    with h5py.File(path, "r") as h5_file:
        spectra = h5_file["entry/maps/map_0001/data/spectra"]
        assert spectra.dtype == np.float64
        np.testing.assert_array_equal(spectra[0, 0], [65_535_000, 65_535_000, 1000])
        # every single scan reached the full scale of the spectrometer
        assert h5_file["entry/maps/map_0001/data/saturated"][0, 0]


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


def _set_stage(**stages: str | None) -> None:
    """Choose PL mapping stages in the Settings, e.g. ``sample_xy="XY"``."""
    Settings.instance().update(
        **{f"pl_map_stage_{role}": stage for role, stage in stages.items()}
    )


def _define_stages(mmcore: CMMCorePlus) -> None:
    """Load demo XY stages and assign all PL mapping roles."""
    for name in ("Spectro", "Piezo"):
        mmcore.loadDevice(name, "DemoCamera", "DXYStage")
        mmcore.initializeDevice(name)
    _set_stage(
        sample_xy="XY",
        spectro_xy="Spectro",
        piezo_xy="Piezo",
        piezo_z="Z1",
        focus_z="Z",
    )


def test_stage_roles_from_settings(mmcore: CMMCorePlus) -> None:
    stages = read_pl_stages(mmcore)
    assert stages.sample_xy == ""
    with pytest.raises(ValueError, match="No Sample XY stage is chosen"):
        stages.require("sample_xy")

    _define_stages(mmcore)
    stages = read_pl_stages(mmcore)
    assert (stages.sample_xy, stages.spectro_xy) == ("XY", "Spectro")
    assert (stages.piezo_xy, stages.piezo_z, stages.focus_z) == ("Piezo", "Z1", "Z")
    assert not stages.problems
    stages.require("sample_xy", "piezo_z")
    # no config group is needed or made
    assert "PLMapStages" not in mmcore.getAvailableConfigGroups()


def test_stage_roles_of_unusable_stages(mmcore: CMMCorePlus) -> None:
    _set_stage(sample_xy="Missing", piezo_xy="Z", piezo_z="Z1")  # Z: wrong type
    stages = read_pl_stages(mmcore)
    assert (
        "'Missing' in the Settings, which is not an XY stage"
        in (stages.problems["sample_xy"])
    )
    assert (
        "'Z' in the Settings, which is not an XY stage" in stages.problems["piezo_xy"]
    )
    assert stages.piezo_z == "Z1"


def test_old_stage_config_group_is_ignored(mmcore: CMMCorePlus, tmp_path: Path) -> None:
    """A config file with the old PLMapStages group still loads, but is not read."""
    config = tmp_path / "stages.cfg"
    config.write_text(
        "Property,Core,Initialize,0\n"
        "Device,DHub,DemoCamera,DHub\n"
        "Device,XY,DemoCamera,DXYStage\n"
        "Device,PiezoZ,DemoCamera,DStage\n"
        "Property,Core,Initialize,1\n"
        "ConfigGroup,PLMapStages,Sample XY,Core,XYStage,XY\n"
        "ConfigGroup,PLMapStages,Piezo Z,Core,Focus,PiezoZ\n"
        # a stage that is missing must not keep the config from loading
        "ConfigGroup,PLMapStages,Spectro XY,Core,XYStage,NotThere\n"
    )
    mmcore.loadSystemConfiguration(str(config))
    stages = read_pl_stages(mmcore)
    assert (stages.sample_xy, stages.piezo_z) == ("", "")
    assert set(stages.problems) == set(PL_STAGE_ROLES)


def test_config_groups_widget_hides_the_old_stage_group(
    qtbot, mmcore: CMMCorePlus
) -> None:
    widget = ConfigGroupsWidget(mmcore=mmcore)
    qtbot.addWidget(widget)
    # an old config file is loaded while it is open; its presets differ
    mmcore.defineConfig(PL_STAGES_GROUP, "Sample XY", "Core", "XYStage", "XY")
    mmcore.defineConfig(PL_STAGES_GROUP, "Focus Z", "Core", "Focus", "Z")
    other = ConfigGroupsWidget(mmcore=mmcore)
    qtbot.addWidget(other)
    # the table must not delete the presets it would find inconsistent
    assert set(mmcore.getAvailableConfigs(PL_STAGES_GROUP)) == {"Sample XY", "Focus Z"}

    expected = set(mmcore.getAvailableConfigGroups()) - {PL_STAGES_GROUP}
    for table in (widget.table_wdg, other.table_wdg):
        shown = [table.item(row, 0).text() for row in range(table.rowCount())]
        assert len(shown) == len(expected)
        assert set(shown) == expected


def test_pl_mapping_widget_refreshes_devices(qtbot, mmcore) -> None:
    widget = PLMappingWidget(mmcore=mmcore)
    qtbot.addWidget(widget)
    widget.path.setText("map")
    assert widget.sample_group.stage.text() == "Not set"
    assert "Choose it in the Settings" in widget.sample_group.stage.toolTip()
    widget.start_mapping()
    assert widget._worker is None
    assert "No Sample XY stage is chosen" in widget.status.text()

    # follows changes of the Settings
    _define_stages(mmcore)
    assert widget.sample_group.stage.text() == "XY"
    assert widget.spectro_group.stage.text() == "Spectro"
    assert widget.sample_group.stage.toolTip() == ""
    assert widget.excitation.findText("Camera") >= 0
    assert widget.excitation.findText("Core") == -1
    assert widget.sample_name.placeholderText() == "P2137"

    widget.integrated_scans.setValue(5)
    widget.note.setPlainText("  test note  ")
    config = widget._configuration()
    assert (config.sample_stage, config.spectro_stage) == ("XY", "Spectro")
    assert config.integrated_scans == 5
    assert config.note == "test note"

    # only what the mode needs is required
    _set_stage(spectro_xy=None)
    assert widget.spectro_group.stage.text() == "Not set"
    with pytest.raises(ValueError, match="No Spectro XY stage"):
        widget._configuration()
    widget.mode.setCurrentIndex(widget.mode.findData("piezo"))
    assert widget._configuration().piezo_stage == "Piezo"
    _set_stage(piezo_xy=None)
    assert widget.piezo_group.stage.text() == "Not set"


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


class _SpectrometerCore(_FakeCore):
    """A camera that reports its wavelengths and its serial number."""

    def __init__(self) -> None:
        super().__init__()
        self.properties |= {
            "WavelengthCoefficients": "400 10 1",
            "SerialNumber": "M1",
            "DarkCorrection": "On",
        }

    def hasProperty(self, _device: str, name: str) -> bool:
        return name in self.properties


def test_map_stores_the_calibration_of_the_spectrometer(
    tmp_path: Path, calibration_file: Path
) -> None:
    calibration_file.unlink()  # not needed if the spectrometer knows its wavelengths
    path = tmp_path / "map.h5"
    _PLBackgroundWorker(_SpectrometerCore(), _config(path)).run()  # type: ignore[arg-type]
    _PLMapWorker(_SpectrometerCore(), _config(path)).run()  # type: ignore[arg-type]
    factors = calibration_file.with_name("sensitivity_M1.csv")
    factors.write_text("2\n1\n0.5\n[EndOfFile]\n")
    _PLMapWorker(_SpectrometerCore(), _config(path)).run()  # type: ignore[arg-type]
    core = _SpectrometerCore()
    core.properties["AmplitudeCorrection"] = "On"  # the camera corrects its spectra
    _PLMapWorker(core, _config(path)).run()  # type: ignore[arg-type]

    with h5py.File(path, "r") as h5_file:
        maps = h5_file["entry/maps"]
        groups = [h5_file["entry/backgrounds/background_0001"], *maps.values()]
        assert len(groups) == 4
        for group in groups:
            assert group.attrs["status"] == "complete"
            np.testing.assert_allclose(group["axes/wavelength_nm"], [400, 411, 424])
            metadata = json.loads(group["metadata/summary_json"][()])
            assert metadata["camera_properties"]["DarkCorrection"] == "On"
            assert metadata["camera_properties"]["SerialNumber"] == "M1"
            assert metadata["wavelength_calibration_file"] == ""
        assert "intensity_factor" not in maps["map_0001/axes"]
        assert "intensity_factor" not in maps["map_0003/axes"]
        factor = maps["map_0002/axes/intensity_factor"]
        np.testing.assert_allclose(factor, [2, 1, 0.5])
        assert "background" in factor.attrs["usage"]
        # the spectra themselves are not corrected
        np.testing.assert_array_equal(maps["map_0002/data/spectra"][0, 0], [1, 2, 3])


def test_map_fails_with_the_sensitivity_of_another_sensor(
    tmp_path: Path, calibration_file: Path
) -> None:
    calibration_file.with_name("sensitivity_M1.csv").write_text("2\n1\n")
    core = _SpectrometerCore()
    worker = _PLMapWorker(core, _config(tmp_path / "map.h5"))  # type: ignore[arg-type]
    errors: list[str] = []
    worker.failed.connect(errors.append)
    worker.run()
    assert "has 2 values but the spectrometer has 3 pixels" in errors[0]
    assert not core.moves and not (tmp_path / "map.h5").exists()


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


def test_pl_mapping_widget_piezo_mode(qtbot, mmcore) -> None:
    widget = PLMappingWidget(mmcore=mmcore)
    qtbot.addWidget(widget)
    widget.show()
    _define_stages(mmcore)

    assert widget.current_mode() == "spectro"
    assert widget.spectro_group.isVisible()
    assert not widget.piezo_group.isVisible()

    widget.mode.setCurrentIndex(widget.mode.findData("piezo"))
    assert widget.current_mode() == "piezo"
    assert not widget.spectro_group.isVisible()
    assert widget.piezo_group.isVisible()
    assert widget.piezo_group.step.value() == pytest.approx(0.1)

    widget.path.setText("piezo-map")
    config = widget._configuration()
    assert config.mode == "piezo"
    assert config.piezo_stage == "Piezo"
    assert config.piezo_area == ScanArea(1.0, 1.0, 0.1, "Center")
    assert config.inner_scan()[1] == "Piezo"

    assert widget.tilt_group.isVisible()

    widget.mode.setCurrentIndex(widget.mode.findData("piezo_only"))
    assert widget.current_mode() == "piezo_only"
    assert not widget.sample_group.isVisible()
    assert widget.piezo_group.isVisible()
    # the tilt can be corrected over the piezo scan as well
    assert widget.tilt_group.isVisible()
    # no sample stage is needed
    _set_stage(sample_xy=None)
    assert widget._configuration().mode == "piezo_only"
    _set_stage(piezo_xy=None)
    with pytest.raises(ValueError, match="No Piezo XY stage"):
        widget._configuration()

    widget._task = "Mapping"
    widget._on_warning("scans overlap")
    widget._on_finished("complete")
    assert widget.status.text() == "Mapping complete (warning: scans overlap)"

    widget._set_acquiring(True)
    assert not widget.mode.isEnabled()
    assert not widget.piezo_group.isEnabled()
    # a section cannot be collapsed (switched off) while something is recorded
    for section in (widget.tilt_section, widget.sweep_section, widget.queue_section):
        assert not section.header.isEnabled()
    widget._set_acquiring(False)
    assert widget.mode.isEnabled()
    assert widget.tilt_section.header.isEnabled()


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


def test_parse_parameters_validates_values() -> None:
    assert parse_parameters({"mode": "piezo", "unknown": 1}) == {"mode": "piezo"}
    # stages of older versions are ignored
    scan = {"width_um": 5, "anchor": "Center", "take_up_um": 0, "stage": "XY"}
    assert parse_parameters({"sample_scan": scan}) == {
        "sample_scan": {"width_um": 5.0, "anchor": "Center", "take_up_um": 0.0}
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
        {"sample_scan": {"take_up_um": -1}},
        {"tilt_correction": "yes"},
        {"focus_sweep_step_um": 0},
        {"integrated_scans": 0},
        {"exposure_ms": -1},
        {"note": 5},
    ):
        with pytest.raises(ValueError):
            parse_parameters(bad)


def test_pl_mapping_parameters_export_import_roundtrip(
    qtbot, mmcore, tmp_path: Path
) -> None:
    widget = PLMappingWidget(mmcore=mmcore)
    qtbot.addWidget(widget)
    widget.mode.setCurrentIndex(widget.mode.findData("piezo"))
    widget.sample_group.width.setValue(40)
    assert widget.sample_group.take_up is not None
    assert widget.sample_group.take_up.value() == 20
    widget.sample_group.take_up.setValue(0)
    widget.tilt_group.enabled.setChecked(True)
    widget.tilt_group.sweep_step.setValue(0.5)
    widget.piezo_group.step.setValue(0.05)
    widget.piezo_group.anchor.setCurrentText("Lower left")
    widget.exposure.setValue(123)
    widget.integrated_scans.setValue(4)
    widget.excitation.setCurrentText("Shutter")
    widget.sample_name.setText("S1")
    widget.path.setText(str(tmp_path / "map.h5"))
    file = tmp_path / "params.json"
    assert widget.export_parameters(file)
    exported = json.loads(file.read_text(encoding="utf-8"))
    assert exported["format"] == "pymmcore-gui/pl-map-parameters"
    assert exported["mode"] == "piezo"
    assert exported["sample_scan"]["take_up_um"] == 0
    assert "take_up_um" not in exported["piezo_scan"]
    assert "stage" not in exported["piezo_scan"]

    other = PLMappingWidget(mmcore=mmcore)
    qtbot.addWidget(other)
    assert other.import_parameters(file)
    assert other.parameters() == widget.parameters()
    assert other.current_mode() == "piezo"
    assert other.piezo_group.isVisibleTo(other)
    assert other.piezo_group.anchor.currentText() == "Lower left"
    assert other.integrated_scans.value() == 4
    assert other.sample_group.scan_area().take_up_um == 0
    assert other.spectro_group.scan_area().take_up_um == 20
    assert other.tilt_group.enabled.isChecked()
    assert other.tilt_group.sweep_step.value() == 0.5

    # a bad file changes nothing and reports the error
    file.write_text('{"mode": "piezo", "exposure_ms": "slow"}', encoding="utf-8")
    assert not other.import_parameters(file)
    assert other.status.text().startswith("Could not import parameters")
    assert other.exposure.value() == 123
    assert not other.import_parameters(tmp_path / "missing.json")


def test_pl_mapping_parameters_persist_between_sessions(
    qtbot, mmcore, settings: Settings
) -> None:
    widget = PLMappingWidget(mmcore=mmcore)
    qtbot.addWidget(widget)
    widget.spectro_group.height.setValue(7)
    widget.note.setPlainText("keep me")
    widget.tilt_group.enabled.setChecked(True)
    assert settings.pl_map_parameters["spectro_scan"]["height_um"] == 7
    assert settings.pl_map_parameters["note"] == "keep me"
    assert settings.pl_map_parameters["tilt_correction"] is True

    restored = PLMappingWidget(mmcore=mmcore)
    qtbot.addWidget(restored)
    assert restored.parameters() == widget.parameters()


def test_pl_mapping_sections_collapse_and_persist(
    qtbot, mmcore, settings: Settings
) -> None:
    """A collapsed section leaves its title line, and is collapsed next time."""
    widget = PLMappingWidget(mmcore=mmcore)
    qtbot.addWidget(widget)
    widget.show()
    for section in (widget.tilt_section, widget.sweep_section, widget.queue_section):
        assert section.expanded()
        assert section.group.isVisible()
    # the title is shown once, on the header
    assert widget.tilt_section.header.text() == "Tilt correction"
    assert widget.tilt_group.title() == ""

    widget.tilt_section.header.click()
    widget.queue_section.header.click()
    assert not widget.tilt_section.expanded()
    assert widget.tilt_section.header.isVisible()
    assert not widget.tilt_group.isVisible()
    assert widget.tilt_section.header.text() == "Tilt correction (off)"
    assert not widget.queue_group.isVisible()
    assert widget.queue_section.header.text() == "Queue"
    assert settings.pl_map_collapsed == {"tilt", "queue"}

    restored = PLMappingWidget(mmcore=mmcore)
    qtbot.addWidget(restored)
    restored.show()
    assert not restored.tilt_section.expanded()
    assert not restored.tilt_group.isVisible()
    assert restored.sweep_section.expanded()
    assert not restored.queue_section.expanded()

    # names that this version does not know are kept
    settings.pl_map_collapsed.add("future")
    restored.tilt_section.header.click()
    assert restored.tilt_group.isVisible()
    assert settings.pl_map_collapsed == {"queue", "future"}


def test_pl_mapping_collapsed_sections_are_not_used(
    tilt_widget: PLMappingWidget, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A collapsed tilt correction or power sweep is off, but keeps its settings."""
    widget = tilt_widget
    monkeypatch.setattr(widget, "_tilt_check_seconds", lambda _config: 120.0)
    widget.tilt_group.enabled.setChecked(True)
    widget.sweep_group.enabled.setChecked(True)
    widget.sweep_group.powers.setText("1, 2")
    assert widget._uses_tilt()
    assert widget._uses_sweep()
    text = widget.time_label.text()
    assert "at most" in text, text
    assert "for tilt check" in text

    widget.tilt_section.header.click()
    widget.sweep_section.header.click()
    assert not widget._uses_tilt()
    assert not widget._uses_sweep()
    text = widget.time_label.text()
    assert text.startswith("Estimated time: "), text
    assert "at most" not in text
    assert "tilt check" not in text
    config = widget._configuration(light=False, save=False)
    tilt_s, measure_s, known = widget._estimate(config)
    assert (tilt_s, known) == (0.0, {})
    single = widget._map_size(config).map_s(widget._timing, config.exposure_ms)
    assert measure_s == pytest.approx(single)
    params = widget.parameters()
    assert params["tilt_correction"] is True
    assert params["power_sweep"] is True

    widget.sweep_section.header.click()
    assert widget._uses_sweep()
    assert not widget._uses_tilt()


def test_pl_mapping_default_parameters_file_wins_on_startup(
    qtbot, mmcore, settings: Settings, tmp_path: Path
) -> None:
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


# ------------------------------ stage moves -------------------------------


class _SlowCore(_FakeCore):
    """Stages keep moving after `waitForDevice`, as with the Standa adapter."""

    def __init__(self) -> None:
        super().__init__()
        self.targets: dict[str, tuple[float, float]] = {}
        self.images_while_moving = 0

    def setXYPosition(self, device: str, x: float, y: float) -> None:
        self.moves.append((device, x, y))
        self.targets[device] = (x, y)

    def getXYPosition(self, device: str) -> tuple[float, float]:
        # every reading of the position is a moment in time
        position = self.xy.get(device, (0.0, 0.0))
        target = self.targets.get(device, position)
        moved = tuple(p + (t - p) * 0.5 for p, t in zip(position, target, strict=True))
        near = all(abs(m - t) < 0.01 for m, t in zip(moved, target, strict=True))
        self.xy[device] = target if near else (moved[0], moved[1])
        return position

    def getImage(self) -> np.ndarray:
        for device, target in self.targets.items():
            x, y = self.xy.get(device, (0.0, 0.0))
            if abs(x - target[0]) > 0.1 or abs(y - target[1]) > 0.1:
                self.images_while_moving += 1
        return super().getImage()


def _steppers(path: Path, *, take_up_um: float) -> PLMapConfig:
    """3x3 sample grid (20 µm) with a 2x2 spectro grid (10 µm) at each position."""
    return replace(
        _config(path),
        sample_area=ScanArea(40, 40, 20, "Center", take_up_um),
        spectro_area=ScanArea(10, 10, 10, "Center", take_up_um),
    )


@pytest.mark.parametrize("take_up_um", [0, 15])
def test_spectra_are_taken_only_once_stages_stopped(
    tmp_path: Path, take_up_um: float
) -> None:
    core = _SlowCore()
    path = tmp_path / "slow.h5"
    _PLMapWorker(core, _steppers(path, take_up_um=take_up_um)).run()  # type: ignore[arg-type]
    with h5py.File(path, "r") as h5_file:
        assert h5_file["entry/maps/map_0001"].attrs["status"] == "complete"
    assert core.images_while_moving == 0
    # this is what would happen without waiting
    core.setXYPosition("Sample", 50, 50)
    core.getImage()
    assert core.images_while_moving == 1

    core = _SlowCore()
    config = _steppers(tmp_path / "slow-bg.h5", take_up_um=take_up_um)
    _PLBackgroundWorker(core, config).run()  # type: ignore[arg-type]
    assert core.images_while_moving == 0


def test_stage_that_stops_short_of_its_target_is_an_error(tmp_path: Path) -> None:
    class _LimitCore(_FakeCore):
        def setXYPosition(self, device: str, x: float, y: float) -> None:
            super().setXYPosition(device, min(x, 10.0), y)

    errors: list[str] = []
    config = _steppers(tmp_path / "limit.h5", take_up_um=0)
    worker = _PLMapWorker(_LimitCore(), config)  # type: ignore[arg-type]
    worker.failed.connect(errors.append)
    worker.run()
    assert "'Sample'" in errors[0] and "limit switch" in errors[0]

    core = _FakeCore()
    core.setPosition = lambda *_: None  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="instead of 50"):
        move_z(core, "Z", 50, stepper=True)  # type: ignore[arg-type]
    move_z(core, "Z", 50, stepper=False)  # type: ignore[arg-type]


class _BacklashCore(_FakeCore):
    """Stages that lag behind the position that they report."""

    backlash = 4.0

    def __init__(self) -> None:
        super().__init__()
        self.real: dict[str, tuple[float, float]] = {}
        self.offsets: dict[str, set[tuple[float, float]]] = {}

    def setXYPosition(self, device: str, x: float, y: float) -> None:
        super().setXYPosition(device, x, y)
        play = self.backlash / 2
        real = self.real.get(device, (0.0, 0.0))
        self.real[device] = (
            min(max(real[0], x - play), x + play),
            min(max(real[1], y - play), y + play),
        )

    def getImage(self) -> np.ndarray:
        for device, (x, y) in self.real.items():
            reported = self.xy[device]
            self.offsets.setdefault(device, set()).add(
                (round(x - reported[0], 6), round(y - reported[1], 6))
            )
        return super().getImage()


@pytest.mark.parametrize(
    "anchor", ["Center", "Lower left", "Lower right", "Upper left", "Upper right"]
)
def test_take_up_makes_backlash_the_same_everywhere(
    tmp_path: Path, anchor: Any
) -> None:
    config = _steppers(tmp_path / "backlash.h5", take_up_um=5)
    config = replace(
        config,
        sample_area=replace(config.sample_area, anchor=anchor),
        spectro_area=replace(config.spectro_area, anchor=anchor),
    )
    core = _BacklashCore()
    _PLMapWorker(core, config).run()  # type: ignore[arg-type]
    assert len(core.offsets["Sample"]) == 1
    assert len(core.offsets["Spectro"]) == 1
    # one extra move per row of 3, and to return to the start
    assert [device for device, *_ in core.moves].count("Sample") == 3 * (1 + 3) + 2
    # the background is taken at the same real positions as the map
    map_offset = core.offsets["Spectro"]
    core = _BacklashCore()
    _PLBackgroundWorker(core, config).run()  # type: ignore[arg-type]
    assert core.offsets["Spectro"] == map_offset

    # without take-up, rows are shifted against each other
    core = _BacklashCore()
    config = _steppers(tmp_path / "shifted.h5", take_up_um=0)
    _PLMapWorker(core, config).run()  # type: ignore[arg-type]
    assert len(core.offsets["Sample"]) > 1


def test_scan_order_one_way() -> None:
    axis = np.array([0.0, 1.0])
    order = [(x, y) for _, _, x, y in _scan_order(axis, axis, "Center", one_way=True)]
    assert order == [(0, 0), (1, 0), (0, 1), (1, 1)]
    order = [(x, y) for _, _, x, y in _scan_order(axis, axis, "Center")]
    assert order == [(0, 0), (1, 0), (1, 1), (0, 1)]
    order = [
        (x, y) for _, _, x, y in _scan_order(axis, axis, "Upper right", one_way=True)
    ]
    assert order == [(1, 1), (0, 1), (1, 0), (0, 0)]


def test_stage_mover_takes_up_backlash_on_reversal() -> None:
    core = _FakeCore()
    mover = StageMover(core, "XY", take_up_um=5)  # type: ignore[arg-type]
    for x, y in ((0, 0), (1, 0), (2, 0), (0, 1), (0, 1)):
        mover.move(x, y)
    assert [move[1:] for move in core.moves] == [
        (-5, -5),  # first move: unknown on which side the stage is
        (0, 0),
        (1, 0),
        (2, 0),
        (-5, 1),  # X reverses for the next row, Y goes on
        (0, 1),
        (0, 1),
    ]

    core = _FakeCore()
    mover = StageMover(core, "XY", take_up_um=5, approach=(-1, 1))  # type: ignore[arg-type]
    for x in (2, 1, 3):
        mover.move(x, 0)
    assert [x for _, x, _ in core.moves] == [7, 2, 1, 8, 3]


def test_take_up_is_saved_with_the_map(tmp_path: Path) -> None:
    path = tmp_path / "take-up.h5"
    _PLMapWorker(_FakeCore(), _steppers(path, take_up_um=7)).run()  # type: ignore[arg-type]
    with h5py.File(path, "r") as h5_file:
        group = h5_file["entry/maps/map_0001/metadata"]
        metadata = json.loads(group["summary_json"][()])
        assert metadata["sample_take_up_um"] == 7
        assert metadata["inner_take_up_um"] == 7
        assert metadata["tilt_correction"] is None


def test_piezo_scan_is_still_serpentine(tmp_path: Path) -> None:
    core = _FakeCore()
    config = replace(
        _piezo_config(tmp_path / "piezo.h5"),
        sample_area=ScanArea(1, 1, 1, "Center", take_up_um=5),
    )
    _PLMapWorker(core, config).run()  # type: ignore[arg-type]
    piezo = [(x, y) for device, x, y in core.moves if device == "Piezo"]
    assert piezo[:4] == [(-0.1, -0.1), (0.1, -0.1), (0.1, 0.1), (-0.1, 0.1)]
    assert len(piezo) == 17


# ---------------------------- tilt correction -----------------------------


def _tilt(**kwargs: Any) -> TiltResult:
    """Return a tilt of 1 µm in X and -2 µm in Y per µm."""
    values: dict[str, Any] = {
        "plane": TiltPlane(0, 0, 50, 1.0, -2.0),
        "points": ((0, 0, 50), (1, 0, 51), (0, 1, 48)),
        "fit_error_um": 0.0,
        "drift_um": 0.1,
        "height_um": 3.0,
        "piezo_z_range_um": (0, 100),
        "focus_z_um": 0.0,
        "focus_z_moved_um": 0.0,
        "center_um": (0.0, 0.0),
    }
    return TiltResult(**{**values, **kwargs})


@pytest.mark.parametrize("mode", ["spectro", "piezo"])
def test_map_follows_the_tilt(tmp_path: Path, mode: str) -> None:
    path = tmp_path / "tilt.h5"
    config = _config(path) if mode == "spectro" else _piezo_config(path)
    config = replace(
        config, piezo_z_stage="PiezoZ", focus_z_stage="Focus", tilt=_tilt()
    )
    core = _FakeCore()
    core.z["PiezoZ"] = 44.0
    heights: list[float] = []
    core.after_image = lambda: heights.append(core.z["PiezoZ"])
    _PLMapWorker(core, config).run()  # type: ignore[arg-type]

    # the Focus Z stage never moves, and the piezo goes back
    assert {device for device, _ in core.z_moves} == {"PiezoZ"}
    assert core.z_moves[-1] == ("PiezoZ", 44.0)
    with h5py.File(path, "r") as h5_file:
        map_group = h5_file["entry/maps/map_0001"]
        assert map_group.attrs["status"] == "complete"
        records = [json.loads(r) for r in map_group["metadata/frame_records"]]
        assert len(records) == len(heights) == 16
        for record, height in zip(records, heights, strict=True):
            x, y = record["sample_plane_position_um"]
            z = record["event"]["metadata"]["piezo_z_um"]
            assert z == pytest.approx(50 + x - 2 * y)
            assert height == pytest.approx(z, abs=2e-3)
        metadata = json.loads(map_group["metadata/summary_json"][()])
        assert metadata["piezo_z_stage"] == "PiezoZ"
        assert metadata["tilt_correction"]["plane"]["slope_y"] == -2
        assert metadata["tilt_correction"]["drift_um"] == 0.1


def test_map_does_not_start_if_the_tilt_is_out_of_reach(tmp_path: Path) -> None:
    path = tmp_path / "tilt-range.h5"
    config = replace(
        _config(path), piezo_z_stage="PiezoZ", tilt=_tilt(piezo_z_range_um=(0, 50.5))
    )
    core = _FakeCore()
    errors: list[str] = []
    worker = _PLMapWorker(core, config)  # type: ignore[arg-type]
    worker.failed.connect(errors.append)
    worker.run()
    assert "Check the tilt again" in errors[0]
    assert not core.moves and not core.z_moves
    assert not path.exists()


class _TiltedCore(_FakeCore):
    """The signal depends on how well a tilted sample is in focus."""

    height = 50.0
    max_moves = 1_000_000

    def getImage(self) -> np.ndarray:
        if self.after_image is not None:
            self.after_image()
        x, y = self.getXYPosition("Sample")
        # in a map, the piezo moves the sample as well
        px, py = self.getXYPosition("Piezo")
        tilt = 0.5 * (x + px) - 0.2 * (y + py)
        in_focus = self.height + tilt - self.getPosition("Focus")
        signal = 500 / (1 + ((self.getPosition("PiezoZ") - in_focus) / 3) ** 2)
        return np.full((1, 3), 1000 + signal)

    def setXYPosition(self, device: str, x: float, y: float) -> None:
        if len(self.moves) >= self.max_moves:
            raise RuntimeError("sample stage failed")
        super().setXYPosition(device, x, y)


def _tilt_worker(
    core: Any, config: PLMapConfig
) -> tuple[_PLTiltCheckWorker, dict[str, list]]:
    worker = _PLTiltCheckWorker(
        core,
        config,
        pattern="corners_center",
        sweep_step_um=1,
        z_range_fallback=(0, 100),
    )
    log: dict[str, list] = {"checked": [], "failed": [], "statusChanged": []}
    for name, values in log.items():
        getattr(worker, name).connect(values.append)
    return worker, log


def _tilt_config(path: Path) -> PLMapConfig:
    return replace(
        _piezo_config(path),
        sample_area=ScanArea(20, 20, 10, "Center", take_up_um=5),
        piezo_z_stage="PiezoZ",
        focus_z_stage="Focus",
    )


def test_tilt_check_worker_piezo_only(tmp_path: Path) -> None:
    """Without a sample scan, the piezo XY moves to the leveling points."""
    core = _TiltedCore()
    core.xy["Sample"] = (3.0, 4.0)
    core.xy["Piezo"] = (40.0, 40.0)
    config = replace(
        _tilt_config(tmp_path / "check.h5"),
        mode="piezo_only",
        piezo_area=ScanArea(20, 20, 10, "Center"),
    )
    worker, log = _tilt_worker(core, config)
    worker.run()

    assert log["statusChanged"] == ["complete"] and not log["failed"]
    (result,) = log["checked"]
    assert result.plane.slope_x == pytest.approx(0.5, abs=0.01)
    assert result.plane.slope_y == pytest.approx(-0.2, abs=0.01)
    # only the piezo moved, and it is back in the center
    assert {device for device, *_ in core.moves} == {"Piezo"}
    assert core.xy["Piezo"] == (40.0, 40.0)
    assert core.xy["Sample"] == (3.0, 4.0)

    # a map follows the tilt over the piezo scan
    _PLMapWorker(core, replace(config, tilt=result)).run()  # type: ignore[arg-type]
    with h5py.File(config.output_path, "r") as h5_file:
        map_group = h5_file["entry/maps/map_0001"]
        assert map_group.attrs["status"] == "complete"
        assert map_group["data/spectra"][...].min() > 1499


def test_tilt_check_worker(tmp_path: Path) -> None:
    core = _TiltedCore()
    core.xy["Sample"] = (3.0, 4.0)
    core.height = 110.0
    config = _tilt_config(tmp_path / "check.h5")
    worker, log = _tilt_worker(core, config)
    worker.run()

    assert log["statusChanged"] == ["complete"] and not log["failed"]
    (result,) = log["checked"]
    assert result.plane.slope_x == pytest.approx(0.5, abs=0.01)
    assert result.plane.slope_y == pytest.approx(-0.2, abs=0.01)
    assert result.center_um == (3.0, 4.0)
    # the sample was too high for the piezo, and then close to the end of its range
    assert core.z["Focus"] == result.focus_z_um == pytest.approx(60.7, abs=0.2)
    assert result.centered_um == pytest.approx(-35.7, abs=0.2)
    assert core.z["PiezoZ"] == pytest.approx(50, abs=0.2)
    assert core.xy["Sample"] == (3.0, 4.0)
    assert {device for device, *_ in core.moves} == {"Sample"}

    # a map can use the result right away
    _PLMapWorker(core, replace(config, tilt=result)).run()  # type: ignore[arg-type]
    with h5py.File(config.output_path, "r") as h5_file:
        map_group = h5_file["entry/maps/map_0001"]
        assert map_group.attrs["status"] == "complete"
        # in focus everywhere
        assert map_group["data/spectra"][...].min() > 1499


def test_tilt_check_worker_restores_stages(tmp_path: Path) -> None:
    config = _tilt_config(tmp_path / "check.h5")
    # canceled after Focus Z was moved
    core = _TiltedCore()
    core.height = 110.0
    core.z["PiezoZ"] = 33.0
    worker, log = _tilt_worker(core, config)
    core.after_image = lambda: worker.cancel() if core.getPosition("Focus") else None
    worker.run()
    assert log["statusChanged"] == ["canceled"]
    assert not log["failed"] and not log["checked"]
    assert core.z == {"Focus": 0, "PiezoZ": 33.0}
    assert ("Focus", 25) in core.z_moves
    assert core.xy["Sample"] == (0, 0)

    # no signal
    core = _TiltedCore()
    core.getImage = lambda: np.ones((1, 3))  # type: ignore[method-assign]
    worker, log = _tilt_worker(core, config)
    worker.run()
    assert log["statusChanged"] == ["error"]
    assert "focus by hand" in log["failed"][0]
    assert core.xy["Sample"] == (0, 0)
    assert not log["checked"]


def test_tilt_check_fails_if_the_sample_does_not_return(tmp_path: Path) -> None:
    """A map must not start around the wrong position."""
    config = _tilt_config(tmp_path / "check.h5")
    reference = _TiltedCore()
    _tilt_worker(reference, config)[0].run()

    core = _TiltedCore()
    core.max_moves = len(reference.moves) - 1  # all but the last one
    worker, log = _tilt_worker(core, config)
    worker.run()
    assert log["statusChanged"] == ["error"]
    assert log["failed"] == ["sample stage failed"]
    assert not log["checked"]


def test_tilt_check_respects_the_stage_guard(
    mmcore: CMMCorePlus, settings: Settings, tmp_path: Path
) -> None:
    """Focus Z is not moved where the user does not want it."""
    _define_stages(mmcore)
    guarded = install_stage_guard(mmcore)
    settings.protected_z_stage = "Z"
    settings.z_limit_um = 10.0
    mmcore.setPosition("Z1", 20)
    mmcore.waitForDevice("Z1")

    def image(*_: object) -> np.ndarray:
        in_focus = 110 - mmcore.getPosition("Z")
        signal = 500 / (1 + ((mmcore.getPosition("Z1") - in_focus) / 3) ** 2)
        return np.full((1, 3), 1000 + signal)

    guarded.snapImage = lambda *_: None  # type: ignore[method-assign]
    guarded.getImage = image  # type: ignore[method-assign, assignment]
    config = replace(
        _tilt_config(tmp_path / "check.h5"),
        sample_stage="XY",
        piezo_stage="Piezo",
        piezo_z_stage="Z1",
        focus_z_stage="Z",
    )
    worker, log = _tilt_worker(guarded, config)
    worker.run()
    assert log["statusChanged"] == ["error"]
    assert "above your limit" in log["failed"][0]
    assert mmcore.getPosition("Z") == 0
    assert mmcore.getPosition("Z1") == 20


@pytest.fixture
def tilt_widget(qtbot, mmcore) -> PLMappingWidget:
    _define_stages(mmcore)
    widget = PLMappingWidget(mmcore=mmcore)
    qtbot.addWidget(widget)
    widget.mode.setCurrentIndex(widget.mode.findData("piezo"))
    widget.path.setText("tilt-map")
    return widget


def test_pl_mapping_widget_tilt_settings(
    tilt_widget: PLMappingWidget, settings: Settings, mmcore: CMMCorePlus
) -> None:
    group = tilt_widget.tilt_group
    assert group.pattern.text() == "4 corners + center"
    assert group.z_range.text() == "0 to 20 µm (Settings)"
    assert group.stages.text() == "Piezo Z: Z1, Focus Z: Z"

    settings.update(pl_map_tilt_pattern="three_corners", pl_map_piezo_z_max_um=80.0)
    assert group.pattern.text() == "3 corners"
    assert group.z_range.text() == "0 to 80 µm (Settings)"

    # the stage guard must watch the Z stage that a tilt check may move
    install_stage_guard(mmcore)
    settings.update(protected_z_stage="Z1")
    assert "not protected" in group.stages.text()
    settings.update(protected_z_stage="Z")
    assert "not protected" not in group.stages.text()

    _set_stage(focus_z=None)
    assert group.stages.text() == "Piezo Z: Z1, Focus Z: not set"
    tilt_widget.check_tilt()
    assert tilt_widget._worker is None
    assert "No Focus Z stage" in tilt_widget.status.text()


def test_pl_mapping_widget_checks_the_tilt_before_a_map(
    tilt_widget: PLMappingWidget, mmcore: CMMCorePlus, monkeypatch, settings: Settings
) -> None:
    widget = tilt_widget
    started: list[tuple[Any, PLMapConfig, str]] = []

    def start(worker: Any, config: PLMapConfig, task: str) -> None:
        started.append((worker, config, task))
        widget._task = task

    monkeypatch.setattr(widget, "_start_worker", start)

    def tasks() -> list[str]:
        names = [task for *_, task in started]
        started.clear()
        return names

    # off by default
    widget.start_mapping()
    assert started[-1][1].tilt is None
    assert tasks() == ["Mapping"]

    widget.tilt_group.enabled.setChecked(True)
    widget.start_mapping()
    worker = started[-1][0]
    assert tasks() == ["Tilt check"]
    worker.checked.emit(_tilt())
    widget._on_finished("complete")
    assert started[-1][1].tilt == _tilt()
    assert started[-1][0]._config.tilt == _tilt()
    assert tasks() == ["Mapping"]
    assert "Height difference 3.00 µm" in widget.tilt_group.result.text()
    widget._on_finished("complete")
    assert tasks() == []

    def needs_check() -> bool:
        """Start a map. If the tilt is checked first, do that but cancel the map."""
        widget.start_mapping()
        worker = started[-1][0]
        checked = isinstance(worker, _PLTiltCheckWorker)
        if checked:
            widget.cancel_mapping()
            x, y = mmcore.getXYPosition("XY")
            z = mmcore.getPosition("Z")
            worker.checked.emit(_tilt(center_um=(x, y), focus_z_um=z))
            widget._on_finished("complete")
        assert tasks() == (["Tilt check"] if checked else ["Mapping"])
        return checked

    # the result is used again ...
    assert not needs_check()
    # ... unless something changed
    widget.sample_group.width.setValue(33)
    assert needs_check()
    assert not needs_check()
    settings.update(pl_map_tilt_pattern="three_corners")
    assert needs_check()
    assert not needs_check()
    mmcore.setPosition("Z", 5)
    mmcore.waitForDevice("Z")
    assert needs_check()
    assert not needs_check()
    mmcore.setXYPosition("XY", 50, 50)
    mmcore.waitForDevice("XY")
    assert needs_check()
    assert not needs_check()

    _set_stage(focus_z="Z1")
    widget.start_mapping()
    assert widget.status.text() == "Piezo Z and Focus Z must be different stages"
    assert tasks() == []

    # piezo only: the tilt is checked as well, and again once the piezo XY moved
    _set_stage(focus_z="Z")
    widget.mode.setCurrentIndex(widget.mode.findData("piezo_only"))
    assert needs_check()
    assert not needs_check()
    mmcore.setXYPosition("Piezo", 3, 4)
    mmcore.waitForDevice("Piezo")
    assert needs_check()
    assert not needs_check()
    # ... and once the sample stage moved, with the sample on it
    mmcore.setXYPosition("XY", 10, 10)
    mmcore.waitForDevice("XY")
    assert needs_check()


def test_pl_mapping_widget_asks_before_using_an_old_tilt_check(
    tilt_widget: PLMappingWidget, mmcore: CMMCorePlus, monkeypatch
) -> None:
    widget = tilt_widget
    started: list[str] = []

    def start(_worker: Any, _config: PLMapConfig, task: str) -> None:
        started.append(task)
        widget._task = task

    monkeypatch.setattr(widget, "_start_worker", start)
    answers: list[bool | None] = []
    asked: list[float] = []

    def confirm(age_s: float) -> bool | None:
        asked.append(age_s)
        return answers.pop(0)

    monkeypatch.setattr(widget, "_confirm_tilt_reuse", confirm)
    x, y = mmcore.getXYPosition("XY")
    tilt = _tilt(center_um=(x, y), focus_z_um=mmcore.getPosition("Z"))

    def run(answer: bool | None = None) -> list[str]:
        """Start a map, with an answer if asked. Return what was started."""
        answers[:] = [answer]
        started.clear()
        widget.start_mapping()
        if started == ["Tilt check"]:
            widget._on_tilt_checked(tilt)
            widget._on_finished("complete")
        if started:
            widget._on_finished("complete")
        return list(started)

    def age(seconds: float) -> None:
        assert widget._tilt is not None
        key, result, _ = widget._tilt
        widget._tilt = (key, result, time.monotonic() - seconds)

    widget.tilt_group.enabled.setChecked(True)
    assert run() == ["Tilt check", "Mapping"]
    assert "(checked 1 s ago)" in widget.tilt_group.result.text()
    # used again without asking while it is recent
    age(_pl_mapping.TILT_REUSE_S - 10)
    assert run() == ["Mapping"]
    assert not asked

    age(400)
    widget._update_time()
    assert "(checked 7 min ago)" in widget.tilt_group.result.text()
    assert run(True) == ["Mapping"]  # "Use it"
    assert asked == [pytest.approx(400, abs=5)]
    age(400)
    assert run(None) == []  # "Cancel"
    assert widget.status.text() == "Nothing was started"
    age(400)
    assert run(False) == ["Tilt check", "Mapping"]  # "Check again"
    assert len(asked) == 3


def test_pl_mapping_widget_says_why_the_tilt_is_checked_again(
    tilt_widget: PLMappingWidget, mmcore: CMMCorePlus, monkeypatch
) -> None:
    """A recent tilt check that no longer applies is not used, and the user sees why."""
    widget = tilt_widget
    started: list[str] = []

    def start(_worker: Any, _config: PLMapConfig, task: str) -> None:
        started.append(task)
        widget._task = task

    monkeypatch.setattr(widget, "_start_worker", start)
    monkeypatch.setattr(widget, "_tilt_check_seconds", lambda _config: 120.0)
    widget.tilt_group.enabled.setChecked(True)
    focus_z = mmcore.getPosition("Z")
    widget.start_mapping()
    widget._on_tilt_checked(_tilt(focus_z_um=focus_z))
    widget._on_finished("complete")
    widget._on_finished("complete")
    widget._update_time()
    assert "tilt check" not in widget.time_label.text()

    # Focus Z moved: the tilt plane is no longer in focus
    mmcore.setPosition("Z", focus_z + 1.25)
    mmcore.waitForDevice("Z")
    widget._update_time()
    assert "for tilt check" in widget.time_label.text()
    started.clear()
    widget.start_mapping()
    assert started == ["Tilt check"]
    reason = "Z moved by +1.25 µm since the last check"
    assert widget.tilt_group.result.text() == f"Checking again, as {reason}…"
    widget._on_tilt_checked(_tilt(focus_z_um=focus_z + 1.25))
    widget._on_finished("complete")
    assert started == ["Tilt check", "Mapping"]
    widget._on_finished("complete")
    assert f"the tilt was checked again, as {reason}" in widget.status.text()


def test_pl_mapping_widget_shows_what_runs_and_how_long(
    tilt_widget: PLMappingWidget, mmcore: CMMCorePlus, monkeypatch
) -> None:
    """The text above the progress bar says what runs, and splits up the time."""
    widget = tilt_widget
    for worker in (_PLTiltCheckWorker, _PLMapWorker):
        monkeypatch.setattr(worker, "start", lambda self: None)
    monkeypatch.setattr(widget, "_tilt_check_seconds", lambda _config: 120.0)
    widget.tilt_group.enabled.setChecked(True)
    widget.start_mapping()
    text = widget.time_label.text()
    assert text.startswith("Checking tilt: "), text
    assert "left (2 min for tilt check + " in text
    assert " for measurement), ends about " in text

    x, y = mmcore.getXYPosition("XY")
    widget._on_tilt_checked(_tilt(center_um=(x, y), focus_z_um=mmcore.getPosition("Z")))
    widget._on_finished("complete")
    assert isinstance(widget._worker, _PLMapWorker)
    text = widget.time_label.text()
    assert text.startswith("Measuring: "), text
    assert "tilt check" not in text
    widget._on_finished("complete")

    # a tilt check on its own
    widget.check_tilt()
    text = widget.time_label.text()
    assert text.startswith("Checking tilt: 2 min left, ends about "), text


@pytest.mark.parametrize("status", ["error", "canceled"])
def test_pl_mapping_widget_failed_tilt_check_starts_no_map(
    tilt_widget: PLMappingWidget, monkeypatch, status: str
) -> None:
    widget = tilt_widget
    started: list[str] = []

    def start(_worker: Any, _config: PLMapConfig, task: str) -> None:
        started.append(task)
        widget._task = task

    monkeypatch.setattr(widget, "_start_worker", start)
    widget.tilt_group.enabled.setChecked(True)
    widget.start_mapping()
    widget._on_finished(status)
    assert started == ["Tilt check"]
    assert widget.tilt_group.result.text() == "Not checked"
    # ... not even once a later check succeeds
    widget.check_tilt()
    widget._on_tilt_checked(_tilt())
    widget._on_finished("complete")
    assert started == ["Tilt check", "Tilt check"]


def test_pl_mapping_widget_shows_why_the_tilt_check_failed(
    tilt_widget: PLMappingWidget, monkeypatch: pytest.MonkeyPatch
) -> None:
    widget = tilt_widget

    def start(_worker: Any, _config: PLMapConfig, task: str) -> None:
        widget._task = task

    monkeypatch.setattr(widget, "_start_worker", start)
    widget.check_tilt()
    widget._on_failed("No clear maximum of the PL signal")
    widget._on_finished("error")
    assert widget.tilt_group.result.text() == (
        "Failed: No clear maximum of the PL signal"
    )


def _fake_tilted_sample(
    widget: PLMappingWidget,
    mmcore: CMMCorePlus,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    on_image: Callable[[], None] = lambda: None,
) -> None:
    """Make the demo camera see a tilted sample, and set up a small map."""
    # the demo piezo has no limits of its own: give it room for the sample
    Settings.instance().update(pl_map_piezo_z_max_um=100.0)

    def image(*_: object) -> np.ndarray:
        on_image()
        x, y = mmcore.getXYPosition("XY")
        in_focus = 50 + 0.5 * x - 0.2 * y
        signal = 500 / (1 + ((mmcore.getPosition("Z1") - in_focus) / 10) ** 2)
        return np.full((1, 3), 1000 + signal)

    monkeypatch.setattr(mmcore, "snapImage", lambda *_: None)
    monkeypatch.setattr(mmcore, "getImage", image)
    monkeypatch.setattr(mmcore, "getImageWidth", lambda: 3)
    monkeypatch.setattr(mmcore, "getImageHeight", lambda: 1)
    monkeypatch.setattr(
        _pl_mapping,
        "_excitation_properties",
        lambda *_: ({"PowerSetpoint": "1"}, "1"),
    )
    widget.sample_group.step.setValue(5)
    widget.sample_group._spins["take_up_um"].setValue(2)
    widget.piezo_group.step.setValue(0.5)
    widget.tilt_group.sweep_step.setValue(5)
    widget.tilt_group.enabled.setChecked(True)
    widget.path.setText(str(tmp_path / "tilt-map.h5"))


def test_pl_mapping_widget_stop_tilt_check(
    qtbot: QtBot,
    tilt_widget: PLMappingWidget,
    mmcore: CMMCorePlus,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The Check tilt button stops a running check and the stages go back."""
    widget = tilt_widget
    images: list[None] = []
    _fake_tilted_sample(
        widget, mmcore, monkeypatch, tmp_path, lambda: images.append(None)
    )
    for stage, z in (("Z", 7.0), ("Z1", 33.0)):
        mmcore.setPosition(stage, z)
        mmcore.waitForDevice(stage)
    start = tuple(mmcore.getXYPosition("XY"))
    button = widget.tilt_group.check_button

    # a map that waits for the check is not started either
    widget.start_mapping()
    assert button.text() == "Stop tilt check"
    qtbot.waitUntil(lambda: len(images) > 15, timeout=10_000)
    assert widget._worker is not None
    button.click()
    assert not button.isEnabled()  # until the stages are back
    qtbot.waitUntil(
        lambda: widget.status.text() == "Tilt check canceled", timeout=10_000
    )
    assert widget._worker.wait(5000)

    assert button.text() == "Check tilt"
    assert button.isEnabled() and widget.tilt_group.enabled.isEnabled()
    assert widget.tilt_group.result.text() == "Not checked"
    assert widget.start_button.isEnabled()
    assert tuple(mmcore.getXYPosition("XY")) == pytest.approx(start, abs=0.1)
    assert mmcore.getPosition("Z") == pytest.approx(7.0, abs=0.01)
    assert mmcore.getPosition("Z1") == pytest.approx(33.0, abs=0.01)
    assert not (tmp_path / "tilt-map.h5").exists()


def test_pl_mapping_widget_tilt_check_and_map(
    qtbot,
    tilt_widget: PLMappingWidget,
    mmcore: CMMCorePlus,
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Run a tilt check and a map with the real worker threads."""
    widget = tilt_widget
    _fake_tilted_sample(widget, mmcore, monkeypatch, tmp_path)

    widget.start_mapping()
    # the tilt is checked first: only its button can be used, to stop it
    assert widget.tilt_group.check_button.text() == "Stop tilt check"
    assert widget.tilt_group.check_button.isEnabled()
    assert not widget.tilt_group.enabled.isEnabled()
    qtbot.waitUntil(
        lambda: widget.status.text().startswith(("Mapping complete", "Error")),
        timeout=60_000,
    )
    assert widget.status.text().startswith("Mapping complete")
    assert "Height difference" in widget.tilt_group.result.text()
    assert widget.tilt_group.isEnabled()
    worker = widget._worker
    assert worker is not None
    assert worker.wait(5000)
    with h5py.File(tmp_path / "tilt-map.h5", "r") as h5_file:
        group = h5_file["entry/maps/map_0001"]
        assert group.attrs["status"] == "complete"
        metadata = json.loads(group["metadata/summary_json"][()])
        plane = metadata["tilt_correction"]["plane"]
        assert plane["slope_x"] == pytest.approx(0.5, abs=0.05)
