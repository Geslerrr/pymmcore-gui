"""Tests of the automatic integration time and the queue, on a simulated microscope."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np
import pytest
from pymmcore_plus import DeviceType

from pymmcore_gui.widgets.CustomWidgets import _pl_mapping, _pl_queue, _pl_stages
from pymmcore_gui.widgets.CustomWidgets._pl_mapping import (
    FoundTimes,
    PLMapConfig,
    ScanArea,
    _dark_correction,
    _PLExposureWorker,
    _PLQueueWorker,
)
from pymmcore_gui.widgets.CustomWidgets._pl_queue import (
    LightState,
    MapOutcome,
    MapSetup,
    PowerStep,
    StagePositions,
    Task,
    current_objective,
    queue_tasks,
)
from pymmcore_gui.widgets.CustomWidgets._pl_stages import PLStages
from pymmcore_gui.widgets.CustomWidgets._pl_tilt import TiltPlane, TiltResult
from pymmcore_gui.widgets.CustomWidgets._pl_time import MapSize, MapTimes, Timing

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

FULL_SCALE = 65535
PIXELS = 64
LASERS = ("Cube405", "Cube640")
# Focus Z position at which each objective is in focus, with the piezo at 50 µm and
# the sample at CENTER
FOCUS = {"10X": 1000.0, "100X": 1200.0}
CENTER = {"10X": (0.0, 0.0), "100X": (300.0, 200.0)}
STAGES = PLStages("Sample", "Spectro", "Piezo", "PiezoZ", "Focus")


class Microscope:
    """A simulated PL microscope, with the part of CMMCorePlus that the maps use.

    It has two lasers like the Coherent Cube, a spectrometer that behaves like the
    CCS100, motorized objectives, and a tilted sample with a bright spot.
    """

    def __init__(self) -> None:
        self.log: list[tuple[Any, ...]] = []
        self.xy = dict.fromkeys(("Sample", "Spectro", "Piezo"), (0.0, 0.0))
        self.z = {"PiezoZ": 50.0, "Focus": FOCUS["10X"]}
        self.objective = "10X"
        self.power = dict.fromkeys(LASERS, 5.0)
        self.is_open = {"Cube405": True, "Cube640": False}
        self.exposure = 100.0
        self.dark_correction = "On"
        self.timeout = 5000
        # things that can go wrong
        self.stuck_turret = False
        self.broken_lasers: set[str] = set()
        self.before: Callable[[tuple[Any, ...]], None] = lambda entry: None
        self.focus_drift = 0.0  # µm per spectrum
        self.spectra = 0
        self.slope = (0.02, -0.01)

    def add(self, *entry: Any) -> None:
        self.before(entry)
        self.log.append(entry)

    # ------------------------------- stages -------------------------------

    def getXYPosition(self, stage: str) -> tuple[float, float]:
        return self.xy[stage]

    def setXYPosition(self, stage: str, x: float, y: float) -> None:
        self.add("xy", stage, (x, y))
        self.xy[stage] = (x, y)

    def getPosition(self, stage: str) -> float:
        return self.z[stage]

    def setPosition(self, stage: str, z: float) -> None:
        self.add("z", stage, z)
        self.z[stage] = z

    def getFocusDirection(self, _stage: str) -> int:
        return 0

    def waitForDevice(self, _device: str) -> None:
        pass

    # ------------------------------ objective ------------------------------

    def getCurrentConfig(self, group: str) -> str:
        if group != "Objective":
            raise RuntimeError("no such group")
        return self.objective

    def getConfigData(self, _group: str, _preset: str) -> list[object]:
        return []

    def setConfig(self, group: str, preset: str) -> None:
        assert group == "Objective"
        self.add("objective", preset)
        if not self.stuck_turret:
            self.objective = preset

    def waitForConfig(self, _group: str, _preset: str) -> None:
        pass

    # ------------------------------ properties ------------------------------

    def _properties(self, device: str) -> dict[str, str]:
        if device in LASERS:
            output = self.power[device] if self.is_open[device] else 0.0
            if device in self.broken_lasers:
                output = 0.0
            return {
                "PowerSetpoint": f"{self.power[device]:.4f}",
                "PowerReadback": f"{output:.4f}",
            }
        assert device == "CCS100"
        return {
            "Exposure": f"{self.exposure:.4f}",
            "DarkCorrection": self.dark_correction,
            "WavelengthCoefficients": "400 1",
            "SerialNumber": "simulated",
        }

    def getDevicePropertyNames(self, device: str) -> list[str]:
        return list(self._properties(device))

    def hasProperty(self, device: str, name: str) -> bool:
        return name in self._properties(device)

    def getProperty(self, device: str, name: str) -> str:
        return self._properties(device)[name]

    def setProperty(self, device: str, name: str, value: Any) -> None:
        self.add("property", device, name, str(value))
        if name == "PowerSetpoint":
            # like the Cube, ignore a power that is out of range
            if 0.1 <= float(value) <= 50:
                self.power[device] = float(value)
        elif name == "DarkCorrection":
            if value == "On":
                assert not any(self.is_open.values()), "dark spectrum with light"
            self.dark_correction = str(value)
        else:
            raise AssertionError(name)

    def hasPropertyLimits(self, _device: str, name: str) -> bool:
        return name in ("PowerSetpoint", "Exposure")

    def getPropertyLowerLimit(self, _device: str, name: str) -> float:
        return {"PowerSetpoint": 0.1, "Exposure": 0.01}[name]

    def getPropertyUpperLimit(self, _device: str, name: str) -> float:
        return {"PowerSetpoint": 50.0, "Exposure": 60000.0}[name]

    # ------------------------------- shutters -------------------------------

    def getDeviceType(self, device: str) -> DeviceType:
        return DeviceType.Shutter if device in LASERS else DeviceType.Camera

    def getLoadedDevicesOfType(self, device_type: DeviceType) -> tuple[str, ...]:
        assert device_type == DeviceType.Shutter
        return LASERS

    def getShutterDevice(self) -> str:
        return ""

    def setShutterDevice(self, device: str) -> None:
        raise AssertionError(device)

    def getAutoShutter(self) -> bool:
        return False

    def getShutterOpen(self, device: str) -> bool:
        return self.is_open[device]

    def setShutterOpen(self, device: str, state: bool) -> None:
        self.add("laser", device, state)
        self.is_open[device] = state

    # ----------------------------- spectrometer -----------------------------

    def getCameraDevice(self) -> str:
        return "CCS100"

    def getImageBitDepth(self) -> int:
        return 16

    def getImageWidth(self) -> int:
        return PIXELS

    def getImageHeight(self) -> int:
        return 1

    def getExposure(self) -> float:
        return self.exposure

    def setExposure(self, exposure: float) -> None:
        self.add("exposure", exposure)
        if exposure != self.exposure:
            self.dark_correction = "Off"
        self.exposure = exposure

    def in_focus(self) -> float:
        """Return the piezo Z position that is in focus now."""
        x, y = self.xy["Sample"]
        x0, y0 = CENTER[self.objective]
        tilt = self.slope[0] * (x - x0) + self.slope[1] * (y - y0)
        moved = self.z["Focus"] - FOCUS[self.objective]
        return 50.0 + tilt - moved + self.focus_drift * self.spectra

    def signal(self) -> float:
        """Return the height of the PL peak in counts per ms."""
        light = sum(self.power[laser] ** 0.9 for laser in LASERS if self.is_open[laser])
        if self.broken_lasers:
            light = 0.0
        x, y = self.xy["Sample"]
        x0, y0 = CENTER[self.objective]
        bright_spot = 1 + 2 * np.exp(-((x - x0 - 5) ** 2 + (y - y0 + 5) ** 2) / 20)
        magnification = float(self.objective[:-1])
        distance = (self.z["PiezoZ"] - self.in_focus()) * magnification**0.5 / 10
        return float(20 * light * bright_spot * magnification**0.5 / (1 + distance**2))

    def snapImage(self) -> None:
        self.add("snap", self.exposure)
        self.spectra += 1
        pixels = np.arange(PIXELS)
        peak = np.exp(-(((pixels - PIXELS / 2) / 6) ** 2))
        dark = 0 if self.dark_correction == "On" else 1500 + 0.5 * self.exposure
        counts = self.signal() * self.exposure * peak + dark
        self.image = np.clip(np.round(counts), 0, FULL_SCALE).astype(np.uint16)

    def getImage(self) -> np.ndarray:
        return self.image[None, :]

    # ------------------------------- settings -------------------------------

    def getTimeoutMs(self) -> int:
        return self.timeout

    def setTimeoutMs(self, timeout: int) -> None:
        self.timeout = timeout


@pytest.fixture(autouse=True)
def fast(monkeypatch: pytest.MonkeyPatch) -> None:
    """Don't wait for the simulated devices."""
    monkeypatch.setattr(_pl_stages, "SETTLE_POLL_S", 0)
    monkeypatch.setattr(_pl_queue, "OBJECTIVE_TIMEOUT_S", 0.05)
    monkeypatch.setattr(_pl_mapping.time, "sleep", lambda _s: None)


@pytest.fixture
def scope() -> Microscope:
    return Microscope()


def make_config(path: Path, **kwargs: Any) -> PLMapConfig:
    """10 x 10 µm in steps of 5 µm, with 2 x 2 Spectro positions each."""
    values: dict[str, Any] = {
        "sample_stage": "Sample",
        "spectro_stage": "Spectro",
        "sample_area": ScanArea(10, 10, 5, "Center", take_up_um=2),
        "spectro_area": ScanArea(1, 1, 1, "Center"),
        "exposure_ms": 100,
        "excitation_device": "Cube405",
        "output_path": path,
        "piezo_stage": "Piezo",
        "piezo_area": ScanArea(1, 1, 1, "Center"),
        "piezo_z_stage": "PiezoZ",
        "focus_z_stage": "Focus",
    }
    return PLMapConfig(**{**values, **kwargs})


def make_tilt(scope: Microscope) -> TiltResult:
    """Return the tilt of the simulated sample, where it is now."""
    x, y = scope.xy["Sample"]
    plane = TiltPlane(x, y, scope.in_focus(), *scope.slope)
    return TiltResult(
        plane=plane,
        points=(),
        fit_error_um=0,
        drift_um=0,
        height_um=0.3,
        piezo_z_range_um=(0, 100),
        focus_z_um=scope.z["Focus"],
        focus_z_moved_um=0,
        center_um=(x, y),
    )


def search(
    scope: Microscope, config: PLMapConfig, powers: list[float] | None, **kwargs: Any
) -> tuple[FoundTimes | None, dict[str, list[Any]]]:
    """Run an integration time search. Return its result and its signals."""
    options = {"target": 0.6, "longest_ms": 10_000, "wait_s": 0, **kwargs}
    worker = _PLExposureWorker(scope, config, powers=powers, **options)  # type: ignore[arg-type]
    log: dict[str, list[Any]] = {"statusChanged": [], "failed": [], "warning": []}
    for name, values in log.items():
        getattr(worker, name).connect(values.append)
    found: list[FoundTimes] = []
    worker.found.connect(found.append)
    worker.run()
    return (found[0] if found else None), log


def make_setup(
    scope: Microscope,
    config: PLMapConfig,
    powers: list[float],
    *,
    tilt: bool = True,
    **kwargs: Any,
) -> MapSetup:
    """Set up maps where the microscope is now, as the widget does."""
    if tilt:
        config = replace(config, tilt=make_tilt(scope))
    found, log = search(scope, config, powers)
    assert found is not None, log
    values: dict[str, Any] = {
        "config": config,
        "steps": tuple(
            PowerStep(time.power or 0, time.exposure_ms, time.level, 0.1)
            for time in found.times
        ),
        "size": MapSize(9, 4, 4, 1, "CCS100", "Sample", "Spectro"),
        "stages": STAGES,
        "positions": StagePositions.read(scope, STAGES),  # type: ignore[arg-type]
        "objective": current_objective(scope),  # type: ignore[arg-type]
        "light": found.light,
        "dark_correction": found.dark_correction,
        "sweep_step_um": 2.0,
    }
    return MapSetup(**{**values, **kwargs})


def go_to_100x(scope: Microscope) -> None:
    """Change the objective by hand."""
    scope.objective = "100X"
    scope.z["Focus"] = FOCUS["100X"]
    scope.xy["Sample"] = CENTER["100X"]


class Run:
    """A queue that was run, and what it reported."""

    def __init__(
        self,
        scope: Microscope,
        setups: list[MapSetup],
        *,
        retract_um: float | None = 500.0,
        cancel_at: int | None = None,
        **kwargs: Any,
    ) -> None:
        scope.log.clear()
        self.worker = _PLQueueWorker(scope, setups, retract_um=retract_um, **kwargs)  # type: ignore[arg-type]
        self.status: list[str] = []
        self.errors: list[str] = []
        self.tasks: list[Task] = []
        self.times: list[MapTimes] = []
        self.progress: list[tuple[int, int]] = []
        self.outcomes: dict[tuple[int, int], MapOutcome] = {}
        self.worker.statusChanged.connect(self.status.append)
        self.worker.failed.connect(self.errors.append)
        self.worker.taskStarted.connect(self.tasks.append)
        self.worker.timed.connect(self.times.append)
        self.worker.progressChanged.connect(lambda *p: self.progress.append(p))
        self.worker.mapChanged.connect(
            lambda setup, step, outcome: self.outcomes.update({(setup, step): outcome})
        )
        if cancel_at is not None:
            count = 0

            def cancel(_entry: object) -> None:
                nonlocal count
                count += 1
                if count == cancel_at:
                    self.worker.cancel()

            scope.before = cancel
        self.worker.run()

    def results(self) -> list[str]:
        return [outcome.status for outcome in self.outcomes.values()]


def read_maps(path: Path) -> list[dict[str, Any]]:
    """Return what was saved of every map."""
    maps = []
    with h5py.File(path, "r") as file:
        for group in file["entry/maps"].values():
            metadata = json.loads(group["metadata/summary_json"][()])
            background = group.attrs["background"]
            maps.append(
                {
                    "status": group.attrs["status"],
                    "metadata": metadata,
                    "level": float(group["data/spectra"][...].max()) / FULL_SCALE,
                    "valid": bool(group["data/valid"][...].all()),
                    "saturated": int(group["data/saturated"][...].sum()),
                    "axes": (group["axes/x_um"][...], group["axes/y_um"][...]),
                    "background": background
                    and json.loads(file[background]["metadata/summary_json"][()]),
                }
            )
    return maps


# ---------------------------- integration time -----------------------------


def test_search_finds_a_time_for_every_power(scope: Microscope, tmp_path: Path) -> None:
    scope.xy["Sample"] = (1.0, 2.0)
    before = (dict(scope.xy), dict(scope.z), dict(scope.power), scope.exposure)
    found, log = search(scope, make_config(tmp_path / "a.h5"), [20, 0.5, 5])
    assert log == {"statusChanged": ["complete"], "failed": [], "warning": []}
    assert found is not None
    assert [time.power for time in found.times] == [0.5, 5, 20]
    exposures = [time.exposure_ms for time in found.times]
    assert exposures[0] > 5 * exposures[1] > 10 * exposures[2]
    assert all(0.5 < time.level < 0.7 for time in found.times)
    # next to the bright spot at (5, -5)
    assert found.brightest_um == (6, -3)
    assert found.light.is_open == {"Cube405": True, "Cube640": False}

    # everything is as before, including the dark correction
    assert (scope.xy, scope.z, scope.power, scope.exposure) == before
    assert scope.dark_correction == "On"
    assert scope.is_open == {"Cube405": True, "Cube640": False}


def test_search_without_powers_leaves_the_laser_alone(
    scope: Microscope, tmp_path: Path
) -> None:
    found, _ = search(scope, make_config(tmp_path / "a.h5"), None)
    assert found is not None and len(found.times) == 1
    assert found.times[0].power is None
    assert 0.5 < found.times[0].level < 0.7
    assert not any(entry[2:3] == ("PowerSetpoint",) for entry in scope.log)


def test_search_stays_in_focus_on_a_tilted_sample(
    scope: Microscope, tmp_path: Path
) -> None:
    go_to_100x(scope)
    scope.slope = (1.0, 0.0)
    config = make_config(tmp_path / "a.h5")
    tilt = make_tilt(scope)
    scope.z["PiezoZ"] = tilt.plane.z(*scope.xy["Sample"])
    heights: list[float] = []
    scope.before = lambda entry: (
        heights.append(scope.z["PiezoZ"] - scope.in_focus())
        if entry[0] == "snap"
        else None
    )
    found, _ = search(scope, replace(config, tilt=tilt), [1])
    assert found is not None
    assert max(map(abs, heights)) < 0.01
    assert scope.z["PiezoZ"] == tilt.plane.z(300, 200)


def test_search_moves_the_piezo_if_the_sample_stays(
    scope: Microscope, tmp_path: Path
) -> None:
    config = make_config(tmp_path / "a.h5", mode="piezo_only")
    found, _ = search(scope, config, [1])
    assert found is not None
    moved = {entry[1] for entry in scope.log if entry[0] == "xy"}
    assert moved == {"Piezo"}
    assert scope.xy["Piezo"] == (0, 0)


@pytest.mark.parametrize(
    ("powers", "options", "message"),
    [
        ([0.01, 5], {}, "can't be set to 0.01 mW: its range is 0.1 to 50 mW"),
        ([5], {"longest_ms": 0.001}, "must be at least 0.01 ms"),
    ],
)
def test_search_with_impossible_settings(
    scope: Microscope,
    tmp_path: Path,
    powers: list[float],
    options: dict[str, Any],
    message: str,
) -> None:
    found, log = search(scope, make_config(tmp_path / "a.h5"), powers, **options)
    assert found is None
    assert log["statusChanged"] == ["error"]
    assert message in log["failed"][0]
    assert not scope.log


def test_search_notices_a_laser_without_output(
    scope: Microscope, tmp_path: Path
) -> None:
    scope.broken_lasers = {"Cube405"}
    found, log = search(scope, make_config(tmp_path / "a.h5"), [5])
    assert found is not None
    # nothing but the dark signal
    assert found.times[0].exposure_ms == 10_000
    assert "measures an output of only 0 mW, but is set to 5 mW" in log["warning"][0]


@pytest.mark.parametrize("part", [0.01, 0.1, 0.4, 0.7])
def test_search_cancel(scope: Microscope, tmp_path: Path, part: float) -> None:
    config = make_config(tmp_path / "a.h5")
    search(scope, config, [1, 5, 20])
    count = int(len(scope.log) * part)
    scope.log.clear()
    worker = _PLExposureWorker(
        scope,  # type: ignore[arg-type]
        config,
        powers=[1, 5, 20],
        target=0.6,
        longest_ms=10_000,
        wait_s=0,
    )
    status: list[str] = []
    worker.statusChanged.connect(status.append)
    before = (dict(scope.xy), dict(scope.power), scope.exposure)
    scope.before = lambda _: worker.cancel() if len(scope.log) == count else None
    worker.run()
    assert status == ["canceled"]
    assert (scope.xy, scope.power, scope.exposure) == before
    assert scope.dark_correction == "On"


# ---------------------------------- queue ----------------------------------


def test_queue_records_a_map_per_power(scope: Microscope, tmp_path: Path) -> None:
    path = tmp_path / "sweep.h5"
    scope.xy["Sample"] = (1.0, 2.0)
    setup = make_setup(scope, make_config(path), [0.5, 5, 50])
    run = Run(scope, [setup], retract_um=None)

    assert run.status == ["complete"] and not run.errors
    assert run.results() == ["complete"] * 3
    kinds = [task.kind for task in run.tasks]
    assert kinds == ["focus", "background", "map"] * 3
    # neither the objective nor Focus Z move
    assert not [e for e in scope.log if e[0] == "objective" or e[:2] == ("z", "Focus")]

    maps = read_maps(path)
    assert [m["status"] for m in maps] == ["complete"] * 3
    for step, saved in zip(setup.steps, maps, strict=True):
        assert saved["valid"]
        assert not saved["saturated"]
        assert 0.4 < saved["level"] < 0.8
        metadata = saved["metadata"]
        assert float(metadata["excitation_power"]) == step.power
        assert metadata["exposure_ms"] == step.exposure_ms
        # with the dark correction, which the new integration time switched off
        assert metadata["camera_properties"]["DarkCorrection"] == "On"
        # the background has the same integration time, and was taken without light
        assert saved["background"]["exposure_ms"] == step.exposure_ms
        assert saved["background"]["excitation_power_during"] == "shutter closed"
        # exactly the same positions at every power
        for axis, first in zip(saved["axes"], maps[0]["axes"], strict=True):
            np.testing.assert_array_equal(axis, first)
    assert maps[1]["metadata"]["queue"]["map"] == 2
    assert maps[1]["metadata"]["queue"]["excitation_powers"] == [0.5, 5, 50]
    exposures = [m["metadata"]["exposure_ms"] for m in maps]
    assert exposures[0] > exposures[1] > exposures[2]

    # the laser is off, and has the power from before
    assert not any(scope.is_open.values())
    assert scope.power["Cube405"] == 5
    assert scope.timeout == 5000


def test_queue_changes_the_objective_safely(scope: Microscope, tmp_path: Path) -> None:
    path = tmp_path / "objectives.h5"
    first = make_setup(scope, make_config(path), [1])
    go_to_100x(scope)
    config = make_config(path, excitation_device="Cube640")
    scope.is_open = {"Cube405": False, "Cube640": True}
    second = make_setup(scope, config, [2])
    scope.xy["Sample"] = (7.0, 7.0)

    # no light while anything moves, and only with Focus Z down
    def check(entry: tuple[Any, ...]) -> None:
        if entry[0] == "objective" or (entry[0] == "z" and entry[1] == "Focus"):
            assert not any(scope.is_open.values())
        if entry[0] == "objective":
            assert scope.z["Focus"] <= min(FOCUS.values()) - 500
        if entry[0] == "snap":
            assert list(scope.is_open.values()).count(True) <= 1

    scope.before = check
    run = Run(scope, [first, second])
    assert run.status == ["complete"] and not run.errors, run.errors
    assert run.results() == ["complete", "complete"]

    important = [
        entry[:2] if entry[0] == "objective" else entry
        for entry in scope.log
        if entry[0] == "objective" or entry[:2] == ("z", "Focus")
    ]
    assert important == [
        ("z", "Focus", 500),
        ("objective", "10X"),
        ("z", "Focus", 1000),
        ("z", "Focus", 500),
        ("objective", "100X"),
        ("z", "Focus", 1200),
    ]
    # the sample moves while Focus Z is down
    there = scope.log.index(("xy", "Sample", (300.0, 200.0)))
    assert (
        scope.log.index(("objective", "100X"))
        < there
        < scope.log.index(("z", "Focus", 1200.0))
    )
    maps = read_maps(path)
    assert [m["metadata"]["objective_label"] for m in maps] == ["10X", "100X"]
    assert [m["metadata"]["excitation_device"] for m in maps] == list(LASERS)
    assert maps[1]["metadata"]["sample_center_um"] == [300, 200]
    assert all(0.4 < m["level"] < 0.8 for m in maps)
    assert not any(scope.is_open.values())


def test_queue_stops_if_the_turret_does_not_turn(
    scope: Microscope, tmp_path: Path
) -> None:
    path = tmp_path / "stuck.h5"
    first = make_setup(scope, make_config(path), [1])
    go_to_100x(scope)
    second = make_setup(scope, make_config(path), [1])
    scope.objective = "10X"
    scope.z["Focus"] = FOCUS["10X"]
    scope.stuck_turret = True
    run = Run(scope, [first, second])
    assert run.status == ["error"]
    assert "does not report objective '100X'" in run.errors[0]
    assert run.results() == ["complete"]
    # Focus Z stays down
    assert scope.z["Focus"] == 500
    assert not any(scope.is_open.values())


def test_queue_goes_on_after_a_failed_map(scope: Microscope, tmp_path: Path) -> None:
    path = tmp_path / "failed.h5"
    setup = make_setup(scope, make_config(path), [0.5, 5, 50])
    worker = _PLQueueWorker(scope, [setup], retract_um=None)  # type: ignore[arg-type]
    started: list[Task] = []
    outcomes: dict[int, MapOutcome] = {}
    status: list[str] = []
    worker.taskStarted.connect(started.append)
    worker.mapChanged.connect(lambda _n, step, o: outcomes.update({step: o}))
    worker.statusChanged.connect(status.append)

    def fail_second_map(entry: tuple[Any, ...]) -> None:
        if started and started[-1] == Task(0, 1, "map") and entry[0] == "snap":
            raise RuntimeError("The spectrometer did not answer")

    scope.before = fail_second_map
    worker.run()
    assert status == ["complete"]
    assert [outcomes[i].status for i in range(3)] == ["complete", "error", "complete"]
    assert "The spectrometer did not answer" in outcomes[1].text
    assert [m["status"] for m in read_maps(path)] == ["complete", "error", "complete"]


def test_queue_refocuses_before_every_map(scope: Microscope, tmp_path: Path) -> None:
    path = tmp_path / "drift.h5"
    go_to_100x(scope)
    setup = make_setup(scope, make_config(path), [1, 2, 4, 8])
    scope.focus_drift = 0.01  # more than 3 µm in total
    scope.spectra = 0
    run = Run(scope, [setup], retract_um=None)
    assert run.results() == ["complete"] * 4
    assert scope.spectra > 300
    maps = read_maps(path)
    assert all(0.4 < m["level"] < 0.8 for m in maps)
    shifts = [m["metadata"]["tilt_correction"]["refocused_um"] for m in maps]
    assert shifts == sorted(shifts) and shifts[-1] > 2

    # without refocusing, the signal gets lost
    scope = Microscope()
    go_to_100x(scope)
    path = tmp_path / "no-focus.h5"
    setup = make_setup(scope, make_config(path), [1, 2, 4, 8], tilt=False)
    scope.focus_drift, scope.spectra = 0.04, 0
    Run(scope, [setup], retract_um=None)
    assert read_maps(path)[-1]["level"] < 0.3


def test_queue_keeps_the_focus_if_it_is_not_found(
    scope: Microscope, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "no-focus.h5"
    setup = make_setup(scope, make_config(path), [1, 2])
    tilt = setup.config.tilt
    assert tilt is not None
    flat = np.full((1, PIXELS), 3000, dtype=np.uint16)
    real = scope.getImage
    tasks: list[Task] = []

    def image() -> np.ndarray:
        return flat if tasks and tasks[-1].kind == "focus" else real()

    monkeypatch.setattr(scope, "getImage", image)
    worker = _PLQueueWorker(scope, [setup], retract_um=None)  # type: ignore[arg-type]
    worker.taskStarted.connect(tasks.append)
    outcomes: list[MapOutcome] = []
    worker.mapChanged.connect(lambda _n, _s, outcome: outcomes.append(outcome))
    worker.run()
    assert outcomes[-1].status == "complete"
    assert "focus was not found, so the last one was kept" in outcomes[-1].text
    for saved in read_maps(path):
        correction = saved["metadata"]["tilt_correction"]
        assert correction["plane"]["z0_um"] == tilt.plane.z0_um
        assert correction["refocused_um"] is None


def test_queue_reports_a_laser_that_ignores_its_power(
    scope: Microscope, tmp_path: Path
) -> None:
    path = tmp_path / "power.h5"
    setup = make_setup(scope, make_config(path), [1, 5])
    too_low = replace(setup.steps[0], power=0.05)
    setup = replace(setup, steps=(too_low, setup.steps[1]))
    run = Run(scope, [setup], retract_um=None)
    assert run.results() == ["error", "complete"]
    assert "is set to 5 mW instead of 0.05 mW" in run.outcomes[0, 0].text


def test_queue_leaves_out_maps_that_are_done(scope: Microscope, tmp_path: Path) -> None:
    path = tmp_path / "rest.h5"
    setup = make_setup(scope, make_config(path), [0.5, 5, 50])
    run = Run(scope, [setup], retract_um=None, done={(0, 0), (0, 2)})
    assert list(run.outcomes) == [(0, 1)]
    (saved,) = read_maps(path)
    assert float(saved["metadata"]["excitation_power"]) == 5
    assert saved["metadata"]["queue"]["map"] == 2


def test_queue_can_be_canceled_at_any_time(scope: Microscope, tmp_path: Path) -> None:
    first = make_setup(scope, make_config(tmp_path / "x.h5"), [1, 5])
    go_to_100x(scope)
    second = make_setup(scope, make_config(tmp_path / "x.h5"), [1])
    complete = Run(scope, [first, second])
    assert complete.status == ["complete"]
    total = len(scope.log)

    for number, cancel_at in enumerate(range(1, total - 5, total // 25)):
        scope.before = lambda entry: None
        scope.objective, scope.z["Focus"] = "10X", FOCUS["10X"]
        path = tmp_path / f"cancel{number}.h5"
        setups = [
            replace(s, config=replace(s.config, output_path=path))
            for s in (first, second)
        ]
        run = Run(scope, setups, cancel_at=cancel_at)
        assert run.status == ["canceled"], (cancel_at, run.errors)
        assert not any(scope.is_open.values()), cancel_at
        assert scope.power["Cube405"] == 5
        assert scope.timeout == 5000
        # Focus Z only goes up once the right objective is in place
        assert scope.z["Focus"] in (500, FOCUS[scope.objective])


# --------------------------------- helpers ---------------------------------


def test_queue_tasks(scope: Microscope, tmp_path: Path) -> None:
    setup = make_setup(scope, make_config(tmp_path / "a.h5"), [1, 5])
    tasks = queue_tasks([setup, setup], done={(0, 1)}, move=True)
    assert [(task.setup, task.step, task.kind) for task in tasks] == [
        (0, -1, "setup"),
        (0, 0, "focus"),
        (0, 0, "background"),
        (0, 0, "map"),
        (1, -1, "setup"),
        (1, 0, "focus"),
        (1, 0, "background"),
        (1, 0, "map"),
        (1, 1, "focus"),
        (1, 1, "background"),
        (1, 1, "map"),
    ]
    # the same tasks as the worker reports
    run = Run(scope, [setup, setup], done={(0, 1)})
    assert run.tasks == tasks

    timing = Timing()
    seconds = {task.kind: setup.task_s(timing, task) for task in tasks}
    assert seconds["map"] > seconds["background"] > 0
    assert setup.total_s(timing) > sum(seconds.values())


def test_focus_uses_a_short_integration_time() -> None:
    assert PowerStep(1, 600, level=0.6).focus_exposure_ms == pytest.approx(100)
    assert PowerStep(1, 10_000, level=0.6).focus_exposure_ms == 1000
    # a weak signal needs all of it
    assert PowerStep(1, 500, level=0.05).focus_exposure_ms == 500
    assert PowerStep(1, 500).focus_exposure_ms == 100


def test_light_state(scope: Microscope) -> None:
    light = LightState.read(scope)  # type: ignore[arg-type]
    assert light.is_open == {"Cube405": True, "Cube640": False}
    scope.is_open = {"Cube405": False, "Cube640": True}
    light.apply(scope)  # type: ignore[arg-type]
    assert scope.is_open == light.is_open
    assert _dark_correction(scope) is True  # type: ignore[arg-type]
