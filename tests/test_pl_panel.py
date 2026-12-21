"""Tests of power sweeps, the queue and the time estimate in the PL Mapping panel."""

from __future__ import annotations

import json
import subprocess
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np
import pytest
from pymmcore_plus import DeviceType

from pymmcore_gui._qt.QtWidgets import QMainWindow, QMessageBox
from pymmcore_gui._settings import Settings
from pymmcore_gui._stage_guard import install_stage_guard
from pymmcore_gui.widgets.CustomWidgets import _pl_mapping, _pl_queue, _pl_stages
from pymmcore_gui.widgets.CustomWidgets._pl_mapping import (
    PLMappingWidget,
    parse_parameters,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from pymmcore_plus import CMMCorePlus
    from pytestqt.qtbot import QtBot

PIXELS = 64
FULL_SCALE = 65535
LASER = "Shutter"  # a shutter of the demo config, with the properties of a Cube laser
# Focus Z position at which the sample is in focus, with the piezo at 50 µm
FOCUS = {"10X": 0.0, "100X": 60.0}


class SimulatedLab:
    """Adds a laser, a spectrometer and a tilted sample to the demo microscope.

    The stages and the turret are those of the demo config. The laser behaves like a
    Coherent Cube: it ignores powers out of its range.
    """

    def __init__(self, core: CMMCorePlus) -> None:
        self.core = core
        self.power = 5.0
        self.dark_correction = "On"
        self.spectra = 0
        self.broken = False  # whether the laser gives no light
        self.fail: Callable[[], bool] = lambda: False
        for name in ("Spectro", "Piezo"):
            core.loadDevice(name, "DemoCamera", "DXYStage")
            core.initializeDevice(name)
        Settings.instance().update(
            pl_map_stage_sample_xy="XY",
            pl_map_stage_spectro_xy="Spectro",
            pl_map_stage_piezo_xy="Piezo",
            pl_map_stage_piezo_z="Z1",
            pl_map_stage_focus_z="Z",
        )
        for group in ("Objective", "Objectives"):
            if group in core.getAvailableConfigGroups():
                core.deleteConfigGroup(group)
        for preset, label in (
            ("10X", "Nikon 10X S Fluor"),
            ("100X", "Nikon 20X Plan Fluor ELWD"),
        ):
            core.defineConfig("Objective", preset, "Objective", "Label", label)
        core.setConfig("Objective", "10X")
        core.setAutoShutter(False)
        core.setShutterOpen(LASER, True)
        core.setPosition("Z1", 50)
        core.setExposure(20)
        core.waitForSystem()

        extra: dict[str, Callable[[str], dict[str, str]]] = {
            LASER: lambda _: {
                "PowerSetpoint": f"{self.power:.4f}",
                "PowerReadback": f"{self.output():.4f}",
            },
            "Camera": lambda _: {
                "DarkCorrection": self.dark_correction,
                "WavelengthCoefficients": "400 1",
            },
        }
        real = SimpleNamespace(
            names=core.getDevicePropertyNames,
            has=core.hasProperty,
            get=core.getProperty,
            set=core.setProperty,
            has_limits=core.hasPropertyLimits,
            low=core.getPropertyLowerLimit,
            high=core.getPropertyUpperLimit,
            set_exposure=core.setExposure,
        )

        def more(device: str) -> dict[str, str]:
            return extra[device](device) if device in extra else {}

        def set_property(device: str, name: str, value: Any) -> None:
            if name not in more(device):
                real.set(device, name, value)
            elif name == "PowerSetpoint":
                if 0.1 <= float(value) <= 50:
                    self.power = float(value)
            elif name == "DarkCorrection":
                if value == "On":
                    assert not core.getShutterOpen(LASER), "dark spectrum with light"
                self.dark_correction = str(value)

        def set_exposure(*args: Any) -> None:
            if args[-1] != core.getExposure():
                self.dark_correction = "Off"
            real.set_exposure(*args)

        def is_power(name: str) -> bool:
            return name == "PowerSetpoint"

        patches: dict[str, Any] = {
            "getDevicePropertyNames": lambda d: (*real.names(d), *more(d)),
            "hasProperty": lambda d, n: n in more(d) or real.has(d, n),
            "getProperty": lambda d, n: more(d)[n] if n in more(d) else real.get(d, n),
            "setProperty": set_property,
            "hasPropertyLimits": lambda d, n: is_power(n) or real.has_limits(d, n),
            "getPropertyLowerLimit": lambda d, n: (
                0.1 if is_power(n) else real.low(d, n)
            ),
            "getPropertyUpperLimit": lambda d, n: (
                50.0 if is_power(n) else real.high(d, n)
            ),
            "setExposure": set_exposure,
            "snapImage": self.snap,
            "getImage": lambda *_, **__: self.image,
            "getImageWidth": lambda: PIXELS,
            "getImageHeight": lambda: 1,
            "getImageBitDepth": lambda: 16,
        }
        for name, value in patches.items():
            setattr(core, name, value)

    def output(self) -> float:
        """Return the power that the laser really has."""
        is_on = self.core.getShutterOpen(LASER) and not self.broken
        return self.power if is_on else 0.0

    def in_focus(self) -> float:
        """Return the piezo Z position that is in focus now."""
        x, y = self.core.getXYPosition("XY")
        moved = self.core.getPosition("Z") - FOCUS[self.objective()]
        return 50.0 + 0.1 * x - 0.05 * y - moved

    def objective(self) -> str:
        return self.core.getCurrentConfig("Objective")

    def snap(self) -> None:
        if self.fail():
            raise RuntimeError("The spectrometer did not answer")
        self.spectra += 1
        exposure = self.core.getExposure()
        distance = (self.core.getPosition("Z1") - self.in_focus()) / 10
        rate = 300 * self.output() ** 0.9 / (1 + distance**2)
        if self.objective() == "100X":
            rate *= 3
        pixels = np.arange(PIXELS)
        counts = rate * exposure * np.exp(-(((pixels - 30) / 6) ** 2))
        if self.dark_correction == "Off":
            counts = counts + 1500
        clipped = np.clip(np.round(counts), 0, FULL_SCALE)
        self.image = clipped.astype(np.uint16)[None, :]


@pytest.fixture(autouse=True)
def fast(monkeypatch: pytest.MonkeyPatch) -> None:
    """Don't wait for the simulated devices."""
    monkeypatch.setattr(_pl_stages, "SETTLE_POLL_S", 0)
    monkeypatch.setattr(_pl_queue, "OBJECTIVE_TIMEOUT_S", 0.05)


@pytest.fixture
def lab(qapp: Any, mmcore: CMMCorePlus) -> SimulatedLab:
    install_stage_guard(mmcore)
    return SimulatedLab(mmcore)


@pytest.fixture
def panel(
    qtbot: QtBot, lab: SimulatedLab, settings: Settings, tmp_path: Path
) -> PLMappingWidget:
    """A panel set up for maps of 3 x 3 sample positions with 2 x 2 spectra each."""
    settings.pl_map_retract_um = 100.0
    # the simulated sample is in focus with the piezo at 50 µm (see FOCUS)
    settings.pl_map_piezo_z_max_um = 100.0
    widget = PLMappingWidget(mmcore=lab.core)
    qtbot.addWidget(widget)
    widget.mode.setCurrentIndex(widget.mode.findData("piezo"))
    for group, size, step in (
        (widget.sample_group, 10, 5),
        (widget.piezo_group, 1, 1),
    ):
        group._spins["width_um"].setValue(size)
        group._spins["height_um"].setValue(size)
        group._spins["step_um"].setValue(step)
    widget.sample_group._spins["take_up_um"].setValue(2)
    widget.excitation.setCurrentText(LASER)
    widget.path.setText(str(tmp_path / "maps.h5"))
    widget.sweep_group.wait.setValue(0)
    widget.tilt_group.sweep_step.setValue(5)
    return widget


def sweep(panel: PLMappingWidget, powers: str) -> None:
    """Switch the power sweep on."""
    panel.sweep_group.enabled.setChecked(True)
    panel.sweep_group.powers.setText(powers)


def wait(qtbot: QtBot, panel: PLMappingWidget) -> str:
    """Wait until everything is done. Return the status."""
    qtbot.waitUntil(
        lambda: not panel._acquiring and panel._next is None, timeout=60_000
    )
    return panel.status.text()


def table(panel: PLMappingWidget) -> list[list[str]]:
    """Return the texts in the table of the power sweep."""
    widget = panel.sweep_group.table
    cells = [
        [widget.item(row, column) for column in range(widget.columnCount())]
        for row in range(widget.rowCount())
    ]
    return [[item.text() if item else "" for item in row] for row in cells]


def saved_maps(path: Path) -> list[dict[str, Any]]:
    """Return the metadata of every map, and its highest level."""
    maps = []
    with h5py.File(path, "r") as file:
        for group in file["entry/maps"].values():
            metadata = json.loads(group["metadata/summary_json"][()])
            metadata["status"] = group.attrs["status"]
            metadata["level"] = float(group["data/spectra"][...].max()) / FULL_SCALE
            maps.append(metadata)
    return maps


# ---------------------------------- sweep ----------------------------------


def test_sweep_of_the_current_objective(
    qtbot: QtBot, lab: SimulatedLab, panel: PLMappingWidget, tmp_path: Path
) -> None:
    sweep(panel, "20, 0,5; 5")
    panel.tilt_group.enabled.setChecked(True)
    assert table(panel) == [["0.5", "", ""], ["5", "", ""], ["20", "", ""]]
    for widget in (panel.sweep_group.table, panel.queue_group.table):
        header = widget.verticalHeader()
        assert header is not None and header.isHidden()
    assert "at most" in panel.time_label.text()
    position = lab.core.getPosition("Z")

    tasks: list[str] = []
    labels: set[str] = set()
    start = panel._start_worker

    def record(worker: Any, config: Any, task: str) -> None:
        tasks.append(type(worker).__name__)
        worker.progressChanged.connect(lambda *_: labels.add(panel.time_label.text()))
        start(worker, config, task)

    panel._start_worker = record  # type: ignore[method-assign]
    panel.start_mapping()
    assert not panel.sweep_group.isEnabled()
    assert not panel.queue_group.start_button.isEnabled()
    assert wait(qtbot, panel) == "Mapping complete: 3 of 3 maps recorded"
    # everything that is needed is done first
    assert tasks == ["_PLTiltCheckWorker", "_PLExposureWorker", "_PLQueueWorker"]

    maps = saved_maps(tmp_path / "maps.h5")
    assert [float(m["excitation_power"]) for m in maps] == [0.5, 5, 20]
    assert [m["status"] for m in maps] == ["complete"] * 3
    assert all(0.4 < m["level"] < 0.8 for m in maps)
    assert all(m["tilt_correction"]["refocused_um"] is not None for m in maps)
    exposures = [m["exposure_ms"] for m in maps]
    assert exposures == sorted(exposures, reverse=True)
    assert [float(row[1]) for row in table(panel)] == exposures

    # Focus Z was not moved, the laser is off and has its power from before
    assert lab.core.getPosition("Z") == position
    assert not lab.core.getShutterOpen(LASER)
    assert lab.power == 5
    assert "Strongest peak" in panel.status.toolTip()
    assert any("Map 2 of 3 (10X, 5 mW)" in label for label in labels), labels
    # what was measured is used for the next estimate
    assert panel.time_label.text().startswith("Estimated time: ")
    assert "at most" not in panel.time_label.text()


def test_times_are_found_again_only_if_needed(
    qtbot: QtBot, lab: SimulatedLab, panel: PLMappingWidget
) -> None:
    sweep(panel, "1, 5")
    searches: list[Any] = []
    find = panel._find_times

    def record(config: Any, powers: Any) -> None:
        searches.append(powers)
        find(config, powers)

    panel._find_times = record  # type: ignore[method-assign]

    def add() -> list[Any]:
        searches.clear()
        panel.add_to_queue()
        assert wait(qtbot, panel).startswith("Added 1"), panel.status.text()
        return searches

    assert add() == [[1, 5]]
    assert add() == []
    # the laser may be switched off after they were found
    lab.core.setShutterOpen(LASER, False)
    assert add() == []
    assert panel.queue_group.setups()[-1].light.is_open[LASER]
    lab.core.setShutterOpen(LASER, True)

    panel.sweep_group.powers.setText("1, 2, 5")
    assert [row[1] != "" for row in table(panel)] == [True, False, True]
    assert add() == [[2]]
    lab.core.setXYPosition("XY", 30, 0)
    lab.core.waitForDevice("XY")
    assert add() == [[1, 2, 5]]
    lab.core.setPosition("Z", 1)
    lab.core.waitForDevice("Z")
    assert add() == [[1, 2, 5]]
    panel.sweep_group.target.setValue(50)
    assert all(row[1] == "" for row in table(panel))
    assert add() == [[1, 2, 5]]
    lab.core.setPosition("Z", FOCUS["100X"])
    lab.core.setConfig("Objective", "100X")
    lab.core.waitForSystem()
    assert add() == [[1, 2, 5]]
    setups = panel.queue_group.setups()
    assert [setup.name for setup in setups] == ["10X"] * 7 + ["100X"]
    assert setups[-1].steps[0].exposure_ms < 0.5 * setups[0].steps[0].exposure_ms


def test_times_typed_by_hand(
    qtbot: QtBot, lab: SimulatedLab, panel: PLMappingWidget
) -> None:
    sweep(panel, "1, 5")

    def type_time(row: int, text: str) -> None:
        item = panel.sweep_group.table.item(row, 1)
        assert item is not None
        item.setText(text)

    type_time(0, "12,5")
    assert table(panel) == [["1", "12.5", "by hand"], ["5", "", ""]]
    type_time(0, "soon")  # not a time
    assert table(panel)[0] == ["1", "", ""]
    type_time(0, "12.5")
    panel.add_to_queue()
    assert wait(qtbot, panel).startswith("Added")
    steps = panel.queue_group.setups()[0].steps
    assert steps[0].exposure_ms == 12.5
    assert steps[1].exposure_ms != 12.5

    # they stay if the sample is moved, but not with another objective
    panel.sample_group.width.setValue(5)
    assert [row[2] for row in table(panel)] == ["by hand", ""]
    lab.core.setConfig("Objective", "100X")
    assert [row[2] for row in table(panel)] == ["", ""]
    lab.core.setConfig("Objective", "10X")

    type_time(0, "1e9")
    panel.add_to_queue()
    assert "The integration time must be" in wait(qtbot, panel)
    assert len(panel.queue_group.results) == 1


def test_find_the_time_of_the_current_power(
    qtbot: QtBot, lab: SimulatedLab, panel: PLMappingWidget
) -> None:
    assert panel.sweep_group.find_button.text() == "Find integration time"
    before = panel.exposure.value()
    panel.find_times()
    assert wait(qtbot, panel) == "Integration time search complete"
    assert panel.exposure.value() != before
    assert "strongest peak at" in panel.sweep_group.result.text()
    assert lab.core.getExposure() == 20
    assert lab.core.getShutterOpen(LASER)

    lab.core.setShutterOpen(LASER, False)
    panel.find_times()
    assert wait(qtbot, panel) == f"Error: {LASER} is off. Switch it on first"


@pytest.mark.parametrize(
    ("powers", "message"),
    [
        ("", "Type the excitation powers"),
        ("1, two", "'two' is not an excitation power"),
        ("0.01, 1", "can't be set to 0.01 mW: its range is 0.1 to 50 mW"),
    ],
)
def test_sweep_with_wrong_powers(
    panel: PLMappingWidget, powers: str, message: str
) -> None:
    sweep(panel, powers)
    panel.tilt_group.enabled.setChecked(True)
    for action in (panel.start_mapping, panel.add_to_queue):
        action()
        # before the tilt check, which takes long
        assert panel._worker is None
        assert message in panel.status.text()


def test_cancel_before_the_maps(
    qtbot: QtBot, lab: SimulatedLab, panel: PLMappingWidget, tmp_path: Path
) -> None:
    sweep(panel, "1, 5")
    panel.start_mapping()
    panel.cancel_mapping()
    assert wait(qtbot, panel) == "Integration time search canceled"
    assert not (tmp_path / "maps.h5").exists()


# ---------------------------------- queue ----------------------------------


def test_queue_of_two_objectives(
    qtbot: QtBot,
    lab: SimulatedLab,
    panel: PLMappingWidget,
    settings: Settings,
    tmp_path: Path,
) -> None:
    core = lab.core
    questions: list[str] = []
    answers = [False, True, True]

    def confirm(text: str) -> bool:
        questions.append(text)
        return answers.pop(0)

    panel._confirm_queue = confirm  # type: ignore[method-assign]
    panel.start_queue()
    assert panel.status.text() == "Add a setup to the queue first"

    sweep(panel, "1, 5")
    panel.tilt_group.enabled.setChecked(True)
    panel.add_to_queue()
    assert wait(qtbot, panel) == "Added 10X to the queue"
    core.setPosition("Z", FOCUS["100X"] - 100)
    core.waitForDevice("Z")
    core.setConfig("Objective", "100X")
    core.waitForSystem()
    with core.confirmed_moves():  # type: ignore[attr-defined]
        core.setPosition("Z", FOCUS["100X"])
        core.setXYPosition("XY", 40, 20)
        core.waitForSystem()
    panel.tilt_group.enabled.setChecked(False)
    panel.add_to_queue()
    assert wait(qtbot, panel) == "Added 100X to the queue"
    assert "4 maps, " in panel.queue_group.total.text()

    settings.pl_map_retract_um = None
    panel.start_queue()
    assert "Lower Focus Z to change objectives by" in panel.status.text()
    settings.update(pl_map_retract_um=100.0, z_limit_um=50.0)
    core.setChannelGroup("Objective")  # for the protection of the 100X

    # nothing happens unless the user confirms it
    panel.start_queue()
    assert not panel._acquiring
    question = questions[-1]
    assert "- 10X: 1, 5 mW, Z at 0.0 µm" in question
    assert "- 100X: 1, 5 mW, Z at 60.0 µm (above your limit of 50 µm)" in question
    assert "Z goes down to -100.0 µm" in question
    assert "100X is not focused again before every map" in question
    assert "10X is not focused again" not in question.replace("100X", "")

    lowest: list[float] = []
    objective = core.setConfig

    def set_config(group: str, preset: str) -> None:
        if group == "Objective":
            lowest.append(core.getPosition("Z"))
        objective(group, preset)

    core.setConfig = set_config  # type: ignore[method-assign]
    panel.start_queue()
    assert wait(qtbot, panel) == "Queue complete: 4 of 4 maps recorded"
    assert lowest == [-100, -100]
    assert panel.queue_group.total.text() == "All maps are recorded"
    status = panel.queue_group.table.item(1, 3)
    assert status is not None and status.text() == "2 of 2 done"

    maps = saved_maps(tmp_path / "maps.h5")
    assert [m["objective_label"] for m in maps] == (
        ["Nikon 10X S Fluor"] * 2 + ["Nikon 20X Plan Fluor ELWD"] * 2
    )
    assert all(0.4 < m["level"] < 0.8 for m in maps)
    assert maps[3]["sample_center_um"] == pytest.approx([40, 20], abs=0.1)
    assert not core.getShutterOpen(LASER)
    # the measured times are kept for the next session
    assert "move:XY" in settings.pl_map_timing

    # once everything is recorded, the queue can be started again
    panel.start_queue()
    qtbot.waitUntil(lambda: panel._part is not None, timeout=10_000)
    assert "4 maps" in questions[-1]
    panel.cancel_mapping()
    assert wait(qtbot, panel) == "Queue canceled: 0 of 4 maps recorded"


def test_queue_records_the_rest_after_a_failure(
    qtbot: QtBot, lab: SimulatedLab, panel: PLMappingWidget, tmp_path: Path
) -> None:
    sweep(panel, "1, 5, 20")
    panel._confirm_queue = lambda _text: True  # type: ignore[method-assign]
    panel.add_to_queue()
    wait(qtbot, panel)
    # the spectrometer fails once, during the second map
    lab.fail = lambda: lab.power == 5 and lab.core.getShutterOpen(LASER)
    panel.start_queue()
    assert wait(qtbot, panel) == (
        "Queue complete: 2 of 3 maps recorded, 1 failed (10X, 5 mW: The spectrometer "
        "did not answer)"
    )
    status = panel.queue_group.table.item(0, 3)
    assert status is not None and status.text() == "2 of 3 done, 1 failed"
    assert "1 map, " in panel.queue_group.total.text()

    lab.fail = lambda: False
    panel.start_queue()
    assert wait(qtbot, panel) == "Queue complete: 3 of 3 maps recorded"
    powers = [float(m["excitation_power"]) for m in saved_maps(tmp_path / "maps.h5")]
    assert powers == [1, 5, 20, 5]


def test_queue_must_be_confirmed(
    qtbot: QtBot, panel: PLMappingWidget, monkeypatch: pytest.MonkeyPatch
) -> None:
    shown: list[tuple[str, str]] = []

    def click(button: str) -> Callable[[QMessageBox], int]:
        def execute(box: QMessageBox) -> int:
            default = box.defaultButton()
            assert default is not None
            shown.append((box.text(), default.text().replace("&", "")))
            buttons = {b.text().replace("&", ""): b for b in box.buttons()}
            buttons[button].click()
            return 0

        return execute

    panel.add_to_queue()
    monkeypatch.setattr(QMessageBox, "exec", click("Cancel"))
    panel.start_queue()
    assert panel.status.text() == "The queue was not started"
    monkeypatch.setattr(QMessageBox, "exec", click("Start"))
    panel.start_queue()
    assert panel._acquiring
    assert wait(qtbot, panel) == "Queue complete"
    text, default = shown[0]
    assert "- 10X: 5 mW, Z at 0.0 µm" in text
    assert default == "Cancel"


def test_queue_without_a_sweep(
    qtbot: QtBot, lab: SimulatedLab, panel: PLMappingWidget
) -> None:
    panel.exposure.setValue(12)
    panel.add_to_queue()
    assert wait(qtbot, panel) == "Added 10X to the queue"
    (setup,) = panel.queue_group.setups()
    assert [(step.power, step.exposure_ms) for step in setup.steps] == [(5, 12)]

    lab.core.setShutterOpen(LASER, False)
    panel.add_to_queue()
    assert panel.status.text() == f"{LASER} is off. Switch it on first"
    lab.core.setShutterOpen(LASER, True)
    # the queue must be able to select the objective again
    lab.core.setProperty("Objective", "Label", "Objective-2")
    panel.add_to_queue()
    assert "The objective is not known" in panel.status.text()
    assert len(panel.queue_group.results) == 1
    panel.queue_group.remove_button.click()
    assert not panel.queue_group.results


def test_queue_is_emptied_when_positions_are_lost(
    qtbot: QtBot, lab: SimulatedLab, panel: PLMappingWidget
) -> None:
    sweep(panel, "1")
    panel.add_to_queue()
    wait(qtbot, panel)
    assert len(panel.queue_group.results) == 1
    assert table(panel)[0][1]
    # the demo stage can't home, so say that it was
    lab.core.guard_signals.homed.emit("Z")  # type: ignore[attr-defined]
    assert not panel.queue_group.results
    assert panel.status.text() == "The queue was emptied, because Z was homed"
    assert not table(panel)[0][1]


def test_problems_before_the_start(
    qtbot: QtBot, panel: PLMappingWidget, tmp_path: Path, monkeypatch: Any
) -> None:
    asked: list[str] = []
    panel._confirm_queue = asked.append  # type: ignore[method-assign, assignment]
    (tmp_path / "maps.h5").write_text("not an HDF5 file")
    panel.add_to_queue()
    assert "Can't save to" in panel.status.text()
    (tmp_path / "maps.h5").unlink()
    panel.add_to_queue()
    assert wait(qtbot, panel).startswith("Added")

    usage = SimpleNamespace(free=1000)
    monkeypatch.setattr(_pl_queue.shutil, "disk_usage", lambda _: usage)
    panel.start_queue()
    assert "Not enough space" in panel.status.text()
    usage.free = 10**12

    # as if it was open in a notebook
    with h5py.File(tmp_path / "maps.h5", "w"):
        pass
    code = (
        "import h5py, sys; file = h5py.File(sys.argv[1], 'r'); print('open', flush=1);"
        "sys.stdin.read()"
    )
    with subprocess.Popen(
        [sys.executable, "-c", code, str(tmp_path / "maps.h5")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as notebook:
        assert notebook.stdout is not None
        notebook.stdout.readline()
        panel.start_queue()
        assert "Is it open in another program?" in panel.status.text()
    assert not asked

    panel.start_queue()
    assert len(asked) == 1
    assert panel.status.text() == "The queue was not started"
    assert not panel._acquiring


def test_a_laser_without_output_is_reported(
    qtbot: QtBot, lab: SimulatedLab, panel: PLMappingWidget
) -> None:
    lab.broken = True
    sweep(panel, "1")
    panel.sweep_group.longest.setValue(50)
    panel.add_to_queue()
    status = wait(qtbot, panel)
    assert status.startswith("Added 10X to the queue (warning: ")
    assert "measures an output of only 0 mW" in status
    assert "The signal is weak" in panel.sweep_group.result.text()


# ------------------------------- other things -------------------------------


def test_live_mode_is_stopped(
    qtbot: QtBot, lab: SimulatedLab, panel: PLMappingWidget
) -> None:
    lab.core.startContinuousSequenceAcquisition(1)
    panel.find_times()
    assert not lab.core.isSequenceRunning()
    wait(qtbot, panel)


def test_window_is_not_closed_during_a_queue(
    qtbot: QtBot, lab: SimulatedLab, panel: PLMappingWidget
) -> None:
    window = QMainWindow()
    qtbot.addWidget(window)
    window.setCentralWidget(panel)
    window.show()
    answers = [False, True]
    panel._confirm_close = lambda: answers.pop(0)  # type: ignore[method-assign]
    panel.sample_group.step.setValue(0.5)
    sweep(panel, "1")
    panel.start_mapping()
    qtbot.waitUntil(lambda: panel._part is not None, timeout=30_000)
    assert not window.close()
    assert window.isVisible()
    assert panel._acquiring

    assert window.close()
    assert not answers
    assert panel._worker is not None and panel._worker.isFinished()
    assert not lab.core.getShutterOpen(LASER)
    wait(qtbot, panel)
    panel.setParent(None)  # it is closed on its own


def test_keep_awake(panel: PLMappingWidget, monkeypatch: Any) -> None:
    calls: list[bool] = []
    monkeypatch.setattr(_pl_mapping, "keep_awake", calls.append)
    panel._set_acquiring(True)
    panel._set_acquiring(False)
    assert calls == [True, False]
    _pl_queue.keep_awake(True)
    _pl_queue.keep_awake(False)


def test_estimate_of_a_single_map(
    lab: SimulatedLab, panel: PLMappingWidget, settings: Settings
) -> None:
    timing = panel._timing.values
    timing.update({"move:XY": 1.0, "move:Piezo": 0.5, "scan_overhead:Camera": 0})
    panel.exposure.setValue(1000)
    # 9 moves of the sample, and 36 spectra
    assert panel.time_label.text().startswith("Estimated time: 1 min, ends about ")
    panel.sample_group.step.setValue(1)  # 121 positions
    assert "Estimated time: 14 min" in panel.time_label.text()
    panel.tilt_group.enabled.setChecked(True)
    # one sweep of 51 spectra over the whole piezo range, and 5 short ones
    panel.tilt_group.sweep_step.setValue(1)
    assert panel.time_label.text().startswith(
        "Estimated time: 16 min (2 min for tilt check + 14 min for measurement), "
        "ends about "
    )
    panel.sample_group.width.setValue(1_000_000)
    panel.sample_group.step.setValue(0.001)
    assert "never" in panel.time_label.text()
    Settings.instance().update(pl_map_stage_sample_xy=None)  # no stage chosen
    assert panel.time_label.text() == ""


def test_sweep_parameters(
    qtbot: QtBot, lab: SimulatedLab, panel: PLMappingWidget, settings: Settings
) -> None:
    sweep(panel, "0,1; 0.")  # not complete yet
    panel.sweep_group.wait.setValue(3)
    panel.sweep_group.target.setValue(40)
    panel.sweep_group.longest.setValue(2000)
    restored = PLMappingWidget(mmcore=lab.core)
    qtbot.addWidget(restored)
    assert restored.parameters() == panel.parameters()
    assert restored.sweep_group.enabled.isChecked()
    assert restored.sweep_group.powers.text() == "0,1; 0."

    for bad in (
        {"power_sweep": 1},
        {"sweep_powers": [1, 2]},
        {"power_wait_s": -1},
        {"target_level_percent": 100},
        {"longest_exposure_ms": 0},
    ):
        with pytest.raises(ValueError, match=next(iter(bad))):
            parse_parameters(bad)


def test_laser_is_a_shutter(lab: SimulatedLab) -> None:
    assert lab.core.getDeviceType(LASER) == DeviceType.Shutter
