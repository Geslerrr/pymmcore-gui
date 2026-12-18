from __future__ import annotations

import json
import threading
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np
import pytest
from PIL import Image

from pymmcore_gui._hdf5_writer import HDF5SweepWriter
from pymmcore_gui._qt.QtWidgets import QDialogButtonBox, QMenu
from pymmcore_gui.widgets._custom_log import CustomLog
from pymmcore_gui.widgets.CustomWidgets import _pl_stages, stage_sweep
from pymmcore_gui.widgets.CustomWidgets.stage_sweep import (
    SweepDialog,
    SweepSettings,
    add_menu_entry,
    sweep_stage,
    with_white_level,
)

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    from pymmcore_plus import CMMCorePlus
    from pytest import MonkeyPatch
    from pytestqt.qtbot import QtBot


def test_dialog_defaults_and_value(
    qtbot: QtBot, mmcore: CMMCorePlus, tmp_path: Path
) -> None:
    dialog = SweepDialog(mmcore)
    qtbot.addWidget(dialog)
    assert dialog.stage.currentText() == mmcore.getFocusDevice()
    assert dialog.n_steps.value() == stage_sweep.N_STEPS

    ok_button = dialog._buttons.button(QDialogButtonBox.StandardButton.Ok)
    assert ok_button is not None
    assert not ok_button.isEnabled()  # no folder chosen yet
    dialog.folder.setText(str(tmp_path))
    assert ok_button.isEnabled()

    dialog.step_um.setValue(2.5)
    dialog.n_steps.setValue(3)
    assert dialog._positions.text() == "Moves from 0 to 5 µm"
    assert dialog.camera.currentText() == mmcore.getCameraDevice()
    assert dialog._exposure.text() == "10 ms (set in the toolbar)"
    assert dialog.normalized_max.text() == "Auto (camera max)"
    assert dialog.value() == SweepSettings(
        stage=mmcore.getFocusDevice(),
        step_um=2.5,
        n_steps=3,
        return_to_start=True,
        normalized_max=0,
        folder=str(tmp_path),
        camera=mmcore.getCameraDevice(),
        scans=1,
    )

    # the next dialog is pre-filled from the last settings
    again = SweepDialog(mmcore, dialog.value())
    qtbot.addWidget(again)
    assert again.value() == dialog.value()


def _out_dir(tmp_path: Path) -> Path:
    # conftest puts an "icons" folder in tmp_path, so sweeps go in their own folder
    out = tmp_path / "sweeps"
    out.mkdir()
    return out


def test_sweep_saves_three_files_per_step(mmcore: CMMCorePlus, tmp_path: Path) -> None:
    out = _out_dir(tmp_path)
    stage = mmcore.getFocusDevice()
    start = mmcore.getPosition(stage)
    settings = SweepSettings(stage, 2.0, 3, True, 4095, str(out))
    positions = [start + i * 2.0 for i in range(3)]

    steps = list(sweep_stage(mmcore, settings, positions, out, threading.Event()))

    assert [step["position (µm)"] for step in steps] == positions
    saved = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert saved == [
        *(f"png/step_00{i}.png" for i in range(3)),
        *(f"png_normalized/step_00{i}_normalized.png" for i in range(3)),
        *(f"tif/step_00{i}.tif" for i in range(3)),
    ]
    assert steps[0]["files"] == (
        "tif/step_000.tif, png/step_000.png, png_normalized/step_000_normalized.png"
    )
    assert mmcore.getPosition(stage) == start


def _menu_with_sweep(
    qtbot: QtBot, mmcore: CMMCorePlus, monkeypatch: MonkeyPatch, settings: SweepSettings
) -> tuple[QMenu, CustomLog]:
    monkeypatch.setattr(SweepDialog, "exec", lambda self: 1)  # "OK" clicked
    monkeypatch.setattr(SweepDialog, "value", lambda self: settings)
    menu, log = QMenu(), CustomLog()  # type: ignore[no-untyped-call]
    qtbot.addWidget(menu)
    qtbot.addWidget(log)
    add_menu_entry(menu, mmcore, log)
    return menu, log


def test_menu_runs_sweep_in_background(
    qtbot: QtBot, mmcore: CMMCorePlus, tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    out = _out_dir(tmp_path)
    settings = SweepSettings(mmcore.getFocusDevice(), 1.0, 4, True, 4095, str(out))
    menu, log = _menu_with_sweep(qtbot, mmcore, monkeypatch, settings)
    action = menu.actions()[0]

    action.trigger()
    assert action.text() == "Stop stage sweep"
    qtbot.waitUntil(lambda: action.text() == stage_sweep.MENU_TEXT, timeout=10_000)

    (sweep_dir,) = out.iterdir()
    assert len(list(sweep_dir.glob("tif/*.tif"))) == 4
    text = log.text.toPlainText()
    assert "ERROR" not in text
    assert "exposure (ms)" in text
    assert "wait after each move: until the stage reports it is done" in text
    assert "result: complete" in text


def test_second_click_stops_sweep(
    qtbot: QtBot, mmcore: CMMCorePlus, tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    stage = mmcore.getFocusDevice()
    start = mmcore.getPosition(stage)
    mmcore.setExposure(100)
    out = _out_dir(tmp_path)
    settings = SweepSettings(stage, 1.0, 20, True, 4095, str(out))
    menu, log = _menu_with_sweep(qtbot, mmcore, monkeypatch, settings)
    action = menu.actions()[0]

    action.trigger()
    qtbot.waitUntil(lambda: any(out.glob("*/tif/*.tif")), timeout=10_000)
    action.trigger()  # stop
    qtbot.waitUntil(lambda: action.text() == stage_sweep.MENU_TEXT, timeout=10_000)

    assert 0 < len(list(out.glob("*/tif/*.tif"))) < 20
    assert "result: stopped early (Stop clicked)" in log.text.toPlainText()
    assert mmcore.getPosition(stage) == start


# ------------------------------- the end of travel --------------------------------

OUT_OF_RANGE_UM = 50_000.0  # the demo Z stage refuses this: "Position out of range"


def _run_to_end(
    sweep: Generator[dict[str, Any], None, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run a sweep; return the steps it yielded and how it ended."""
    steps = []
    while True:
        try:
            steps.append(next(sweep))
        except StopIteration as end:
            return steps, end.value


def test_sweep_ends_at_stage_limit_and_keeps_steps(
    mmcore: CMMCorePlus, tmp_path: Path
) -> None:
    out = _out_dir(tmp_path)
    stage = mmcore.getFocusDevice()
    settings = SweepSettings(stage, 1.0, 4, True, 4095, str(out))
    positions = [0.0, 1.0, OUT_OF_RANGE_UM, 3.0]

    steps, ending = _run_to_end(
        sweep_stage(mmcore, settings, positions, out, threading.Event())
    )

    assert len(steps) == 2
    assert sorted(p.name for p in out.glob("tif/*.tif")) == [
        "step_000.tif",
        "step_001.tif",
    ]
    assert ending["result"] == stage_sweep.ENDINGS["stage_limit"]
    assert ending["steps saved"] == "2 of 4"
    assert "could not move to 50000 µm" in ending["reason"]
    assert "Position out of range" in ending["reason"]
    assert "error" not in ending
    assert mmcore.getPosition(stage) == 0.0  # moved back to the start


def test_sweep_ends_when_stage_stops_short(
    mmcore: CMMCorePlus, tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    # like a stage that halts at a limit switch, at 2 µm, without an error
    set_position = mmcore.setPosition
    monkeypatch.setattr(
        mmcore, "setPosition", lambda label, pos: set_position(label, min(pos, 2.0))
    )
    out = _out_dir(tmp_path)
    settings = SweepSettings(mmcore.getFocusDevice(), 1.0, 5, True, 4095, str(out))

    steps, ending = _run_to_end(
        sweep_stage(mmcore, settings, [0.0, 1.0, 2.0, 3.0, 4.0], out, threading.Event())
    )

    assert [step["position (µm)"] for step in steps] == [0.0, 1.0, 2.0]
    assert ending["steps saved"] == "3 of 5"
    assert ending["reason"] == "Z stopped at 2 µm instead of 3 µm"


def test_menu_reports_stage_limit_and_resets(
    qtbot: QtBot, mmcore: CMMCorePlus, tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    out = _out_dir(tmp_path)
    stage = mmcore.getFocusDevice()
    settings = SweepSettings(stage, OUT_OF_RANGE_UM, 3, True, 4095, str(out))
    menu, log = _menu_with_sweep(qtbot, mmcore, monkeypatch, settings)
    action = menu.actions()[0]

    action.trigger()
    qtbot.waitUntil(lambda: action.text() == stage_sweep.MENU_TEXT, timeout=10_000)

    assert len(list(out.glob("*/tif/*.tif"))) == 1
    text = log.text.toPlainText()
    assert "ERROR" not in text
    assert f"result: {stage_sweep.ENDINGS['stage_limit']}" in text
    assert "steps saved: 1 of 3" in text
    assert "reason: Z could not move to 50000 µm" in text
    assert mmcore.getPosition(stage) == 0.0


def test_menu_reports_error_and_resets(
    qtbot: QtBot, mmcore: CMMCorePlus, tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    snap = mmcore.snap
    calls = 0

    def snap_fails_second_time(*args: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("camera timed out")
        return snap(*args)

    monkeypatch.setattr(mmcore, "snap", snap_fails_second_time)
    out = _out_dir(tmp_path)
    settings = SweepSettings(mmcore.getFocusDevice(), 1.0, 3, True, 4095, str(out))
    menu, log = _menu_with_sweep(qtbot, mmcore, monkeypatch, settings)
    action = menu.actions()[0]

    action.trigger()
    qtbot.waitUntil(lambda: action.text() == stage_sweep.MENU_TEXT, timeout=10_000)

    text = log.text.toPlainText()
    assert "ERROR - Stage sweep (template)\n    camera timed out" in text
    assert "result: failed" in text
    assert "steps saved: 1 of 3" in text
    assert mmcore.getPosition(mmcore.getFocusDevice()) == 0.0


# --------------------------------- stepper stages ---------------------------------


def _act_like_standa(
    mmcore: CMMCorePlus, monkeypatch: MonkeyPatch, lag_readings: int = 5
) -> None:
    """Make the demo Z stage act like a Standa stage: `waitForDevice` returns at
    once, and the position only changes a few readings after a move.
    """
    set_position, get_position = mmcore.setPosition, mmcore.getPosition
    lag = {"left": 0, "old": 0.0}

    def set_later(label: str, pos: float) -> None:
        lag["old"], lag["left"] = get_position(label), lag_readings
        set_position(label, pos)

    def get_lagging(label: str) -> float:
        if lag["left"]:
            lag["left"] -= 1
            return lag["old"]
        return float(get_position(label))

    monkeypatch.setattr(mmcore, "setPosition", set_later)
    monkeypatch.setattr(mmcore, "getPosition", get_lagging)
    monkeypatch.setattr(_pl_stages, "SETTLE_POLL_S", 0)  # no pause between readings


@pytest.mark.parametrize("stepper", [True, False])
def test_stepper_stage_is_watched_until_it_arrives(
    mmcore: CMMCorePlus, tmp_path: Path, monkeypatch: MonkeyPatch, stepper: bool
) -> None:
    _act_like_standa(mmcore, monkeypatch)
    monkeypatch.setattr(stage_sweep, "is_stepper", lambda mmc, stage: stepper)
    out = _out_dir(tmp_path)
    stage = mmcore.getFocusDevice()
    settings = SweepSettings(stage, 10.0, 3, True, 4095, str(out))

    steps, ending = _run_to_end(
        sweep_stage(mmcore, settings, [0.0, 10.0, 20.0], out, threading.Event())
    )

    if stepper:
        assert [step["position (µm)"] for step in steps] == [0.0, 10.0, 20.0]
        assert ending["result"] == "complete"
        assert mmcore.getPosition(stage) == 0.0  # back at the start
    else:  # what happened to the VB Filter: its position was read before it moved
        assert len(steps) == 1
        assert ending["reason"] == "Z stopped at 0 µm instead of 10 µm"


def test_stepper_stage_at_limit_switch_ends_sweep(
    mmcore: CMMCorePlus, tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    # a stepper stage that halts at a limit switch at 15 µm, without an error
    set_position = mmcore.setPosition
    monkeypatch.setattr(
        mmcore, "setPosition", lambda label, pos: set_position(label, min(pos, 15.0))
    )
    monkeypatch.setattr(stage_sweep, "is_stepper", lambda mmc, stage: True)
    monkeypatch.setattr(_pl_stages, "SETTLE_POLL_S", 0)
    out = _out_dir(tmp_path)
    stage = mmcore.getFocusDevice()
    settings = SweepSettings(stage, 10.0, 4, True, 4095, str(out))

    steps, ending = _run_to_end(
        sweep_stage(mmcore, settings, [0.0, 10.0, 20.0, 30.0], out, threading.Event())
    )

    assert len(steps) == 2
    assert ending["result"] == stage_sweep.ENDINGS["stage_limit"]
    assert ending["reason"].startswith("Z could not move to 20 µm")
    assert "Did it reach a limit switch?" in ending["reason"]
    assert mmcore.getPosition(stage) == 0.0


def test_is_stepper_follows_the_device_adapter(
    mmcore: CMMCorePlus, monkeypatch: MonkeyPatch
) -> None:
    stage = mmcore.getFocusDevice()
    assert mmcore.getDeviceLibrary(stage) == "DemoCamera"
    assert not stage_sweep.is_stepper(mmcore, stage)
    monkeypatch.setattr(stage_sweep, "STEPPER_LIBRARIES", ("democam",))
    assert stage_sweep.is_stepper(mmcore, stage)
    assert not stage_sweep.is_stepper(mmcore, "no such stage")


# ------------------------------ spectrometer sweeps ------------------------------


def _make_spectrometer(mmcore: CMMCorePlus, width: int = 512) -> None:
    """Turn the demo camera into a 'spectrometer': a one-row image, like the CCS100."""
    mmcore.setROI(0, 0, width, 1)


def test_spectrum_sweep_saves_hdf5_and_plots(
    mmcore: CMMCorePlus, tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    _make_spectrometer(mmcore)
    wavelengths = np.linspace(400.0, 700.0, 512)
    monkeypatch.setattr(stage_sweep, "load_wavelength_calibration", lambda: wavelengths)
    out = _out_dir(tmp_path)
    stage = mmcore.getFocusDevice()
    start = mmcore.getPosition(stage)
    settings = SweepSettings(stage, 2.0, 3, True, 1000, str(out), scans=2)
    positions = [start + i * 2.0 for i in range(3)]

    steps = list(sweep_stage(mmcore, settings, positions, out, threading.Event()))

    saved = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert saved == [
        *(f"png/step_00{i}.png" for i in range(3)),
        *(f"png_normalized/step_00{i}_normalized.png" for i in range(3)),
        "spectra.h5",
    ]
    assert steps[0]["files"] == (
        "spectra.h5, png/step_000.png, png_normalized/step_000_normalized.png"
    )
    assert steps[0]["peak at"].endswith(" nm")
    assert mmcore.getPosition(stage) == start

    with h5py.File(out / "spectra.h5", "r") as f:
        assert f["entry"].attrs["schema"] == "pymmcore-gui-mda-hdf5"
        sweep = f["entry/sweeps/sweep_0001"]
        assert sweep.attrs["status"] == "complete"
        assert sweep.attrs["mode"] == "stage_sweep"
        spectra = sweep["data/spectra"][()]
        assert spectra.shape == (3, 512)
        assert json.loads(sweep["data/spectra"].attrs["axes"]) == ["step", "wavelength"]
        assert np.all(spectra > 0)
        assert spectra.max() <= 2 * 65535  # a sum of 2 16-bit scans
        assert sweep["data/valid"][()].tolist() == [True, True, True]
        np.testing.assert_allclose(sweep["data/position_um"][()], positions)
        np.testing.assert_allclose(sweep["axes/position_um"][()], positions)
        np.testing.assert_allclose(sweep["axes/wavelength_nm"][()], wavelengths)
        summary = json.loads(sweep["metadata/summary_json"][()])
        assert summary["camera_label"] == mmcore.getCameraDevice()
        assert summary["integrated_scans"] == 2
        assert summary["stepper_stage"] is False
        records = [json.loads(r) for r in sweep["metadata/frame_records"][()]]
        assert [r["step"] for r in records] == [0, 1, 2]
        assert records[1]["target_um"] == positions[1]

    plot = Image.open(out / "png" / "step_000.png")
    assert plot.size == (960, 540)
    assert plot.convert("RGB").getpixel((2, 2)) == (255, 255, 255)  # white background


def test_spectrum_sweep_without_matching_calibration_uses_pixels(
    mmcore: CMMCorePlus, tmp_path: Path
) -> None:
    # the real wvl_cal.csv has 3648 wavelengths, so it doesn't fit 300 pixels
    _make_spectrometer(mmcore, width=300)
    out = _out_dir(tmp_path)
    settings = SweepSettings(mmcore.getFocusDevice(), 1.0, 2, True, 0, str(out))

    steps = list(sweep_stage(mmcore, settings, [0.0, 1.0], out, threading.Event()))

    assert steps[0]["peak at"].endswith(" px")
    with h5py.File(out / "spectra.h5", "r") as f:
        axes = f["entry/sweeps/sweep_0001/axes"]
        assert "wavelength_nm" not in axes
        assert axes["pixel"][()].tolist() == list(range(300))


def test_stopped_spectrum_sweep_is_marked_canceled(
    mmcore: CMMCorePlus, tmp_path: Path
) -> None:
    _make_spectrometer(mmcore)
    out = _out_dir(tmp_path)
    stop = threading.Event()
    settings = SweepSettings(mmcore.getFocusDevice(), 1.0, 3, True, 0, str(out))

    sweep = sweep_stage(mmcore, settings, [0.0, 1.0, 2.0], out, stop)
    next(sweep)
    stop.set()
    assert list(sweep) == []

    with h5py.File(out / "spectra.h5", "r") as f:
        group = f["entry/sweeps/sweep_0001"]
        assert group.attrs["status"] == "canceled"
        assert group["data/valid"][()].tolist() == [True, False, False]


def test_spectrum_sweep_at_stage_limit_is_marked_in_hdf5(
    mmcore: CMMCorePlus, tmp_path: Path
) -> None:
    _make_spectrometer(mmcore)
    out = _out_dir(tmp_path)
    settings = SweepSettings(mmcore.getFocusDevice(), 1.0, 3, True, 0, str(out))
    positions = [0.0, OUT_OF_RANGE_UM, 2.0]

    _, ending = _run_to_end(
        sweep_stage(mmcore, settings, positions, out, threading.Event())
    )

    assert ending["steps saved"] == "1 of 3"
    with h5py.File(out / "spectra.h5", "r") as f:
        group = f["entry/sweeps/sweep_0001"]
        assert group.attrs["status"] == "stage_limit"
        assert "could not move to 50000 µm" in group.attrs["error"]
        assert group["data/valid"][()].tolist() == [True, False, False]
        assert np.isnan(group["data/position_um"][1])


def test_sweep_writer_appends_numbered_sweeps(tmp_path: Path) -> None:
    path = tmp_path / "spectra.h5"
    for _ in range(2):
        writer = HDF5SweepWriter(path, positions_um=[0.0, 1.0], metadata={})
        writer.start(np.zeros((1, 4), dtype=np.uint16), None)
        writer.write(np.ones(4, dtype=np.uint16), step=0, position_um=0.0)
        writer.close("failed", "stage error")

    with h5py.File(path, "r") as f:
        assert sorted(f["entry/sweeps"]) == ["sweep_0001", "sweep_0002"]
        group = f["entry/sweeps/sweep_0002"]
        assert group.attrs["status"] == "failed"
        assert group.attrs["error"] == "stage error"
        assert group["data/spectra"][0].tolist() == [1, 1, 1, 1]


def test_auto_white_level(mmcore: CMMCorePlus, tmp_path: Path) -> None:
    settings = SweepSettings(mmcore.getFocusDevice(), 1.0, 2, True, 0, "", scans=3)
    camera_max = 2 ** mmcore.getImageBitDepth() - 1
    assert with_white_level(mmcore, settings).normalized_max == camera_max

    _make_spectrometer(mmcore)  # spectra are a sum of scans
    assert with_white_level(mmcore, settings).normalized_max == 3 * camera_max

    settings.normalized_max = 500  # a value typed in the dialog is kept
    assert with_white_level(mmcore, settings).normalized_max == 500


def test_menu_sweeps_with_chosen_camera_then_switches_back(
    qtbot: QtBot, mmcore: CMMCorePlus, tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    # a second demo camera stands in for the CCS100
    mmcore.loadDevice("Spectro", "DemoCamera", "DCam")
    mmcore.initializeDevice("Spectro")
    mmcore.setCameraDevice("Spectro")
    _make_spectrometer(mmcore, width=256)
    spectro_max = 2 ** mmcore.getImageBitDepth() - 1
    mmcore.setCameraDevice("Camera")

    dialog = SweepDialog(mmcore)
    qtbot.addWidget(dialog)
    dialog.camera.setCurrentText("Spectro")
    assert "while Spectro is the active camera" in dialog._exposure.text()

    out = _out_dir(tmp_path)
    settings = SweepSettings(
        mmcore.getFocusDevice(), 1.0, 3, True, 0, str(out), camera="Spectro"
    )
    menu, log = _menu_with_sweep(qtbot, mmcore, monkeypatch, settings)
    action = menu.actions()[0]

    action.trigger()
    assert mmcore.getCameraDevice() == "Spectro"
    qtbot.waitUntil(lambda: action.text() == stage_sweep.MENU_TEXT, timeout=10_000)
    assert mmcore.getCameraDevice() == "Camera"  # switched back

    (sweep_dir,) = out.iterdir()
    with h5py.File(sweep_dir / "spectra.h5", "r") as f:
        assert f["entry/sweeps/sweep_0001/data/spectra"].shape == (3, 256)
        assert f["entry/sweeps/sweep_0001"].attrs["status"] == "complete"
    text = log.text.toPlainText()
    assert "ERROR" not in text
    assert "camera: Spectro" in text
    assert f"normalized PNG range: 0 to {spectro_max}" in text
    assert "result: complete" in text
