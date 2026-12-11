"""Template: step a stage, snap an image at each step, and save it as TIFF + PNGs.

Run it from Custom > Stage sweep (template). A dialog asks for the stage, step
size, number of images and folder. Click the menu item again to stop early.

Each sweep gets its own folder, with one subfolder per kind of file:

    sweep_20261127_153000/
        tif/step_000.tif                         raw data, for analysis
        png/step_000.png                         stretched to its own min/max
        png_normalized/step_000_normalized.png   fixed 0..white-level scale, so
                                                 brightness compares between steps
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from pymmcore_plus import DeviceType
from superqt.utils import create_worker

from pymmcore_gui._image_export import save_normalized_png, save_png, save_tif
from pymmcore_gui._qt.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QSpinBox,
    QWidget,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from pymmcore_plus import CMMCorePlus

    from pymmcore_gui.widgets._custom_log import CustomLog

# ------------------ defaults for the dialog's first opening -------------------
STEP_UM = 1.0  # distance between images in µm (negative moves the other way)
N_STEPS = 5  # number of images to take
RETURN_TO_START = True  # move the stage back to where it started when done
NORMALIZE_MAX = 0  # white level of *_normalized.png. 0 = camera max (4095 at 12-bit)
# ------------------------------------------------------------------------------

MENU_TEXT = "Stage sweep (template)"
SUBFOLDERS = ("tif", "png", "png_normalized")


@dataclass
class SweepSettings:
    """Everything one sweep needs. SweepDialog fills it in."""

    stage: str
    step_um: float
    n_steps: int
    return_to_start: bool
    normalized_max: int
    folder: str


def add_menu_entry(menu: QMenu, mmc: CMMCorePlus, log: CustomLog) -> None:
    """Add the sweep to `menu`. The sweep's progress is written to `log`."""
    action = menu.addAction(MENU_TEXT)
    stop = threading.Event()
    running = False
    last: SweepSettings | None = None  # pre-fills the dialog next time

    def run(checked: bool = False) -> None:
        nonlocal running, last
        if running:  # second click while a sweep runs: ask it to stop
            stop.set()
            return

        try:
            if mmc.mda.is_running():
                raise RuntimeError("An MDA is running. Wait for it to finish.")

            dialog = SweepDialog(mmc, last, parent=menu.parentWidget())
            if not dialog.exec():
                return  # cancelled
            settings = last = dialog.value()

            save_dir = new_sweep_folder(Path(settings.folder))
            if mmc.isSequenceRunning():
                mmc.stopSequenceAcquisition()  # snap() can't run during live mode

            start = mmc.getPosition(settings.stage)
            positions = [start + i * settings.step_um for i in range(settings.n_steps)]
        except Exception as e:
            log.add_error(MENU_TEXT, str(e))
            return

        log.add_result(
            f"{MENU_TEXT} started",
            {
                "stage": settings.stage,
                "positions (µm)": [round(p, 3) for p in positions],
                "camera": mmc.getCameraDevice(),
                "exposure (ms)": mmc.getExposure(),
                "normalized PNG range": f"0 to {settings.normalized_max}",
                "folder": save_dir,
            },
        )

        def on_finished(*_: object) -> None:
            nonlocal running
            running = False
            action.setText(MENU_TEXT)
            log.add_result(
                f"{MENU_TEXT} ended",
                {"stopped early": stop.is_set(), "folder": save_dir},
            )

        # The sweep runs in a background thread so the GUI stays responsive.
        # Each value it yields arrives here, in the main thread, via `yielded`.
        stop.clear()
        running = True
        action.setText("Stop stage sweep")
        worker = create_worker(sweep_stage, mmc, settings, positions, save_dir, stop)
        worker.yielded.connect(lambda step: log.add_result(MENU_TEXT, step))
        worker.errored.connect(lambda e: log.add_error(MENU_TEXT, str(e)))
        worker.finished.connect(on_finished)
        worker.start()

    action.triggered.connect(run)


def sweep_stage(
    mmc: CMMCorePlus,
    settings: SweepSettings,
    positions: Sequence[float],
    save_dir: Path,
    stop: threading.Event,
) -> Iterator[dict]:
    """Move the stage to each position, snap an image, save it, and yield a summary."""
    stage = settings.stage
    start = mmc.getPosition(stage)
    for sub in SUBFOLDERS:
        (save_dir / sub).mkdir(exist_ok=True)
    try:
        for i, target in enumerate(positions):
            if stop.is_set():
                break

            # 1. Move, then wait until the stage reports it has arrived.
            #    To sweep another parameter, replace these two lines, e.g.:
            #    mmc.setProperty("Filter", "Wavelength", value)
            #    mmc.waitForDevice("Filter")
            mmc.setPosition(stage, target)
            mmc.waitForDevice(stage)

            # 2. Snap. This also updates the image preview in the GUI.
            image = mmc.snap()

            # 3. Save each kind in its own subfolder: raw .tif for analysis,
            #    stretched .png for viewing, and a normalized .png on the same
            #    0..normalized_max scale for every step.
            name = f"step_{i:03d}"
            saved = [
                save_tif(image, save_dir / "tif" / name),
                save_png(image, save_dir / "png" / name),
                save_normalized_png(
                    image, save_dir / "png_normalized" / name, settings.normalized_max
                ),
            ]

            yield {
                "step": f"{i + 1}/{len(positions)}",
                "position (µm)": round(mmc.getPosition(stage), 3),
                "exposure (ms)": mmc.getExposure(),
                "files": ", ".join(p.relative_to(save_dir).as_posix() for p in saved),
                "mean": round(float(np.mean(image)), 2),
                "max": int(np.max(image)),
            }
    finally:
        if settings.return_to_start:
            mmc.setPosition(stage, start)
            mmc.waitForDevice(stage)


class SweepDialog(QDialog):
    """Asks for the sweep settings. After OK, `value()` returns them."""

    def __init__(
        self,
        mmc: CMMCorePlus,
        last: SweepSettings | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Stage sweep")
        self._mmc = mmc

        stages = list(mmc.getLoadedDevicesOfType(DeviceType.Stage))
        if not stages:
            raise RuntimeError("No one-axis stage is loaded.")

        self.stage = QComboBox()
        self.stage.addItems(stages)
        self.step_um = QDoubleSpinBox()
        self.step_um.setRange(-10_000, 10_000)
        self.step_um.setDecimals(3)
        self.step_um.setSuffix(" µm")
        self.n_steps = QSpinBox()
        self.n_steps.setRange(1, 10_000)
        self.return_to_start = QCheckBox("Move back to the start when done")
        self.normalized_max = QSpinBox()
        self.normalized_max.setRange(1, 65_535)
        self.folder = QLineEdit()
        browse = QPushButton("Browse…")
        self._positions = QLabel()

        # Pre-fill from the last sweep, or from the defaults at the top of the file.
        s = last or SweepSettings(
            stage=mmc.getFocusDevice(),
            step_um=STEP_UM,
            n_steps=N_STEPS,
            return_to_start=RETURN_TO_START,
            normalized_max=NORMALIZE_MAX or 2 ** mmc.getImageBitDepth() - 1,
            folder="",
        )
        if s.stage in stages:
            self.stage.setCurrentText(s.stage)
        self.step_um.setValue(s.step_um)
        self.n_steps.setValue(s.n_steps)
        self.return_to_start.setChecked(s.return_to_start)
        self.normalized_max.setValue(s.normalized_max)
        self.folder.setText(s.folder)

        folder_row = QHBoxLayout()
        folder_row.addWidget(self.folder)
        folder_row.addWidget(browse)
        self._buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )

        form = QFormLayout(self)
        form.addRow("Stage", self.stage)
        form.addRow("Step", self.step_um)
        form.addRow("Number of images", self.n_steps)
        form.addRow("", self._positions)
        form.addRow("", self.return_to_start)
        exposure = QLabel(f"{mmc.getExposure():g} ms (set in the toolbar)")
        form.addRow("Exposure", exposure)
        form.addRow("Normalized PNG white level", self.normalized_max)
        form.addRow("Save in folder", folder_row)
        form.addRow(self._buttons)

        self.stage.currentTextChanged.connect(self._update_positions)
        self.step_um.valueChanged.connect(self._update_positions)
        self.n_steps.valueChanged.connect(self._update_positions)
        self.folder.textChanged.connect(self._update_ok_button)
        browse.clicked.connect(self._browse)
        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)
        self._update_positions()
        self._update_ok_button()

    def value(self) -> SweepSettings:
        """Return the settings currently shown in the dialog."""
        return SweepSettings(
            stage=self.stage.currentText(),
            step_um=self.step_um.value(),
            n_steps=self.n_steps.value(),
            return_to_start=self.return_to_start.isChecked(),
            normalized_max=self.normalized_max.value(),
            folder=self.folder.text().strip(),
        )

    def _update_positions(self, *_: object) -> None:
        """Show where the stage will start and end, to catch typos before moving."""
        try:
            start = self._mmc.getPosition(self.stage.currentText())
        except Exception:
            self._positions.setText("Stage position unavailable")
            return
        end = start + (self.n_steps.value() - 1) * self.step_um.value()
        self._positions.setText(f"Moves from {start:g} to {end:g} µm")

    def _update_ok_button(self, *_: object) -> None:
        """Only allow OK once an existing folder is chosen."""
        text = self.folder.text().strip()
        ok_button = self._buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok_button is not None:
            ok_button.setEnabled(bool(text) and Path(text).is_dir())

    def _browse(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "Folder for sweep images", self.folder.text()
        )
        if folder:
            self.folder.setText(folder)


def new_sweep_folder(parent: Path) -> Path:
    """Create a time-stamped folder for one sweep, e.g. sweep_20261127_153000."""
    name = datetime.now().strftime("sweep_%Y%m%d_%H%M%S")
    path, n = parent / name, 1
    while path.exists():  # two sweeps started in the same second
        path, n = parent / f"{name}_{n}", n + 1
    path.mkdir(parents=True)
    return path
