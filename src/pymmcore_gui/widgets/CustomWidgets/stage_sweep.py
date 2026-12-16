"""Template: step a stage, snap at each step, and save what the camera saw.

Run it from Custom Menu > Stage sweep (template). A dialog asks for the camera,
stage, step size, number of images and folder. Click the menu item again to stop
early. If the stage can't reach the next position (e.g. the end of its travel),
the sweep ends there. Either way, everything saved so far is kept, and the log
says how the sweep ended. If the sweep switches camera, it switches back when it
ends.

Stepper stages whose driver never says it is busy (Standa) are watched after
each move until they stop at the target (`_pl_stages.settle`, as in PL mapping);
otherwise the camera would snap while the stage is still moving.

Each sweep gets its own folder. A camera image is saved as:

    sweep_20261127_153000/
        tif/step_000.tif                         raw data, for analysis
        png/step_000.png                         stretched to its own min/max
        png_normalized/step_000_normalized.png   fixed 0..white-level scale, so
                                                 brightness compares between steps

A spectrometer (a camera whose image is one row, e.g. the CCS100) sums the
toolbar's "Number of scans" at each step, like Snap does, and saves:

    sweep_20261215_153000/
        spectra.h5                               every step, in the same HDF5
                                                 format as the PL maps, under
                                                 entry/sweeps/sweep_0001
        png/step_000.png                         plot, y axis fitted to the data
        png_normalized/step_000_normalized.png   plot, y axis 0..white level
"""

from __future__ import annotations

import dataclasses
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from pymmcore_plus import DeviceType
from superqt.utils import create_worker

from pymmcore_gui._hdf5_writer import HDF5SweepWriter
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
from pymmcore_gui._settings import Settings
from pymmcore_gui._spectrum_export import save_spectrum_png, spectrum_axis
from pymmcore_gui._wavelength_calibration import (
    WAVELENGTH_CALIBRATION_FILE,
    load_wavelength_calibration,
)
from pymmcore_gui.widgets.CustomWidgets._pl_stages import move_z

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence

    from pymmcore_plus import CMMCorePlus

    from pymmcore_gui.widgets._custom_log import CustomLog

# ------------------ defaults for the dialog's first opening -------------------
STEP_UM = 1.0  # distance between images in µm (negative moves the other way)
N_STEPS = 5  # number of images to take
RETURN_TO_START = True  # move the stage back to where it started when done
NORMALIZE_MAX = 0  # white level of *_normalized.png. 0 = camera max (4095 at 12-bit)
# ------------------------------------------------------------------------------

MENU_TEXT = "Stage sweep (template)"
SUBFOLDERS = ("tif", "png", "png_normalized")  # for camera images
SPECTRUM_SUBFOLDERS = ("png", "png_normalized")  # for spectra; data go in SPECTRA_FILE
SPECTRA_FILE = "spectra.h5"
# Device adapters (libraries) of stepper stages that never report being busy, so
# that `waitForDevice` returns before they have moved. Their moves are watched
# until the position settles; see `_pl_stages.settle`.
STEPPER_LIBRARIES = ("Standa",)  # matches Standa, Standa8SMC4 and StandaStage
# For other stages, the sweep ends if the stage stops further than half a step
# (and at least this many µm) from where it was sent, e.g. at a limit switch.
# (For stepper stages, `settle` makes this check, within 2 µm.)
POSITION_TOLERANCE_UM = 0.05
ENDINGS = {  # status in spectra.h5: how it reads in the log
    "complete": "complete",
    "canceled": "stopped early (Stop clicked)",
    "stage_limit": "ended early: the stage could not reach the next position",
    "failed": "failed",
}


@dataclass
class SweepSettings:
    """Everything one sweep needs. SweepDialog fills it in."""

    stage: str
    step_um: float
    n_steps: int
    return_to_start: bool
    normalized_max: int  # white level of the normalized PNGs; 0 = camera max
    folder: str
    camera: str = ""  # "" = use the current camera
    scans: int = 1  # spectrometers only: scans summed at each step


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

        previous_camera = mmc.getCameraDevice()

        def restore_camera() -> None:
            """Switch back to the camera that was active before the sweep."""
            if not previous_camera or mmc.getCameraDevice() == previous_camera:
                return
            try:
                mmc.setCameraDevice(previous_camera)
            except Exception as e:
                log.add_error(
                    MENU_TEXT, f"Could not switch back to {previous_camera}: {e}"
                )

        try:
            if mmc.mda.is_running():
                raise RuntimeError("An MDA is running. Wait for it to finish.")

            dialog = SweepDialog(mmc, last, parent=menu.parentWidget())
            if not dialog.exec():
                return  # cancelled
            last = dialog.value()

            save_dir = new_sweep_folder(Path(last.folder))
            if mmc.isSequenceRunning():
                mmc.stopSequenceAcquisition()  # snap() can't run during live mode
            if last.camera and last.camera != previous_camera:
                mmc.setCameraDevice(last.camera)
            settings = with_white_level(mmc, last)

            start = mmc.getPosition(settings.stage)
            positions = [start + i * settings.step_um for i in range(settings.n_steps)]
        except Exception as e:
            restore_camera()
            log.add_error(MENU_TEXT, str(e))
            return

        details: dict[str, Any] = {
            "stage": settings.stage,
            "wait after each move": (
                "until the position stops changing (stepper stage)"
                if is_stepper(mmc, settings.stage)
                else "until the stage reports it is done"
            ),
            "positions (µm)": [round(p, 3) for p in positions],
            "camera": mmc.getCameraDevice(),
            "exposure (ms)": mmc.getExposure(),
        }
        if mmc.getImageHeight() == 1:
            details["scans per step"] = settings.scans
            calibrated = wavelength_calibration(mmc.getImageWidth()) is not None
            details["x axis"] = "wavelength (nm)" if calibrated else "pixel"
        details["normalized PNG range"] = f"0 to {settings.normalized_max}"
        details["folder"] = save_dir
        log.add_result(f"{MENU_TEXT} started", details)

        ending: dict[str, Any] = {}  # how the sweep ended: what sweep_stage returns

        def on_finished(*_: object) -> None:
            nonlocal running
            running = False
            action.setText(MENU_TEXT)
            restore_camera()
            if error := ending.pop("error", None):
                log.add_error(MENU_TEXT, error)
            log.add_result(f"{MENU_TEXT} ended", {**ending, "folder": save_dir})

        # The sweep runs in a background thread so the GUI stays responsive.
        # Each value it yields arrives here, in the main thread, via `yielded`,
        # and the value it returns at the end via `returned`.
        stop.clear()
        running = True
        action.setText("Stop stage sweep")
        worker = create_worker(sweep_stage, mmc, settings, positions, save_dir, stop)
        worker.yielded.connect(lambda step: log.add_result(MENU_TEXT, step))
        worker.returned.connect(ending.update)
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
) -> Generator[dict[str, Any], None, dict[str, Any]]:
    """Move the stage to each position, snap, save, and yield a summary per step.

    The sweep ends early when Stop is clicked or the stage can't reach the next
    position (e.g. the end of its travel); what was saved until then is kept.
    Returns how the sweep ended, for the log.

    Errors are returned, not raised: in a background thread, superqt mistakes a
    RuntimeError (which is what Micro-Manager raises) for a deleted worker and
    never reports that the sweep finished, so the menu would stay on "Stop".
    """
    stage = settings.stage
    start: float | None = None
    stepper = False  # watch the position after each move? See STEPPER_LIBRARIES
    spectra: SpectrumSaver | None = None
    status = "canceled"  # becomes "complete" after the last step; see ENDINGS
    reason, error, n_saved = "", "", 0
    try:
        start = mmc.getPosition(stage)
        stepper = is_stepper(mmc, stage)
        # A one-row image comes from a spectrometer such as the CCS100.
        if mmc.getImageHeight() == 1:
            spectra = SpectrumSaver(mmc, settings, positions, save_dir)
        for sub in SUBFOLDERS if spectra is None else SPECTRUM_SUBFOLDERS:
            (save_dir / sub).mkdir(exist_ok=True)
        tolerance = max(abs(settings.step_um) / 2, POSITION_TOLERANCE_UM)

        for i, target in enumerate(positions):
            if stop.is_set():
                break

            # 1. Move, and wait until the stage has arrived: for a stepper stage,
            #    until its position stops changing at the target. If it can't get
            #    there (end of travel), the sweep ends here.
            #    To sweep another parameter, replace the move, e.g. with:
            #    mmc.setProperty("Filter", "Wavelength", value)
            #    mmc.waitForDevice("Filter")
            try:
                move_z(mmc, stage, target, stepper=stepper)
            except Exception as e:  # "Position out of range", or a limit switch
                status = "stage_limit"
                reason = f"{stage} could not move to {target:g} µm: {e}"
                break
            position = mmc.getPosition(stage)
            if not stepper and abs(position - target) > tolerance:  # stopped short
                status = "stage_limit"
                reason = f"{stage} stopped at {position:g} µm instead of {target:g} µm"
                break

            # 2. Snap and 3. save. Snapping also updates the preview in the GUI.
            if spectra is None:
                image = mmc.snap()
                saved = save_image(image, save_dir, f"step_{i:03d}", settings)
                values = {
                    "mean": round(float(np.mean(image)), 2),
                    "max": int(np.max(image)),
                }
            else:
                spectrum = snap_spectrum(mmc, settings.scans)
                saved = spectra.save(spectrum, i, target, position)
                values = spectra.summary(spectrum)

            n_saved += 1
            yield {
                "step": f"{i + 1}/{len(positions)}",
                "position (µm)": round(position, 3),
                "exposure (ms)": mmc.getExposure(),
                "files": ", ".join(p.relative_to(save_dir).as_posix() for p in saved),
                **values,
            }
        else:
            status = "complete"
    except Exception as e:
        status, error = "failed", str(e)
    finally:
        if spectra is not None:
            spectra.close(status, reason or error or None)
        if settings.return_to_start and start is not None:
            try:
                move_z(mmc, stage, start, stepper=stepper)
            except Exception as e:
                back = f"Could not move {stage} back to {start:g} µm: {e}"
                error = f"{error}\n    {back}" if error else back

    ending = {
        "result": ENDINGS[status],
        "steps saved": f"{n_saved} of {len(positions)}",
    }
    if reason:
        ending["reason"] = reason
    if error:
        ending["error"] = error  # the menu logs this as an error
    return ending


def save_image(
    image: np.ndarray, save_dir: Path, name: str, settings: SweepSettings
) -> list[Path]:
    """Save a camera image as .tif (raw) and two .png files (stretched, normalized).

    The .tif is for analysis, the stretched .png for viewing, and the normalized
    .png uses the same 0..white level scale for every step.
    """
    return [
        save_tif(image, save_dir / "tif" / name),
        save_png(image, save_dir / "png" / name),
        save_normalized_png(
            image, save_dir / "png_normalized" / name, settings.normalized_max
        ),
    ]


def snap_spectrum(mmc: CMMCorePlus, scans: int) -> np.ndarray:
    """Snap `scans` spectra and return their sum, like Snap and PL mapping do."""
    total = np.asarray(mmc.snap(), dtype=np.float64).reshape(-1)
    for _ in range(scans - 1):
        total += np.asarray(mmc.snap(), dtype=np.float64).reshape(-1)
    return total


class SpectrumSaver:
    """Saves each step's spectrum to spectra.h5, plus two PNG plots."""

    def __init__(
        self,
        mmc: CMMCorePlus,
        settings: SweepSettings,
        positions: Sequence[float],
        save_dir: Path,
    ) -> None:
        self._mmc = mmc
        self._settings = settings
        self._save_dir = save_dir
        n_pixels = mmc.getImageWidth()
        self._wavelengths = wavelength_calibration(n_pixels)
        self.axis = spectrum_axis(n_pixels, self._wavelengths)
        metadata = {
            "mode": "stage_sweep",
            "camera_label": mmc.getCameraDevice(),
            "stage": settings.stage,
            "stepper_stage": is_stepper(mmc, settings.stage),  # moves were watched
            "start_position_um": mmc.getPosition(settings.stage),
            "step_um": settings.step_um,
            "positions_um": list(positions),
            "return_to_start": settings.return_to_start,
            "exposure_ms": mmc.getExposure(),
            "integrated_scans": settings.scans,
            "normalized_png_max": settings.normalized_max,
            "wavelength_calibration_file": (
                str(WAVELENGTH_CALIBRATION_FILE)
                if self._wavelengths is not None
                else ""
            ),
            "started": datetime.now().isoformat(timespec="seconds"),
        }
        self._writer = HDF5SweepWriter(
            save_dir / SPECTRA_FILE, positions_um=list(positions), metadata=metadata
        )
        self._started = False

    def save(
        self, spectrum: np.ndarray, step: int, target: float, position: float
    ) -> list[Path]:
        """Add the spectrum to spectra.h5 and plot it. Returns the files written."""
        if not self._started:  # the file is made from the first spectrum
            self._writer.start(spectrum, self._wavelengths)
            self._started = True
        exposure = self._mmc.getExposure()
        self._writer.write(
            spectrum,
            step=step,
            position_um=position,
            record={
                "target_um": target,
                "exposure_ms": exposure,
                "integrated_scans": self._settings.scans,
                "time": datetime.now().isoformat(timespec="seconds"),
            },
        )

        name = f"step_{step:03d}"
        scans = self._settings.scans
        summed = f", sum of {scans} scans" if scans > 1 else ""
        title = (
            f"{name}    {self._settings.stage} at {position:g} µm    "
            f"{exposure:g} ms{summed}"
        )
        return [
            self._writer.path,
            save_spectrum_png(
                self._save_dir / "png" / f"{name}.png", self.axis, spectrum, title=title
            ),
            save_spectrum_png(
                self._save_dir / "png_normalized" / f"{name}_normalized.png",
                self.axis,
                spectrum,
                title=title,
                y_max=self._settings.normalized_max,
            ),
        ]

    def summary(self, spectrum: np.ndarray) -> dict[str, Any]:
        """Where the spectrum peaks, and how high, for the log."""
        peak = int(np.argmax(spectrum))
        return {
            "peak at": f"{self.axis.values[peak]:g} {self.axis.unit}",
            "max": f"{spectrum[peak]:g}",
        }

    def close(self, status: str, error: str | None = None) -> None:
        """Mark the sweep in spectra.h5 as complete, canceled, stage_limit or failed."""
        self._writer.close(status, error)


def is_stepper(mmc: CMMCorePlus, stage: str) -> bool:
    """Whether `stage` is driven by a device adapter in STEPPER_LIBRARIES."""
    try:
        library = mmc.getDeviceLibrary(stage)
    except Exception:
        return False
    return library.casefold().startswith(
        tuple(name.casefold() for name in STEPPER_LIBRARIES)
    )


def wavelength_calibration(n_pixels: int) -> np.ndarray | None:
    """Return the spectrometer's wavelengths (nm), or None if there is no match.

    Like the live spectrum preview, the calibration file is only used when it has
    exactly one wavelength per pixel; otherwise spectra are saved against pixels.
    """
    try:
        wavelengths = load_wavelength_calibration()
    except (OSError, ValueError):
        return None
    return wavelengths if wavelengths.size == n_pixels else None


def with_white_level(mmc: CMMCorePlus, settings: SweepSettings) -> SweepSettings:
    """Replace an "Auto" (0) white level with the current camera's maximum.

    That is 2**bit depth - 1 (4095 at 12-bit). Spectra are a sum of scans, so for a
    spectrometer it is multiplied by the number of scans.
    """
    if settings.normalized_max > 0:
        return settings
    white = 2 ** mmc.getImageBitDepth() - 1
    if mmc.getImageHeight() == 1:
        white *= max(1, settings.scans)
    return dataclasses.replace(settings, normalized_max=white)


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
        cameras = list(mmc.getLoadedDevicesOfType(DeviceType.Camera))
        if not cameras:
            raise RuntimeError("No camera is loaded.")

        self.stage = QComboBox()
        self.stage.addItems(stages)
        self.step_um = QDoubleSpinBox()
        self.step_um.setRange(-10_000, 10_000)
        self.step_um.setDecimals(3)
        self.step_um.setSuffix(" µm")
        self.n_steps = QSpinBox()
        self.n_steps.setRange(1, 10_000)
        self.return_to_start = QCheckBox("Move back to the start when done")
        self.camera = QComboBox()
        self.camera.addItems(cameras)
        self.normalized_max = QSpinBox()
        self.normalized_max.setRange(0, 2**31 - 1)
        self.normalized_max.setSpecialValueText("Auto (camera max)")  # shown for 0
        self.normalized_max.setToolTip(
            "Value shown as white in the normalized PNGs. For spectra, the top of "
            "the y axis. Auto: the camera's maximum (times the scans for spectra)."
        )
        self.folder = QLineEdit()
        browse = QPushButton("Browse…")
        self._positions = QLabel()
        self._exposure = QLabel()
        scans = max(1, Settings.instance().accumulation_number)
        self._scans = QLabel(f"{scans}, summed at each step (set in the toolbar)")

        # Pre-fill from the last sweep, or from the defaults at the top of the file.
        s = last or SweepSettings(
            stage=mmc.getFocusDevice(),
            step_um=STEP_UM,
            n_steps=N_STEPS,
            return_to_start=RETURN_TO_START,
            normalized_max=NORMALIZE_MAX,
            folder="",
            camera=mmc.getCameraDevice(),
        )
        if s.stage in stages:
            self.stage.setCurrentText(s.stage)
        self.step_um.setValue(s.step_um)
        self.n_steps.setValue(s.n_steps)
        self.return_to_start.setChecked(s.return_to_start)
        self.camera.setCurrentText(s.camera or mmc.getCameraDevice())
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
        form.addRow("Camera", self.camera)
        form.addRow("Exposure", self._exposure)
        form.addRow("Spectrometer scans", self._scans)
        form.addRow("Normalized PNG white level", self.normalized_max)
        form.addRow("Save in folder", folder_row)
        form.addRow(self._buttons)

        self.stage.currentTextChanged.connect(self._update_positions)
        self.step_um.valueChanged.connect(self._update_positions)
        self.n_steps.valueChanged.connect(self._update_positions)
        self.camera.currentTextChanged.connect(self._update_exposure)
        self.folder.textChanged.connect(self._update_ok_button)
        browse.clicked.connect(self._browse)
        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)
        self._update_positions()
        self._update_exposure()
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
            camera=self.camera.currentText(),
            scans=max(1, Settings.instance().accumulation_number),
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

    def _update_exposure(self, *_: object) -> None:
        """Show the chosen camera's own exposure (each camera keeps its own)."""
        camera = self.camera.currentText()
        try:
            exposure = f"{self._mmc.getExposure(camera):g} ms"
        except Exception:
            exposure = "unknown"
        if camera == self._mmc.getCameraDevice():
            self._exposure.setText(f"{exposure} (set in the toolbar)")
        else:
            self._exposure.setText(
                f"{exposure} (set in the toolbar while {camera} is the active camera)"
            )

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
