from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pymmcore_plus import CMMCorePlus

WAVELENGTH_CALIBRATION_FILE = (
    Path(__file__).parent / "widgets" / "image_preview" / "wvl_cal.csv"
)


def wavelength_axis(core: CMMCorePlus, n_pixels: int | None = None) -> np.ndarray:
    """Return the wavelength of every pixel of the current camera (nm).

    The CCT11 and the CCS100 store their own calibration. Their `WavelengthCoefficients`
    c0 c1 c2 ... mean that pixel p has the wavelength c0 + c1 p + c2 p^2 + ...
    For any other camera this is `load_wavelength_calibration(n_pixels)`.
    """
    coefficients = _camera_property(core, "WavelengthCoefficients")
    if not coefficients:
        return load_wavelength_calibration(n_pixels)
    return np.polynomial.polynomial.polyval(
        np.arange(core.getImageWidth()), [float(c) for c in coefficients.split()]
    )


def sensitivity_table(core: CMMCorePlus) -> np.ndarray | None:
    """Return the factor that corrects the sensitivity of every pixel, or None.

    Multiply counts by it after the dark level has been subtracted. The table comes from
    the spectrometer: `scripts/save_sensitivity.py` saves it in the `sensitivity_file`.
    It is None if the camera already corrects its spectra (`camera_corrects`).

    Raises
    ------
    ValueError
        If the file cannot be used or does not fit the current camera.
    """
    serial = _camera_property(core, "SerialNumber")
    file_path = sensitivity_file(serial)
    if not serial or not file_path.is_file() or camera_corrects(core):
        return None
    factors = _read_values(file_path, "Sensitivity")
    if factors.size != (n_pixels := core.getImageWidth()):
        raise ValueError(
            f"Sensitivity file {file_path} has {factors.size} values "
            f"but the spectrometer has {n_pixels} pixels"
        )
    return factors


def camera_corrects(core: CMMCorePlus) -> bool:
    """Return whether the camera itself corrects the sensitivity of its pixels."""
    return _camera_property(core, "AmplitudeCorrection") == "On"


def sensitivity_file(serial_number: str) -> Path:
    """Return the file for the sensitivity table of one spectrometer."""
    return WAVELENGTH_CALIBRATION_FILE.with_name(f"sensitivity_{serial_number}.csv")


def _camera_property(core: CMMCorePlus, name: str) -> str:
    """Return a property of the current camera, or "" if it doesn't have it."""
    camera = core.getCameraDevice()
    if camera and core.hasProperty(camera, name):
        return str(core.getProperty(camera, name))
    return ""


def load_wavelength_calibration(
    n_pixels: int | None = None, path: str | Path | None = None
) -> np.ndarray:
    """Read the spectrometer wavelength calibration (nm, one value per pixel).

    Raises
    ------
    FileNotFoundError
        If the calibration file does not exist.
    ValueError
        If the file cannot be parsed, is empty, contains non-finite values, or
        holds fewer values than `n_pixels`.
    """
    file_path = Path(path) if path is not None else WAVELENGTH_CALIBRATION_FILE
    if not file_path.is_file():
        raise FileNotFoundError(f"Wavelength calibration file not found: {file_path}")
    values = _read_values(file_path, "Wavelength calibration")
    if n_pixels is None:
        return values
    if values.size < n_pixels:
        raise ValueError(
            f"Wavelength calibration file {file_path} has {values.size} values "
            f"but the spectrometer has {n_pixels} pixels"
        )
    return values[:n_pixels]


def _read_values(file_path: Path, kind: str) -> np.ndarray:
    """Read a file with one number per pixel. `kind` is its name in messages."""
    try:
        text = file_path.read_text(encoding="utf-8-sig")
        # Vendor exports end with a marker line such as "[EndOfFile]".
        tokens = [
            token.strip()
            for line in text.splitlines()
            if not line.strip().startswith("[")
            for token in line.replace(";", ",").split(",")
        ]
        values = np.array([float(token) for token in tokens if token], dtype=float)
    except Exception as exc:
        raise ValueError(
            f"Could not read {kind.lower()} file {file_path}: {exc}"
        ) from exc
    if values.size == 0:
        raise ValueError(f"{kind} file is empty: {file_path}")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{kind} file contains non-finite values: {file_path}")
    return values
