from __future__ import annotations

from pathlib import Path

import numpy as np

WAVELENGTH_CALIBRATION_FILE = (
    Path(__file__).parent / "widgets" / "image_preview" / "wvl_cal.csv"
)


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
            f"Could not read wavelength calibration file {file_path}: {exc}"
        ) from exc
    if values.size == 0:
        raise ValueError(f"Wavelength calibration file is empty: {file_path}")
    if not np.all(np.isfinite(values)):
        raise ValueError(
            f"Wavelength calibration file contains non-finite values: {file_path}"
        )
    if n_pixels is None:
        return values
    if values.size < n_pixels:
        raise ValueError(
            f"Wavelength calibration file {file_path} has {values.size} values "
            f"but the spectrometer has {n_pixels} pixels"
        )
    return values[:n_pixels]
