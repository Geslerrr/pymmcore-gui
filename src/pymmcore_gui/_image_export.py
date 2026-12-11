"""Save camera images as a raw TIFF (for analysis) plus a PNG (for viewing)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

_IMAGE_SUFFIXES = {".tif", ".tiff", ".png"}


def save_tif_and_png(image: np.ndarray, path: str | Path) -> tuple[Path, Path]:
    """Save `image` as `<path>.tif` (raw values) and `<path>.png` (8-bit, stretched).

    A .tif, .tiff or .png extension on `path` is dropped first, so "frame",
    "frame.tif" and "frame.png" all give frame.tif + frame.png. Other dots in the
    name are kept ("z_1.5um" gives z_1.5um.tif). Returns the two paths written.
    """
    return save_tif(image, path), save_png(image, path)


def save_tif(image: np.ndarray, path: str | Path) -> Path:
    """Save `<path>.tif` with the raw values and original bit depth, for analysis."""
    tif_path = _with_ending(path, ".tif")
    tifffile.imwrite(tif_path, np.asarray(image))
    return tif_path


def save_png(image: np.ndarray, path: str | Path) -> Path:
    """Save `<path>.png`, stretched so the darkest pixel is black, brightest white."""
    png_path = _with_ending(path, ".png")
    Image.fromarray(to_8bit_for_viewing(image)).save(png_path)
    return png_path


def save_normalized_png(image: np.ndarray, path: str | Path, max_value: float) -> Path:
    """Save `<path>_normalized.png`, mapping 0..`max_value` to black..white.

    Unlike the stretched PNG, every image gets the same scale, so brightness can be
    compared between images (at the same exposure). Returns the path written.
    """
    png_path = _with_ending(path, "_normalized.png")
    view = to_8bit_for_viewing(image, value_range=(0, max_value))
    Image.fromarray(view).save(png_path)
    return png_path


def to_8bit_for_viewing(
    image: np.ndarray, value_range: tuple[float, float] | None = None
) -> np.ndarray:
    """Scale the image to 0-255 (black to white) for viewing.

    By default it is stretched so its darkest pixel is black and its brightest is
    white (8-bit images are returned unchanged). Raw camera data rarely fills its
    data type (a 12-bit camera tops out at 4095 of 65535), so most viewers show an
    unstretched 16-bit image almost black.

    With `value_range=(low, high)`, `low` is black and `high` is white for every
    image instead, and values outside the range are clipped.
    """
    image = np.asarray(image)
    if value_range is None:
        if image.dtype == np.uint8:
            return image
        lo, hi = float(image.min()), float(image.max())
    else:
        lo, hi = float(value_range[0]), float(value_range[1])
    if hi <= lo:
        return np.zeros(image.shape, dtype=np.uint8)
    scaled: np.ndarray = (image.astype(np.float32) - lo) / (hi - lo) * 255
    scaled = np.clip(scaled, 0, 255)
    return scaled.astype(np.uint8)


def _with_ending(path: str | Path, ending: str) -> Path:
    """Replace a .tif, .tiff or .png extension with `ending`, keeping other dots."""
    path = Path(path)
    if path.suffix.lower() in _IMAGE_SUFFIXES:
        path = path.with_suffix("")
    return path.with_name(f"{path.name}{ending}")
