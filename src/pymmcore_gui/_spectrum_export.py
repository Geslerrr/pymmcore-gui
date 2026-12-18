"""Save spectra (images from a one-row camera, e.g. the CCS100) as PNG plots."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

# Every plot element gets its colour explicitly: the live spectrum preview sets
# matplotlib's global text and tick colours to light grey for its dark background,
# which would be unreadable on these white plots.
_SURFACE = "#ffffff"
_TEXT = "#191919"
_AXES = "#666666"
_LINE = "#257de0"


@dataclass(frozen=True)
class SpectrumAxis:
    """The x values of a spectrum, with their plot label and unit."""

    values: np.ndarray
    label: str  # "Wavelength (nm)" or "Pixel"
    unit: str  # "nm" or "px"


def spectrum_axis(n_pixels: int, wavelengths: np.ndarray | None) -> SpectrumAxis:
    """Use the wavelengths if there is exactly one per pixel, else pixel numbers."""
    if wavelengths is not None and np.asarray(wavelengths).size == n_pixels:
        return SpectrumAxis(np.asarray(wavelengths), "Wavelength (nm)", "nm")
    return SpectrumAxis(np.arange(n_pixels), "Pixel", "px")


def save_spectrum_png(
    path: str | Path,
    axis: SpectrumAxis,
    intensity: np.ndarray,
    *,
    title: str = "",
    y_max: float | None = None,
) -> Path:
    """Save a line plot of one spectrum.

    By default the y axis fits the data. With `y_max`, it runs from 0 to `y_max`
    for every plot instead, so heights compare between plots (higher values are
    cut off). Returns the path written.
    """
    path = Path(path)
    # A bare Figure (no pyplot) is safe to draw outside the main thread.
    figure = Figure(figsize=(8, 4.5), dpi=120, facecolor=_SURFACE)
    FigureCanvasAgg(figure)
    ax = figure.add_subplot(111, facecolor=_SURFACE)
    ax.plot(axis.values, np.asarray(intensity).reshape(-1), color=_LINE, linewidth=1.0)
    if axis.values.size > 1:
        ax.set_xlim(float(axis.values[0]), float(axis.values[-1]))
    if y_max is not None and y_max > 0:
        ax.set_ylim(0, y_max)

    ax.set_xlabel(axis.label, color=_TEXT)
    ax.set_ylabel("Intensity", color=_TEXT)
    if title:
        ax.set_title(title, color=_TEXT, loc="left", fontsize=10)
    ax.tick_params(colors=_AXES, labelcolor=_TEXT)
    ax.yaxis.get_offset_text().set_color(_TEXT)
    for side, spine in ax.spines.items():
        spine.set_color(_AXES)
        spine.set_visible(side in ("left", "bottom"))
    ax.grid(True, color=_AXES, alpha=0.2, linewidth=0.5)

    figure.tight_layout()
    figure.savefig(path, facecolor=_SURFACE)
    return path
