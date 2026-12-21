"""Find the tilt of a sample from PL focus sweeps, to correct it during PL mapping."""

from __future__ import annotations

import logging
import math
from contextlib import suppress
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from pymmcore_gui.widgets.CustomWidgets._pl_exposure import smooth_spectrum

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from pymmcore_plus import CMMCorePlus

logger = logging.getLogger(__name__)

TILT_PATTERNS: dict[str, str] = {
    "corners_center": "4 corners + center",
    "three_corners": "3 corners",
}
"""Name and label of each set of positions at which the focus can be checked."""

MIN_SWEEP_POINTS = 10
MAX_FOCUS_MOVES = 4
# The maximum of a sweep must stand out from the noise by this factor.
_MIN_CONTRAST = 8.0

WINDOW_STEPS = 6
"""Half width of a search window around the expected focus, in sweep steps."""
_WINDOW_WIDTHS = 3.0
"""Half width of a search window in half widths of the focus peak, once known."""
_WINDOW_POINTS_PER_WIDTH = 3.0
"""A window has at least this many positions per half width of the focus peak."""
_MAX_SLIDES = 3
"""How often a sweep goes back below its start or on past its end, to follow the
focus, before the whole range is swept."""
FALL_POSITIONS = 5
"""A sweep stops once the signal has been clearly weaker than its best for this many
positions in a row: the focus is behind it."""
BACK_POSITIONS = 4
"""A peak close to the start of a sweep is traced up again from this many positions
below its best one."""
_MIN_BAND_PIXELS = 8
"""A spectrum needs this many pixels to look for the PL peak in it."""
_BASELINE_PERCENTILE = 10.0
"""The background of a spectrum is this percentile of its pixels."""
COARSE_FACTOR = 2
"""The sweep over the whole piezo range has this many times the sweep step."""
MAX_STEP_UP_UM = 10.0
"""Largest move of the piezo up at once: the stage guard may protect it."""
PROGRESS_EVERY = 5
"""Progress is reported after this many spectra."""
_CENTER_MARGIN = 0.15
"""The tilt is centered in the piezo range if it comes closer to an end than this."""
_CENTER_GAIN = 0.05
"""... and if centering gains at least this part of the range on that side."""

Point = tuple[float, float]


class NoFocusError(ValueError):
    """The PL signal has no clear maximum over the focus sweep."""


class TiltCheckCanceled(Exception):
    """The tilt check was canceled."""


# --------------------------------- helpers ---------------------------------


def check_points(x_axis: np.ndarray, y_axis: np.ndarray, pattern: str) -> list[Point]:
    """Return the positions of a scan at which to check the focus."""
    x0, x1 = float(np.min(x_axis)), float(np.max(x_axis))
    y0, y1 = float(np.min(y_axis)), float(np.max(y_axis))
    if x0 == x1 or y0 == y1:
        raise ValueError("The sample scan area is too small to measure a tilt")
    if pattern == "three_corners":
        return [(x0, y0), (x1, y0), (x0, y1)]
    if pattern == "corners_center":
        center = ((x0 + x1) / 2, (y0 + y1) / 2)
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), center]
    raise ValueError(f"Unknown leveling pattern {pattern!r}")


def piezo_z_range(
    mmc: CMMCorePlus, stage: str, fallback: tuple[float, float]
) -> tuple[float, float, str]:
    """Return the (lowest, highest) position of a piezo Z stage, and their source.

    The limits reported by the device are used if it has any, else `fallback` (from
    the settings).
    """
    low, high = fallback
    source = "Settings"
    if mmc.hasProperty(stage, "Position") and mmc.hasPropertyLimits(stage, "Position"):
        device_low = float(mmc.getPropertyLowerLimit(stage, "Position"))
        device_high = float(mmc.getPropertyUpperLimit(stage, "Position"))
        if device_high > device_low:
            return device_low, device_high, "device limits"
    if not (math.isfinite(low) and math.isfinite(high) and high > low):
        raise ValueError(
            f"The piezo Z range in the settings ({low:g} to {high:g} µm) is empty"
        )
    return low, high, source


def coarse_step(span_um: float, step_um: float) -> float:
    """Return the step of a sweep over the whole piezo range of `span_um`."""
    coarse = min(COARSE_FACTOR * step_um, MAX_STEP_UP_UM)
    # enough positions to tell a maximum from the noise
    coarse = min(coarse, span_um / (MIN_SWEEP_POINTS - 1))
    return max(coarse, step_um)


def _positions(low: float, high: float, step: float) -> np.ndarray:
    """Return evenly spaced positions from `low` to `high`, at most `step` apart."""
    steps = max(1, math.ceil((high - low) / step - 1e-9))
    return np.linspace(low, high, steps + 1)


def _noise(signal: np.ndarray) -> float:
    """Return the standard deviation of the noise of a smooth signal."""
    if signal.size < 3:
        return 0.0
    # Second differences are insensitive to the (smooth) shape of a peak.
    return 1.4826 * float(np.median(np.abs(np.diff(signal, n=2)))) / math.sqrt(6)


def _as_spectrum(spectrum: np.ndarray | float) -> np.ndarray:
    """Return a spectrum as one row: the rows of a camera frame are added up.

    The last axis is the wavelength.  A single number is a spectrum of one pixel.
    """
    values = np.asarray(spectrum, dtype=np.float64)
    if values.ndim == 0:
        return values.reshape(1)
    rows: np.ndarray = values.reshape(-1, values.shape[-1]).sum(axis=0)
    return rows


def signal_band(spectrum: np.ndarray | float) -> tuple[int, int] | None:
    """Return the pixels of the strongest peak of a spectrum: (first, last + 1).

    The band reaches about one full width at half maximum beyond the center of the
    peak on each side.  None if no peak stands out from the noise.
    """
    values = _as_spectrum(spectrum)
    if values.size < _MIN_BAND_PIXELS:
        return None
    # Without hot pixels and cosmic rays.  It starts at pixel 1 of the spectrum.
    smooth = smooth_spectrum(values)
    base = float(np.percentile(smooth, _BASELINE_PERCENTILE))
    top = int(np.argmax(smooth))
    height = float(smooth[top]) - base
    if height <= 0 or height < _MIN_CONTRAST * _noise(values):
        return None
    half = base + height / 2
    first, last = top, top
    while first > 0 and smooth[first - 1] >= half:
        first -= 1
    while last < smooth.size - 1 and smooth[last + 1] >= half:
        last += 1
    pad = (last - first + 2) // 2  # half the full width at half maximum
    return max(0, first + 1 - pad), min(values.size, last + 2 + pad)


def passed_peak(counts: Sequence[float] | np.ndarray) -> bool:
    """Return whether a sweep (going up) has passed a peak of the signal.

    That is so once the signal has risen to its best, and has been clearly weaker
    (by more than half the contrast) for the last `FALL_POSITIONS` positions.  The best
    must stand out from the noise.  It may be too close to the start of the sweep to
    find the focus: then the sweep goes back below it (see `TiltCheck`).
    """
    signal = np.asarray(counts, dtype=np.float64)
    best = int(np.argmax(signal))
    if signal.size - 1 - best < FALL_POSITIONS:
        return False
    contrast = float(signal[best] - signal.min())
    if contrast <= 0 or contrast < _MIN_CONTRAST * _noise(signal):
        return False
    weaker = signal[best] - contrast / 2
    # Without a rise, the signal may just change with time (see `_is_reproducible`).
    rose = float(signal[: best + 1].min()) < weaker
    return rose and bool(np.all(signal[-FALL_POSITIONS:] < weaker))


@dataclass(frozen=True)
class FocusPeak:
    """Maximum of the PL signal over a focus sweep."""

    z_um: float
    counts: float
    contrast: float
    """Highest minus lowest signal."""
    edge: int
    """-1 or 1 if the maximum is at the lowest or highest position, else 0."""


def best_focus(
    z: Sequence[float] | np.ndarray,
    counts: Sequence[float] | np.ndarray,
    *,
    require_contrast: bool = True,
) -> FocusPeak:
    """Find the position of the highest signal in a focus sweep.

    The position is refined between steps by fitting a parabola to the top of the
    peak.  Raise `NoFocusError` if the maximum does not stand out from the noise (or,
    without `require_contrast`, if the signal is the same everywhere).
    """
    z_um = np.asarray(z, dtype=np.float64)
    signal = np.asarray(counts, dtype=np.float64)
    if z_um.size < MIN_SWEEP_POINTS:
        raise ValueError(
            f"A focus sweep needs at least {MIN_SWEEP_POINTS} positions: use a "
            "smaller focus sweep step"
        )
    contrast = float(np.ptp(signal))
    noise = _noise(signal)
    if contrast <= 0 or (require_contrast and contrast < _MIN_CONTRAST * noise):
        raise NoFocusError("No clear maximum of the PL signal: focus by hand first")
    peak = int(np.argmax(signal))
    top = float(signal[peak])
    last = z_um.size - 1
    if peak in (0, last):
        return FocusPeak(float(z_um[peak]), top, contrast, 1 if peak else -1)

    threshold = top - 0.4 * contrast
    first, end = peak, peak
    while first > 0 and signal[first - 1] >= threshold:
        first -= 1
    while end < last and signal[end + 1] >= threshold:
        end += 1
    first, end = min(first, peak - 1), max(end, peak + 1)
    window = slice(first, end + 1)
    a, b, _ = np.polyfit(z_um[window] - z_um[peak], signal[window], 2)
    best = z_um[peak] - b / (2 * a) if a < 0 else z_um[peak]
    best = float(np.clip(best, z_um[first], z_um[end]))
    return FocusPeak(best, top, contrast, 0)


def half_width(
    z: Sequence[float] | np.ndarray, counts: Sequence[float] | np.ndarray
) -> float:
    """Return the half width at half maximum of the highest peak of a sweep.

    It is too small if the sweep does not reach half the maximum on both sides.
    """
    z_um = np.asarray(z, dtype=np.float64)
    signal = np.asarray(counts, dtype=np.float64)
    peak = int(np.argmax(signal))
    threshold = signal[peak] - float(np.ptp(signal)) / 2
    first, end = peak, peak
    while first > 0 and signal[first - 1] >= threshold:
        first -= 1
    while end < signal.size - 1 and signal[end + 1] >= threshold:
        end += 1
    return float(z_um[end] - z_um[first]) / 2


@dataclass(frozen=True)
class TiltPlane:
    """Piezo Z position at which the sample is in focus, for any XY position."""

    x0_um: float
    y0_um: float
    z0_um: float
    slope_x: float
    slope_y: float

    def z(self, x: float, y: float) -> float:
        """Return the piezo Z position that is in focus at (x, y)."""
        return (
            self.z0_um
            + self.slope_x * (x - self.x0_um)
            + self.slope_y * (y - self.y0_um)
        )


def fit_plane(points: Iterable[tuple[float, float, float]]) -> tuple[TiltPlane, float]:
    """Fit a plane to (x, y, z) points. Return it and the largest deviation from it."""
    x, y, z = np.asarray(list(points), dtype=np.float64).T
    x0, y0 = float(x.mean()), float(y.mean())
    matrix = np.column_stack([x - x0, y - y0, np.ones_like(x)])
    (slope_x, slope_y, z0), _, rank, _ = np.linalg.lstsq(matrix, z, rcond=None)
    if rank < 3:
        raise ValueError("At least three positions that are not on a line are needed")
    plane = TiltPlane(x0, y0, float(z0), float(slope_x), float(slope_y))
    error = max(
        abs(plane.z(px, py) - pz)
        for px, py, pz in zip(x.tolist(), y.tolist(), z.tolist(), strict=True)
    )
    return plane, error


# ------------------------------- tilt check --------------------------------


@dataclass(frozen=True)
class TiltResult:
    """Outcome of a tilt check, valid at one position of the Focus Z stage."""

    plane: TiltPlane
    points: tuple[tuple[float, float, float], ...]
    """Sample X and Y, and the piezo Z position in focus there."""
    fit_error_um: float
    drift_um: float
    """Change of the focus at the first point between start and end of the check."""
    height_um: float
    """Height difference over the map."""
    piezo_z_range_um: tuple[float, float]
    focus_z_um: float
    focus_z_moved_um: float
    center_um: Point
    """Sample XY position when the check was started."""
    refocused_um: float | None = None
    """By how much the plane was shifted since, if the sample was refocused."""
    focus_hwhm_um: float | None = None
    """Half width at half maximum of the focus peak, if it was measured."""
    centered_um: float = 0.0
    """By how much moving Focus Z shifted the plane, to center it in the piezo range."""
    not_centered: str = ""
    """Why the plane could not be centered in the piezo range, if it was tried."""
    signal_band_px: tuple[int, int] | None = None
    """Pixels (first, last + 1) of the PL peak whose signal was used; None for all."""
    signal_band_nm: tuple[float, float] | None = None
    """Shortest and longest wavelength of that band, if they are known."""

    def describe(self) -> str:
        """Return a one-line summary for the user."""
        text = f"Height difference {self.height_um:.2f} µm"
        if len(self.points) > 3:
            # three points always lie on a plane
            text += f", fit error {self.fit_error_um:.2f} µm"
        text += f", drift {self.drift_um:+.2f} µm"
        if self.focus_z_moved_um:
            text += f". Focus Z moved by {self.focus_z_moved_um:+.2f} µm"
            if self.centered_um:
                text += " (centered in the piezo range)"
        if self.not_centered:
            text += f". Not centered in the piezo range: {self.not_centered}"
        if self.signal_band_nm is not None:
            shortest, longest = self.signal_band_nm
            text += f". PL band {shortest:.1f} to {longest:.1f} nm"
        elif self.signal_band_px is not None:
            first, end = self.signal_band_px
            text += f". PL band at pixels {first} to {end - 1}"
        else:
            text += ". Whole spectrum used: no clear PL peak where the check started"
        return text

    def metadata(self) -> dict[str, Any]:
        """Return a JSON-serialisable description."""
        return asdict(self)


@dataclass(frozen=True)
class TiltStages:
    """Functions with which a tilt check moves the stages and measures the signal."""

    move_xy: Callable[[float, float], None]
    get_piezo_z: Callable[[], float]
    move_piezo_z: Callable[[float], None]
    get_focus_z: Callable[[], float]
    move_focus_z: Callable[[float], None]
    measure: Callable[[], np.ndarray | float]
    """Return the spectrum (or camera frame) at the current positions.

    A single number is a spectrum of one pixel.
    """


_Sweep = tuple[np.ndarray, np.ndarray, FocusPeak]
"""Positions and signal of a focus search, and the focus found in them."""


class TiltCheck:
    """Measure the best focus at a few positions and fit a plane through them.

    Only the pixels of the PL peak count: the strongest peak of a spectrum taken
    where the user focused, at the start.  Other light (background, laser, other
    emission) could put the maximum somewhere else.

    The focus is looked for near where it is expected: where the piezo is, or where
    the positions measured so far put it.  Only if it is not found there is the whole
    piezo range swept, coarsely, and then the maximum finely.  Every sweep goes up,
    from `BACK_POSITIONS` positions below where the focus is expected, and stops once
    the signal has passed a peak (see `passed_peak`): little is measured where the
    signal is low.  A peak close to the start of a sweep is traced up again from
    `BACK_POSITIONS` below it.

    Where the focus is out of reach, the Focus Z stage is moved by a quarter of the
    piezo range and everything is measured again: the position of that stage is never
    relied upon.  If the tilt is in reach but close to an end of the piezo range,
    Focus Z is moved to put it in the middle, and the focus is found again.  Only the
    piezo corrects the tilt during a map.

    Parameters
    ----------
    stages : TiltStages
        How to move and measure.
    points : Sequence[tuple[float, float]]
        Sample XY positions at which to check the focus.
    corners : Sequence[tuple[float, float]]
        Corners of the map.  The plane must be within reach of the piezo there.
    center : tuple[float, float]
        Sample XY position at which the piezo is focused in the end.
    z_range : tuple[float, float]
        Range of the piezo Z stage.
    sweep_step_um : float
        Step of the focus sweeps.
    focus_sign : int
        1 if the Focus Z stage moves the same way as the piezo, else -1.
    progress : Callable[[int, int], None]
        Called with the number of measured spectra and about how many there will be,
        after every `PROGRESS_EVERY` spectra and at the end.
    canceled : Callable[[], bool]
        Whether to stop.
    wavelengths : Sequence[float] | np.ndarray | None
        Wavelength of each pixel of a spectrum (nm), if known.
    """

    def __init__(
        self,
        stages: TiltStages,
        *,
        points: Sequence[Point],
        corners: Sequence[Point],
        center: Point,
        z_range: tuple[float, float],
        sweep_step_um: float,
        focus_sign: int = 1,
        progress: Callable[[int, int], None] = lambda done, total: None,
        canceled: Callable[[], bool] = lambda: False,
        wavelengths: Sequence[float] | np.ndarray | None = None,
    ) -> None:
        if sweep_step_um <= 0:
            raise ValueError("The focus sweep step must be greater than zero")
        self._stages = stages
        self._points = list(points)
        self._corners = list(corners)
        self._center = center
        self._low, self._high = z_range
        steps = max(1, math.ceil((self._high - self._low) / sweep_step_um - 1e-9))
        if steps + 1 < MIN_SWEEP_POINTS:
            raise ValueError(
                f"The focus sweep step must be smaller: {sweep_step_um:g} µm gives "
                f"only {steps + 1} positions over the piezo Z range"
            )
        self._step = sweep_step_um
        self._coarse = coarse_step(self._high - self._low, sweep_step_um)
        self._hwhm: float | None = None
        self._piezo_at: float | None = None
        self._focus_sign = focus_sign
        self._progress = progress
        self._canceled = canceled
        self._wavelengths = (
            None if wavelengths is None else np.asarray(wavelengths, dtype=np.float64)
        )
        self._band: tuple[int, int] | None = None
        self._done = 0
        self._total = 0

    def run(self) -> TiltResult:
        """Run the check.

        If it fails or is canceled, both Z stages go back to where they were.  The
        sample XY stage is left to the caller.
        """
        piezo_start = self._stages.get_piezo_z()
        self._piezo_at = piezo_start
        focus_start = self._stages.get_focus_z()
        self._focus_target = focus_start
        self._done = 0
        try:
            self._band = self._find_band()
            result = self._run(piezo_start, focus_start)
            self._move_piezo(result.plane.z(*self._center))
        except BaseException as exc:
            if problem := self._restore(piezo_start, focus_start):
                raise RuntimeError(f"{exc} ({problem})") from exc
            raise
        self._report(final=True)
        return result

    def refocus(self, result: TiltResult) -> TiltResult:
        """Find the focus at the center again, and shift an earlier result to it.

        Only the piezo moves.  If the focus is not found (`NoFocusError`) it goes back
        to where it was.
        """
        start = self._stages.get_piezo_z()
        self._piezo_at = start
        self._hwhm = result.focus_hwhm_um
        # the same light as when the tilt was checked
        self._band = result.signal_band_px
        self._done = 0
        self._expect(1)
        expected = result.plane.z(*self._center)
        try:
            peak = self._check_point(self._center, expected=expected)
            if peak.edge:
                raise NoFocusError("The focus is out of reach of the piezo Z")
            self._move_piezo(peak.z_um)
        except BaseException:
            self._move_piezo(start)
            raise
        self._report(final=True)
        shift = peak.z_um - expected
        return replace(
            result,
            plane=replace(result.plane, z0_um=result.plane.z0_um + shift),
            refocused_um=(result.refocused_um or 0.0) + shift,
            focus_hwhm_um=self._hwhm,
        )

    def _find_band(self) -> tuple[int, int] | None:
        """Return the pixels of the PL peak, where the user focused (nothing moves).

        None if the spectrum shows no clear peak: then all pixels are used.
        """
        if self._canceled():
            raise TiltCheckCanceled
        spectrum = self._stages.measure()
        self._done += 1
        self._report()
        band = signal_band(spectrum)
        if band is None:
            logger.info("No clear PL peak in the spectrum: the whole of it is used")
        return band

    def _band_nm(self) -> tuple[float, float] | None:
        """Return the shortest and longest wavelength of the PL band, if known."""
        if self._band is None or self._wavelengths is None:
            return None
        first, end = self._band
        if end > self._wavelengths.size:
            return None
        ends = float(self._wavelengths[first]), float(self._wavelengths[end - 1])
        return min(ends), max(ends)

    def _signal(self, spectrum: np.ndarray | float) -> float:
        """Return the signal of a spectrum: the counts in the PL band."""
        values = _as_spectrum(spectrum)
        if self._band is None:
            return float(values.sum())
        first, end = self._band
        if end > values.size:
            raise ValueError(
                f"The spectrum has only {values.size} pixels, but the PL peak was at "
                f"pixels {first} to {end - 1}. Check the tilt again"
            )
        return float(values[first:end].sum())

    def _restore(self, piezo_start: float, focus_start: float) -> str:
        """Move the Z stages back. Return what could not be moved."""
        problems: list[str] = []
        # Focus first: it is the one that may be close to the sample.
        if self._focus_target != focus_start:
            try:
                self._stages.move_focus_z(focus_start)
            except Exception as exc:
                logger.exception("Could not move Focus Z back")
                problems.append(f"Focus Z could not be moved back: {exc}")
        try:
            self._move_piezo(piezo_start)
        except Exception as exc:
            logger.exception("Could not move Piezo Z back")
            problems.append(f"Piezo Z could not be moved back: {exc}")
        return "; ".join(problems)

    def _run(self, piezo_start: float, focus_start: float) -> TiltResult:
        span = self._high - self._low
        points = self._points
        direction = 0  # of the last Focus Z move, in terms of piezo Z
        moves = 0
        before: FocusPeak | None = None  # at points[0], before that move
        # The user has probably focused there.
        expected = piezo_start
        while True:
            peaks = self._check_all(points, before, direction, expected)
            out_of_reach = peaks[-1].edge
            if not out_of_reach:
                measured = tuple(
                    (x, y, peak.z_um)
                    for (x, y), peak in zip(points, peaks, strict=True)
                )
                plane, error = fit_plane(measured)
                height, out_of_reach = self._check_reach(plane)
                if not out_of_reach:
                    self._expect(1)
                    again = self._check_point(
                        points[0], confirm=False, expected=peaks[0].z_um
                    )
                    result = TiltResult(
                        plane=plane,
                        points=measured,
                        fit_error_um=error,
                        drift_um=again.z_um - peaks[0].z_um,
                        height_um=height,
                        piezo_z_range_um=(self._low, self._high),
                        focus_z_um=self._stages.get_focus_z(),
                        focus_z_moved_um=self._focus_target - focus_start,
                        center_um=self._center,
                        focus_hwhm_um=self._hwhm,
                        signal_band_px=self._band,
                        signal_band_nm=self._band_nm(),
                    )
                    return self._centered(result, focus_start)
            if direction and out_of_reach != direction:
                raise ValueError(
                    "The sample is tilted too much for the piezo Z range of "
                    f"{span:g} µm. Use a smaller scan area"
                )
            if moves == MAX_FOCUS_MOVES:
                raise ValueError(
                    "The focus is still out of reach of the piezo Z after moving Focus "
                    f"Z by {span:g} µm in total. Focus by hand first"
                )
            # Measure the point that is out of reach first next time, to see early
            # whether the move was in the right direction.
            first = len(peaks) - 1 if peaks[-1].edge else 0
            before = peaks[first]
            points = points[first:] + points[:first]
            direction = out_of_reach
            moves += 1
            self._focus_target += direction * self._focus_sign * span / 4
            self._stages.move_focus_z(self._focus_target)
            expected = before.z_um - direction * span / 4

    def _check_all(
        self,
        points: Sequence[Point],
        before: FocusPeak | None,
        direction: int,
        expected: float,
    ) -> list[FocusPeak]:
        """Find the focus at each point, up to the first one that is out of reach.

        `expected` is where the focus is expected at the first point.
        """
        peaks: list[FocusPeak] = []
        measured: list[tuple[float, float, float]] = []
        for index, point in enumerate(points):
            # the points left, and the drift
            self._expect(len(points) - index + 1)
            if measured:
                expected = self._predict(point, measured)
            peak = self._check_point(point, before, expected=expected)
            if before is not None:
                distance = (self._high - self._low) / 4
                self._check_direction(before, peak, direction, distance)
            before = None  # it is for the first point only
            peaks.append(peak)
            if peak.edge:
                break
            measured.append((*point, peak.z_um))
        return peaks

    @staticmethod
    def _predict(point: Point, measured: Sequence[tuple[float, float, float]]) -> float:
        """Return where the focus is expected at a point, from those measured."""
        if len(measured) >= 3:
            with suppress(ValueError):  # on a line
                return fit_plane(measured)[0].z(*point)
        x, y = point
        nearest = min(measured, key=lambda m: (m[0] - x) ** 2 + (m[1] - y) ** 2)
        return nearest[2]

    def _check_reach(self, plane: TiltPlane) -> tuple[float, int]:
        """Return the height difference over the map and where it is out of reach.

        The latter is 1 (too high for the piezo), -1 (too low) or 0.
        """
        heights = [plane.z(x, y) for x, y in self._corners]
        height = max(heights) - min(heights)
        span = self._high - self._low
        if height > span:
            raise ValueError(
                f"The sample height changes by {height:.1f} µm over the map, more than "
                f"the piezo Z range of {span:g} µm. Use a smaller scan area"
            )
        if max(heights) > self._high:
            return height, 1
        return height, -1 if min(heights) < self._low else 0

    def _centered(self, result: TiltResult, focus_start: float) -> TiltResult:
        """Move Focus Z to put the tilt in the middle of the piezo range, if needed.

        That is done if the tilt comes close to an end of the piezo range, to leave
        room for drift.  The plane is shifted to the focus found at the center after
        the move.  If moving Focus Z does not work, it goes back where it was and the
        plane is shifted to the focus found there again.
        """
        low, high = self._low, self._high
        span = high - low
        heights = [result.plane.z(x, y) for x, y in self._corners]
        lowest, highest = min(heights), max(heights)
        shift = (low + high) / 2 - (lowest + highest) / 2
        if (
            min(lowest - low, high - highest) >= _CENTER_MARGIN * span
            or abs(shift) < _CENTER_GAIN * span
        ):
            return result
        at_center = result.plane.z(*self._center)
        previous = self._focus_target
        problem = ""
        try:
            self._expect(1)
            self._focus_target = previous - shift * self._focus_sign
            self._stages.move_focus_z(self._focus_target)
            peak = self._check_point(self._center, expected=at_center + shift)
        except TiltCheckCanceled:
            raise
        except Exception as exc:
            logger.warning("Could not center the tilt in the piezo range: %s", exc)
            problem = str(exc)
        else:
            moved = peak.z_um - at_center
            if not peak.edge and moved * shift > 0 and abs(moved) >= abs(shift) / 2:
                return replace(
                    result,
                    plane=replace(result.plane, z0_um=result.plane.z0_um + moved),
                    focus_z_um=self._stages.get_focus_z(),
                    focus_z_moved_um=self._focus_target - focus_start,
                    focus_hwhm_um=self._hwhm,
                    centered_um=moved,
                )
            problem = (
                f"moving Focus Z by {self._focus_target - previous:+.2f} µm moved "
                f"the focus by {moved:+.2f} µm instead of {shift:+.2f} µm"
            )
        # back to where the tilt was measured
        self._focus_target = previous
        self._stages.move_focus_z(previous)
        self._expect(1)
        peak = self._check_point(self._center, expected=at_center)
        if peak.edge:
            raise NoFocusError(
                "The focus is out of reach of the piezo Z after moving Focus Z back"
            )
        moved = peak.z_um - at_center
        return replace(
            result,
            plane=replace(result.plane, z0_um=result.plane.z0_um + moved),
            focus_z_um=self._stages.get_focus_z(),
            focus_hwhm_um=self._hwhm,
            not_centered=problem,
        )

    def _check_point(
        self,
        point: Point,
        before: FocusPeak | None = None,
        *,
        confirm: bool = True,
        expected: float | None = None,
    ) -> FocusPeak:
        """Find the focus at a position, best near `expected`.

        `before` is the focus there before Focus Z was moved, if it just was.
        """
        if self._canceled():
            raise TiltCheckCanceled
        self._stages.move_xy(*point)
        where = f"at X {point[0]:.2f}, Y {point[1]:.2f} µm"
        # A single outlier (e.g. a cosmic ray) is no reason to give up.
        for _ in range(2):
            try:
                z, counts, peak = self._find_focus(expected)
            except NoFocusError as exc:
                if before is not None:
                    raise _wrong_direction() from exc
                raise NoFocusError(f"{exc} ({where})") from exc
            if not confirm or self._is_reproducible(z, counts):
                return peak
            expected = peak.z_um
        raise ValueError(
            f"The PL signal changes by itself ({where}), so the focus can't be "
            "found. Is the excitation stable?"
        )

    def _find_focus(self, expected: float | None) -> _Sweep:
        """Look for the focus near `expected`, or else over the whole piezo range."""
        if expected is not None:
            half = self._half_window()
            found = self._search_window(expected, half, below=self._below(half))
            if found is not None:
                return found
        return self._search_range()

    def _half_window(self) -> float:
        """Return the half width of a window in which to look for the focus."""
        return max(WINDOW_STEPS * self._step, _WINDOW_WIDTHS * (self._hwhm or 0.0))

    def _below(self, half: float) -> float:
        """Return how far below the expected focus a window starts.

        `BACK_POSITIONS` positions: the signal is low further below, and a focus that
        is lower is traced up again from below it.
        """
        return min(half, BACK_POSITIONS * self._window_step(2 * half))

    def _window_step(self, width: float) -> float:
        """Return the step of a sweep over a window of `width`."""
        step = max(self._step, (self._hwhm or 0.0) / _WINDOW_POINTS_PER_WIDTH)
        return min(step, MAX_STEP_UP_UM, width / (MIN_SWEEP_POINTS - 1))

    def _search_window(
        self,
        center: float,
        half: float,
        *,
        below: float | None = None,
        require_contrast: bool = True,
    ) -> _Sweep | None:
        """Find the focus in a window around `center`. None if it is not there.

        The window reaches `half` above `center`, and `below` (else `half`) below it.
        The sweep stops once it has passed the focus.  If its best position is close
        to its start, the focus may be below: the sweep goes back below it and traces
        the peak up again.  If the maximum is at the top, the sweep goes on up.  That is
        done a few times.  A maximum at an end of the piezo range is returned: the
        focus is out of reach then.
        """
        low, high = self._low, self._high
        below = half if below is None else below
        width = min(below + half, high - low)
        start = min(max(center - below, low), high - width)
        z = _positions(start, start + width, self._window_step(width))
        spacing = float(z[1] - z[0])
        count = z.size - 1
        counts = self._sweep(z)
        z = z[: counts.size]
        for move in range(_MAX_SLIDES + 1):
            best = int(np.argmax(counts))
            # Too few positions to find the focus if the sweep passed a peak close to
            # its start.  That peak stands out from the noise (see `passed_peak`).
            short = counts.size < MIN_SWEEP_POINTS
            peak: FocusPeak | None = None
            if not short:
                try:
                    peak = best_focus(z, counts, require_contrast=require_contrast)
                except NoFocusError:
                    return None
            back = best < BACK_POSITIONS and (short or z[0] > low + 1e-9)
            on = peak is not None and peak.edge > 0 and z[-1] < high - 1e-9
            if peak is not None and not (back or on):
                if peak.edge == 0:
                    self._hwhm = half_width(z, counts)
                return z, counts, peak
            if move == _MAX_SLIDES:
                break
            if back:
                if best == 0:  # the signal only fell: the focus may be far below
                    first = z[0] - count * spacing
                else:
                    first = z[best] - BACK_POSITIONS * spacing
                first = max(float(first), low)
                # One sweep up through the whole peak again, rather than a piece
                # below it, so that a signal that changes with time leaves no seam.
                # Enough positions to find the focus in, even at the end of the range.
                top = max(float(z[-1]), first + (MIN_SWEEP_POINTS - 1) * spacing)
                z = _positions(first, min(top, high), spacing)
                counts = self._sweep(z, at_least=MIN_SWEEP_POINTS)
                z = z[: counts.size]
            else:
                more = z[-1] + spacing * np.arange(1, count + 1)
                if more[-1] > high - 1e-9:  # up to the end of the range
                    more = np.append(more[more < high - 1e-9], high)
                found = self._sweep(more, counts)
                z = np.concatenate([z, more[: found.size]])
                counts = np.concatenate([counts, found])
        return None

    def _search_range(self) -> _Sweep:
        """Find the focus over the whole piezo range: coarsely, then finely."""
        z = _positions(self._low, self._high, self._coarse)
        counts = self._sweep(z)
        z = z[: counts.size]
        peak: FocusPeak | None = None
        if counts.size < MIN_SWEEP_POINTS:
            # It stopped early, just past a clear maximum.
            center = float(z[int(np.argmax(counts))])
        else:
            peak = best_focus(z, counts)
            if peak.edge:
                return z, counts, peak
            center = peak.z_um
        # No need to see the maximum coarsely again.  Trace it finely, from
        # BACK_POSITIONS below where it may be.
        half = max(
            BACK_POSITIONS * self._step + self._coarse,
            half_width(z, counts) + self._coarse,
        )
        found = self._search_window(center, half, require_contrast=False)
        if found is not None:
            return found
        if peak is None:
            raise NoFocusError("No clear maximum of the PL signal: focus by hand first")
        return z, counts, peak

    def _sweep(
        self, z: np.ndarray, before: np.ndarray | None = None, *, at_least: int = 0
    ) -> np.ndarray:
        """Return the signal at each position, measured in that order (up).

        The sweep stops once the signal, measured just after `before`, has passed a
        peak (see `passed_peak`), and it has `at_least` positions: the positions left
        are not measured, and fewer values are returned.
        """
        earlier = [] if before is None else [float(value) for value in before]
        counts: list[float] = []
        for position in z:
            counts.append(self._measure(float(position)))
            done = earlier + counts
            if len(done) >= at_least and passed_peak(done):
                break
        return np.array(counts)

    def _measure(self, z: float) -> float:
        """Return the signal at a piezo position."""
        if self._canceled():
            raise TiltCheckCanceled
        self._move_piezo(z)
        counts = self._signal(self._stages.measure())
        self._done += 1
        self._report()
        return counts

    def _move_piezo(self, z: float) -> None:
        """Move the piezo, up in steps of at most `MAX_STEP_UP_UM`."""
        here = self._piezo_at
        while here is not None and z - here > MAX_STEP_UP_UM + 1e-9:
            here += MAX_STEP_UP_UM
            self._stages.move_piezo_z(here)
            self._piezo_at = here
        self._stages.move_piezo_z(z)
        self._piezo_at = z

    def _search_size(self) -> int:
        """Return about how many spectra it takes to find the focus near its place."""
        half = self._half_window()
        width = min(self._below(half) + half, self._high - self._low)
        positions = math.ceil(width / self._window_step(width) - 1e-9) + 1
        return positions + 2  # to confirm it

    def _expect(self, searches: int) -> None:
        """Say that the focus is to be found `searches` times more."""
        self._total = self._done + searches * self._search_size()

    def _report(self, *, final: bool = False) -> None:
        """Report the progress every `PROGRESS_EVERY` spectra, and at the end."""
        if final:
            self._total = self._done
        elif self._done % PROGRESS_EVERY:
            return
        total = max(self._total, self._done)
        self._progress(self._done, total)

    def _is_reproducible(self, z: np.ndarray, counts: np.ndarray) -> bool:
        """Return whether the signal of a sweep depends on the focus, not on time.

        Otherwise a signal that drifts looks as if the focus was out of reach, and
        Focus Z would be moved for no reason.  So measure the highest and the lowest
        signal again, in the opposite order of the sweep: what depends on time then
        changes the other way.
        """
        low, high = int(np.argmin(counts)), int(np.argmax(counts))
        again = {
            index: self._measure(float(z[index]))
            for index in sorted((low, high), reverse=True)
        }
        return bool(again[high] - again[low] >= 0.5 * (counts[high] - counts[low]))

    @staticmethod
    def _check_direction(
        before: FocusPeak, after: FocusPeak, direction: int, distance: float
    ) -> None:
        """Raise ValueError if moving Focus Z did not bring the focus closer."""
        if before.edge == 0:
            # The focus was in reach here: it must now be at another piezo position.
            closer = (before.z_um - after.z_um) * direction > 0.1 * distance
        else:
            margin = 0.1 * before.contrast
            # As long as the focus is out of reach, the signal must get stronger.
            if after.edge != before.edge:
                margin = -margin
            closer = after.counts > before.counts + margin
        if not closer:
            raise _wrong_direction()


def _wrong_direction() -> ValueError:
    return ValueError(
        "Moving Focus Z did not bring the sample closer to focus, so it was moved "
        "back. Focus by hand first, or check the Focus Z stage and the FocusDirection "
        "lines of both Z stages in the config file"
    )
