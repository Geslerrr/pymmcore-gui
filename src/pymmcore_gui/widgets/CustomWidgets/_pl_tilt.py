"""Find the tilt of a sample from PL focus sweeps, to correct it during PL mapping."""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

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


@dataclass(frozen=True)
class FocusPeak:
    """Maximum of the PL signal over a focus sweep."""

    z_um: float
    counts: float
    contrast: float
    """Highest minus lowest signal."""
    edge: int
    """-1 or 1 if the maximum is at the lowest or highest position, else 0."""


def best_focus(z: Sequence[float], counts: Sequence[float]) -> FocusPeak:
    """Find the position of the highest signal in a focus sweep.

    The position is refined between steps by fitting a parabola to the top of the
    peak.  Raise `NoFocusError` if the maximum does not stand out from the noise.
    """
    z_um = np.asarray(z, dtype=np.float64)
    signal = np.asarray(counts, dtype=np.float64)
    if z_um.size < MIN_SWEEP_POINTS:
        raise ValueError(
            f"A focus sweep needs at least {MIN_SWEEP_POINTS} positions: use a "
            "smaller focus sweep step"
        )
    contrast = float(np.ptp(signal))
    # Second differences are insensitive to the (smooth) shape of the peak.
    noise = 1.4826 * float(np.median(np.abs(np.diff(signal, n=2)))) / math.sqrt(6)
    if contrast <= 0 or contrast < _MIN_CONTRAST * noise:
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

    def describe(self) -> str:
        """Return a one-line summary for the user."""
        text = f"Height difference {self.height_um:.2f} µm"
        if len(self.points) > 3:
            # three points always lie on a plane
            text += f", fit error {self.fit_error_um:.2f} µm"
        text += f", drift {self.drift_um:+.2f} µm"
        if self.focus_z_moved_um:
            text += f". Focus Z moved by {self.focus_z_moved_um:+.2f} µm"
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
    measure: Callable[[], float]


class TiltCheck:
    """Measure the best focus at a few positions and fit a plane through them.

    The focus is found by sweeping the piezo Z.  Where it is out of reach, the Focus
    Z stage is moved by a quarter of the piezo range and everything is measured
    again: the position of that stage is never relied upon.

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
        Called with the number of measured spectra and their expected total.
    canceled : Callable[[], bool]
        Whether to stop.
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
        self._sweep = [
            min(self._low + index * sweep_step_um, self._high)
            for index in range(steps + 1)
        ]
        self._focus_sign = focus_sign
        self._progress = progress
        self._canceled = canceled
        self._done = 0
        self._total = 0

    def run(self) -> TiltResult:
        """Run the check.

        If it fails or is canceled, both Z stages go back to where they were.  The
        sample XY stage is left to the caller.
        """
        piezo_start = self._stages.get_piezo_z()
        focus_start = self._stages.get_focus_z()
        self._focus_target = focus_start
        try:
            result = self._run(focus_start)
            self._stages.move_piezo_z(result.plane.z(*self._center))
        except BaseException as exc:
            if problem := self._restore(piezo_start, focus_start):
                raise RuntimeError(f"{exc} ({problem})") from exc
            raise
        return result

    def refocus(self, result: TiltResult) -> TiltResult:
        """Find the focus at the center again, and shift an earlier result to it.

        Only the piezo moves.  If the focus is not found (`NoFocusError`) it goes back
        to where it was.
        """
        start = self._stages.get_piezo_z()
        self._done = 0
        self._total = len(self._sweep) + 2
        try:
            peak = self._check_point(self._center)
            if peak.edge:
                raise NoFocusError("The focus is out of reach of the piezo Z")
            self._stages.move_piezo_z(peak.z_um)
        except BaseException:
            self._stages.move_piezo_z(start)
            raise
        shift = peak.z_um - result.plane.z(*self._center)
        return replace(
            result,
            plane=replace(result.plane, z0_um=result.plane.z0_um + shift),
            refocused_um=(result.refocused_um or 0.0) + shift,
        )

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
            self._stages.move_piezo_z(piezo_start)
        except Exception as exc:
            logger.exception("Could not move Piezo Z back")
            problems.append(f"Piezo Z could not be moved back: {exc}")
        return "; ".join(problems)

    def _run(self, focus_start: float) -> TiltResult:
        span = self._high - self._low
        points = self._points
        direction = 0  # of the last Focus Z move, in terms of piezo Z
        moves = 0
        before: FocusPeak | None = None  # at points[0], before that move
        while True:
            peaks = self._check_all(points, before, direction)
            out_of_reach = peaks[-1].edge
            if not out_of_reach:
                measured = tuple(
                    (x, y, peak.z_um)
                    for (x, y), peak in zip(points, peaks, strict=True)
                )
                plane, error = fit_plane(measured)
                height, out_of_reach = self._check_reach(plane)
                if not out_of_reach:
                    again = self._check_point(points[0], confirm=False)
                    return TiltResult(
                        plane=plane,
                        points=measured,
                        fit_error_um=error,
                        drift_um=again.z_um - peaks[0].z_um,
                        height_um=height,
                        piezo_z_range_um=(self._low, self._high),
                        focus_z_um=self._stages.get_focus_z(),
                        focus_z_moved_um=self._focus_target - focus_start,
                        center_um=self._center,
                    )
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

    def _check_all(
        self, points: Sequence[Point], before: FocusPeak | None, direction: int
    ) -> list[FocusPeak]:
        """Find the focus at each point, up to the first one that is out of reach."""
        self._done = 0
        # one sweep per point and one for the drift, and 2 spectra to confirm each
        self._total = (len(points) + 1) * len(self._sweep) + 2 * len(points)
        peaks: list[FocusPeak] = []
        for point in points:
            peak = self._check_point(point, before)
            if before is not None:
                distance = (self._high - self._low) / 4
                self._check_direction(before, peak, direction, distance)
            before = None  # it is for the first point only
            peaks.append(peak)
            if peak.edge:
                break
        return peaks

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

    def _check_point(
        self, point: Point, before: FocusPeak | None = None, *, confirm: bool = True
    ) -> FocusPeak:
        """Find the focus at a position.

        `before` is the focus there before Focus Z was moved, if it just was.
        """
        if self._canceled():
            raise TiltCheckCanceled
        self._stages.move_xy(*point)
        where = f"at X {point[0]:.2f}, Y {point[1]:.2f} µm"
        # A single outlier (e.g. a cosmic ray) is no reason to give up.
        for _ in range(2):
            counts = [self._measure(z) for z in self._sweep]
            try:
                peak = best_focus(self._sweep, counts)
            except NoFocusError as exc:
                if before is not None:
                    raise _wrong_direction() from exc
                raise NoFocusError(f"{exc} ({where})") from exc
            if not confirm or self._is_reproducible(counts):
                return peak
        raise ValueError(
            f"The PL signal changes by itself ({where}), so the focus can't be "
            "found. Is the excitation stable?"
        )

    def _measure(self, z: float) -> float:
        """Return the signal at a piezo position."""
        if self._canceled():
            raise TiltCheckCanceled
        self._stages.move_piezo_z(z)
        counts = self._stages.measure()
        self._done += 1
        self._progress(min(self._done, self._total), self._total)
        return counts

    def _is_reproducible(self, counts: list[float]) -> bool:
        """Return whether the signal of a sweep depends on the focus, not on time.

        Otherwise a signal that drifts looks as if the focus was out of reach, and
        Focus Z would be moved for no reason.  So measure the highest and the lowest
        signal again, in the opposite order of the sweep: what depends on time then
        changes the other way.
        """
        low, high = int(np.argmin(counts)), int(np.argmax(counts))
        again = {
            index: self._measure(self._sweep[index])
            for index in sorted((low, high), reverse=True)
        }
        return again[high] - again[low] >= 0.5 * (counts[high] - counts[low])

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
