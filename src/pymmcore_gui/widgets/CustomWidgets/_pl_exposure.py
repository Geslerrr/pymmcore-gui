"""Find the integration time with which a PL spectrum fills the spectrometer."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

Point = tuple[float, float]

# How much the peak may differ from the target level, as a fraction of it.  This grows
# by the same amount after every 10 spectra, in case the signal is not stable.
TOLERANCE = 0.1

# Added to it for the second spectrum, which must confirm the first one.
CONFIRM_TOLERANCE = 0.1

# Factor by which the integration time goes down after a saturated spectrum, and at
# most goes up in one step.
STEP_DOWN = 5.0
STEP_UP = 10.0

# Give up after this many spectra.  About 5 are needed normally.
MAX_SPECTRA = 30

# A position is brighter than another one if its peak is higher by this factor.
BRIGHTER = 1.05


class TooBrightError(ValueError):
    """The spectrum is saturated even with the shortest integration time."""


class ExposureSearchCanceled(Exception):
    """The search was canceled."""


@dataclass(frozen=True)
class SpectrumLevel:
    """Height of the strongest peak of a single scan."""

    level: float
    """As a fraction of the full scale of the spectrometer. 1 means saturated."""
    seconds: float = 0.0
    """How long it took to record the scan."""

    @property
    def saturated(self) -> bool:
        return self.level >= 1


@dataclass(frozen=True)
class FoundExposure:
    """Integration time to use at one excitation power."""

    exposure_ms: float
    level: float
    """Height of the strongest peak with that time (see `SpectrumLevel`)."""
    seconds_per_scan: float = 0.0
    """Measured duration of one scan, which may be longer than the integration time."""
    power: float | None = None


def smooth_spectrum(values: np.ndarray) -> np.ndarray:
    """Return the 3-pixel median of a spectrum, without its first and last pixel.

    A single hot pixel or cosmic ray is gone from it.  A spectrum of fewer than 3
    pixels is returned as it is.
    """
    values = np.asarray(values, dtype=np.float64).ravel()
    if values.size < 3:
        return values
    a, b, c = values[:-2], values[1:-1], values[2:]
    return np.maximum(np.minimum(a, b), np.minimum(np.maximum(a, b), c))


def peak_level(spectrum: np.ndarray, full_scale: float) -> float:
    """Return the height of the strongest peak as a fraction of the full scale.

    The spectrum is smoothed with a 3-pixel median, so a single hot pixel or cosmic
    ray does not count.  The result is 1 or more if the spectrum is saturated.
    """
    return float(smooth_spectrum(spectrum).max()) / full_scale


def format_power(power: float) -> str:
    """Return an excitation power with its unit (that of Coherent lasers)."""
    return f"{power:g} mW"


def round_exposure(exposure_ms: float) -> float:
    """Round an integration time to 3 digits, to keep it readable."""
    if exposure_ms <= 0:
        return exposure_ms
    return round(exposure_ms, 2 - math.floor(math.log10(exposure_ms)))


def parse_powers(text: str) -> list[float]:
    """Return the excitation powers in a text, from the lowest to the highest.

    Powers are separated by spaces, commas or semicolons.  Both 0.5 and 0,5 are
    understood.  Raise ValueError if something is not a power.
    """
    powers: set[float] = set()
    for word in re.split(r"[;\s]+", text):
        word = word.strip(",")
        if not word:
            continue
        # a single comma between digits is a decimal mark
        parts = (
            [word.replace(",", ".")]
            if re.fullmatch(r"\d*,\d+", word)
            else word.split(",")
        )
        for part in parts:
            try:
                power = float(part)
            except ValueError:
                raise ValueError(f"{part!r} is not an excitation power") from None
            if not math.isfinite(power) or power <= 0:
                raise ValueError("Excitation powers must be greater than zero")
            powers.add(power)
    return sorted(powers)


def measuring_points(x_axis: np.ndarray, y_axis: np.ndarray) -> list[Point]:
    """Return the center, corners and edges of a scan area, starting at the center."""
    x0, x1 = float(np.min(x_axis)), float(np.max(x_axis))
    y0, y1 = float(np.min(y_axis)), float(np.max(y_axis))
    x, y = (x0 + x1) / 2, (y0 + y1) / 2
    around = [
        (x0, y),
        (x0, y0),
        (x, y0),
        (x1, y0),
        (x1, y),
        (x1, y1),
        (x, y1),
        (x0, y1),
    ]
    return list(dict.fromkeys([(x, y), *around]))


def find_exposure(
    measure: Callable[[float], SpectrumLevel],
    *,
    start_ms: float,
    limits_ms: tuple[float, float],
    target: float,
) -> FoundExposure:
    """Find the integration time with which the strongest peak is at `target`.

    Parameters
    ----------
    measure : Callable[[float], SpectrumLevel]
        Records one scan with an integration time in milliseconds.
    start_ms : float
        Integration time to start with.
    limits_ms : tuple[float, float]
        Shortest and longest integration time.  If the signal is too weak, the
        longest one is returned, with the level that it reaches.
    target : float
        Wanted height of the peak, as a fraction of the full scale.
    """
    low, high = limits_ms
    exposure = round_exposure(float(np.clip(start_ms, low, high)))
    exposure = float(np.clip(exposure, low, high))
    # shortest integration time that saturated: the result must be shorter
    ceiling = math.inf
    confirmed = False  # whether the last spectrum was already good
    for number in range(MAX_SPECTRA):
        found = measure(exposure)
        if found.saturated:
            if exposure <= low:
                raise TooBrightError(
                    "The signal is too strong even with the shortest integration "
                    f"time ({low:g} ms). Use less power"
                )
            ceiling = min(ceiling, exposure)
            confirmed = False
            exposure = max(low, round_exposure(exposure / STEP_DOWN))
            continue
        if found.level * ceiling / exposure < 0.9:
            # The signal is too weak to have saturated that spectrum: it was a cosmic
            # ray.
            ceiling = math.inf

        difference = abs(found.level / target - 1)
        tolerance = TOLERANCE * (1 + number // 10)
        if confirmed:
            tolerance += CONFIRM_TOLERANCE
        at_limit = (exposure >= high and found.level < target) or (
            exposure <= low and found.level > target
        )
        if at_limit or difference <= tolerance:
            if confirmed:
                return FoundExposure(exposure, found.level, found.seconds)
            confirmed = True
            continue
        confirmed = False
        wanted = exposure * min(target / max(found.level, 1e-6), STEP_UP)
        if wanted >= ceiling:
            wanted = (exposure + ceiling) / 2
        exposure = float(np.clip(round_exposure(wanted), low, high))
    raise ValueError(
        "The PL signal changes by itself, so no integration time could be found. Is "
        "the excitation stable?"
    )


class ExposureSearch:
    """Find the integration time for several excitation powers.

    The brightest of a few positions is found at the first power, and used for all of
    them, so that no part of the sample saturates the spectrometer.

    Parameters
    ----------
    move : Callable[[tuple[float, float]], None]
        Moves to one of the `points`.
    set_power : Callable[[float], None]
        Sets the excitation power, and waits until it is stable.
    measure : Callable[[float], SpectrumLevel]
        Records one scan with an integration time in milliseconds.
    points : Sequence[tuple[float, float]]
        Positions to compare.
    powers : Sequence[float | None]
        Excitation powers, lowest first.  None leaves the power as it is.
    start_ms, limits_ms, target
        See `find_exposure`.
    progress : Callable[[int, int], None]
        Called with the number of steps that are done, and their total.
    canceled : Callable[[], bool]
        Whether to stop.
    """

    def __init__(
        self,
        *,
        move: Callable[[Point], None],
        set_power: Callable[[float], None],
        measure: Callable[[float], SpectrumLevel],
        points: Sequence[Point],
        powers: Sequence[float | None],
        start_ms: float,
        limits_ms: tuple[float, float],
        target: float,
        progress: Callable[[int, int], None] = lambda done, total: None,
        canceled: Callable[[], bool] = lambda: False,
    ) -> None:
        if not 0 < target < 1:
            raise ValueError("The target level must be between 0 and 100 %")
        if not 0 < limits_ms[0] <= limits_ms[1]:
            raise ValueError("The range of integration times is empty")
        self._move = move
        self._set_power = set_power
        self._measure = measure
        self._points = list(points)
        self._powers = list(powers)
        self._start = start_ms
        self._limits = limits_ms
        self._target = target
        self._progress = progress
        self._canceled = canceled
        self._done = 0
        self.brightest: Point = self._points[0]
        """Position at which the integration times were found."""

    def run(self) -> list[FoundExposure]:
        """Return the integration time for each power."""
        first = self._powers[0]
        if first is not None:
            self._set_power(first)
        here = self._points[0]
        self._move(here)
        best = self._find(self._start, first)
        self._step_done()
        for point in self._points[1:]:
            self._check_canceled()
            self._move(point)
            here = point
            found = self._measure_once(best.exposure_ms)
            if found.level > best.level * BRIGHTER:
                # It may be a cosmic ray, or so bright that the time is too long
                candidate = self._find(best.exposure_ms, first)
                if _brighter(candidate, best):
                    best = candidate
                    self.brightest = point
            self._step_done()

        results = [replace(best, power=first)]
        if len(self._powers) > 1 and here != self.brightest:
            self._move(self.brightest)
        for power in self._powers[1:]:
            self._check_canceled()
            previous = results[-1]
            start = previous.exposure_ms
            if power is not None:
                self._set_power(power)
                if previous.power:
                    start *= previous.power / power
            results.append(replace(self._find(start, power), power=power))
            self._step_done()
        return results

    def _find(self, start_ms: float, power: float | None) -> FoundExposure:
        try:
            return find_exposure(
                self._measure_once,
                start_ms=start_ms,
                limits_ms=self._limits,
                target=self._target,
            )
        except TooBrightError as exc:
            if power is None:
                raise
            raise TooBrightError(f"{format_power(power)}: {exc}") from exc

    def _measure_once(self, exposure_ms: float) -> SpectrumLevel:
        self._check_canceled()
        return self._measure(exposure_ms)

    def _check_canceled(self) -> None:
        if self._canceled():
            raise ExposureSearchCanceled

    def _step_done(self) -> None:
        self._done += 1
        self._progress(self._done, len(self._points) + len(self._powers) - 1)


def _brighter(a: FoundExposure, b: FoundExposure) -> bool:
    """Return whether the signal at `a` is stronger than at `b`."""
    return a.level / a.exposure_ms > b.level / b.exposure_ms * BRIGHTER
