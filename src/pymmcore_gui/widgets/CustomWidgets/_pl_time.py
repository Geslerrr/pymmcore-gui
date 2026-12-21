"""Estimate how long PL maps take, from times measured on this microscope."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

from pymmcore_gui.widgets.CustomWidgets._pl_tilt import (
    BACK_POSITIONS,
    WINDOW_STEPS,
    coarse_step,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

# Durations in seconds that are assumed until they were measured.
STEPPER_MOVE_S = 0.4
PIEZO_MOVE_S = 0.05
SCAN_OVERHEAD_S = 0.01

# From this integration time on, what a scan takes longer than that is proportional
# to it (the CCS100 waits for the exposure that is already running).  Below, it is
# the same for every scan (reading out the spectrometer).
_LONG_EXPOSURE_S = 0.05


def axis_count(size_um: float, step_um: float) -> int:
    """Return the number of positions of a scan along one axis."""
    steps = size_um / step_um
    if math.isclose(steps, round(steps), rel_tol=1e-9, abs_tol=1e-9):
        return round(steps) + 1
    return math.floor(steps) + 2  # the end of the axis is always included


def focus_count(z_range_um: tuple[float, float], step_um: float) -> int:
    """Return about how many spectra it takes to find the focus near where it is.

    Two of them confirm it (see `TiltCheck`).
    """
    span = z_range_um[1] - z_range_um[0]
    # from BACK_POSITIONS below where it is expected
    window = min((BACK_POSITIONS + WINDOW_STEPS) * step_um, span)
    return axis_count(window, step_um) + 2


def tilt_check_count(
    z_range_um: tuple[float, float], step_um: float, points: int
) -> int:
    """Return about how many spectra a tilt check at `points` positions takes.

    At the first one the whole piezo range may have to be swept, at the others the
    focus is near where it is expected.  The first one is measured again at the end.
    """
    span = z_range_um[1] - z_range_um[0]
    whole = axis_count(span, coarse_step(span, step_um))
    return whole + points * focus_count(z_range_um, step_um) + 2


class Timing:
    """Durations that were measured on this microscope.

    `values` can be stored in the settings.
    """

    def __init__(self, values: Mapping[str, float] | None = None) -> None:
        self.values = dict(values or {})

    def move_s(self, stage: str, *, stepper: bool) -> float:
        """Return how long a move between two positions of a map takes."""
        default = STEPPER_MOVE_S if stepper else PIEZO_MOVE_S
        return self.values.get(f"move:{stage}", default)

    def learn_move(self, stage: str, seconds: float) -> None:
        """Remember how long a move between two positions of a map took."""
        self.values[f"move:{stage}"] = round(max(0.0, seconds), 4)

    def scan_s(self, camera: str, exposure_ms: float) -> float:
        """Return how long one scan with an integration time takes."""
        overhead = self.values.get(f"scan_overhead:{camera}", SCAN_OVERHEAD_S)
        ratio = self.values.get(f"scan_ratio:{camera}", 1.0)
        return overhead + ratio * exposure_ms / 1000

    def learn_scan(self, camera: str, exposure_ms: float, seconds: float) -> None:
        """Remember how long one scan with an integration time took."""
        exposure = exposure_ms / 1000
        if exposure >= _LONG_EXPOSURE_S:
            overhead = self.values.get(f"scan_overhead:{camera}", SCAN_OVERHEAD_S)
            ratio = min(max((seconds - overhead) / exposure, 1.0), 5.0)
            self.values[f"scan_ratio:{camera}"] = round(ratio, 4)
        else:
            ratio = self.values.get(f"scan_ratio:{camera}", 1.0)
            overhead = max(0.0, seconds - ratio * exposure)
            self.values[f"scan_overhead:{camera}"] = round(overhead, 5)


@dataclass
class MapTimes:
    """How much time the parts of a map took."""

    sample_moves: int = 0
    sample_s: float = 0.0
    spectra: int = 0
    scan_s: float = 0.0
    total_s: float = 0.0

    @property
    def inner_move_s(self) -> float:
        """Time per spectrum for everything but recording it and sample moves."""
        return (self.total_s - self.sample_s - self.scan_s) / max(1, self.spectra)


@dataclass(frozen=True)
class MapSize:
    """What a map consists of."""

    sample_points: int
    inner_points: int
    """Number of positions of the Spectro or Piezo stage at each sample position."""
    background_points: int
    scans: int
    """Number of scans that are summed at every position."""
    camera: str = ""
    sample_stage: str = ""
    """Empty if the sample stage doesn't move."""
    inner_stage: str = ""
    inner_stepper: bool = True
    focus_points: int = 0
    """Number of spectra to find the focus before a map, or 0 if that is not done."""
    pixels: int = 0
    """Number of pixels of the spectrometer."""

    @property
    def spectra(self) -> int:
        return self.sample_points * self.inner_points

    @property
    def file_bytes(self) -> int:
        """Return about how much space a map and its background need on the disk."""
        # numbers with 8 bytes, and what is saved about every spectrum
        return (self.spectra + self.background_points) * (8 * self.pixels + 2000)

    def scan_s(
        self, timing: Timing, exposure_ms: float, measured_s: float | None = None
    ) -> float:
        """Return the time for one scan: `measured_s` if it is known."""
        return measured_s or timing.scan_s(self.camera, exposure_ms)

    def map_s(
        self, timing: Timing, exposure_ms: float, measured_s: float | None = None
    ) -> float:
        """Return the duration of a map."""
        spectrum = self.scans * self.scan_s(timing, exposure_ms, measured_s)
        inner = timing.move_s(self.inner_stage, stepper=self.inner_stepper)
        sample = (
            timing.move_s(self.sample_stage, stepper=True) if self.sample_stage else 0.0
        )
        return self.sample_points * sample + self.spectra * (inner + spectrum)

    def background_s(
        self, timing: Timing, exposure_ms: float, measured_s: float | None = None
    ) -> float:
        """Return the duration of a background."""
        spectrum = self.scans * self.scan_s(timing, exposure_ms, measured_s)
        if self.background_points > 1:
            spectrum += timing.move_s(self.inner_stage, stepper=self.inner_stepper)
        return self.background_points * spectrum

    def focus_s(self, timing: Timing, exposure_ms: float) -> float:
        """Return how long it takes to find the focus with an integration time."""
        return self.focus_points * (
            PIEZO_MOVE_S + timing.scan_s(self.camera, exposure_ms)
        )

    def learn(self, timing: Timing, exposure_ms: float, times: MapTimes) -> None:
        """Remember how long the parts of a map took."""
        if not times.spectra:
            return
        timing.learn_move(self.inner_stage, times.inner_move_s)
        if self.sample_stage and times.sample_moves:
            timing.learn_move(self.sample_stage, times.sample_s / times.sample_moves)
        scans = times.spectra * self.scans
        timing.learn_scan(self.camera, exposure_ms, times.scan_s / scans)


class TimeLeft:
    """Time left for a list of tasks with estimated durations.

    The duration of the running task is corrected with the speed at which it goes.

    Parameters
    ----------
    durations : Sequence[float]
        Estimated duration of each task, in seconds.
    now : Callable[[], float]
        Returns the current time in seconds.
    """

    # The measured speed counts fully once this part of a task is done.
    _RELIABLE = 0.1

    def __init__(
        self, durations: Sequence[float], now: Callable[[], float] = time.monotonic
    ) -> None:
        self._durations = list(durations)
        self._now = now
        self._index = -1
        self._started = now()
        self._progress: tuple[float, float] = (0.0, 0.0)  # part done, at what time

    def start(self, index: int) -> None:
        """Say that a task starts. Those before it are done (or were skipped)."""
        self._index = index
        self._started = self._now()
        self._progress = (0.0, self._started)

    def progress(self, done: int, total: int) -> None:
        """Say how much of the running task is done."""
        self._progress = (done / total if total else 0.0, self._now())

    def set_durations(self, durations: Sequence[float]) -> None:
        """Replace the estimated durations by better ones."""
        self._durations = list(durations)

    def task(self) -> float:
        """Return the time left for the running task."""
        if not 0 <= self._index < len(self._durations):
            return 0.0
        now = self._now()
        part, when = self._progress
        estimated = max(0.0, self._durations[self._index] - (now - self._started))
        if part <= 0:
            return estimated
        measured = (when - self._started) / part * (1 - part) - (now - when)
        # squared, because the first few spectra say little about the rest
        weight = min(1.0, part / self._RELIABLE) ** 2
        return weight * max(0.0, measured) + (1 - weight) * estimated

    def until(self, index: int) -> float:
        """Return the time left until the end of the task with an index."""
        return self.task() + sum(self._durations[self._index + 1 : index + 1])

    def total(self) -> float:
        """Return the time left for all tasks."""
        return self.until(len(self._durations))


def format_duration(seconds: float) -> str:
    """Return a duration as text, e.g. "1 h 12 min"."""
    if seconds < 59.5:
        return f"{max(1, math.ceil(seconds))} s"
    minutes = round(seconds / 60)
    if minutes < 60:
        return f"{minutes} min"
    hours, minutes = divmod(minutes, 60)
    if hours < 48:
        return f"{hours} h {minutes} min" if minutes else f"{hours} h"
    days, hours = divmod(round(seconds / 3600), 24)
    return f"{days} days {hours} h" if hours else f"{days} days"


def format_end(seconds: float, now: datetime | None = None) -> str:
    """Return the time at which something ends that takes `seconds`, e.g. "18:45"."""
    now = now or datetime.now()
    try:
        end = now + timedelta(seconds=seconds)
    except OverflowError:
        return "never"
    if seconds < 20 * 3600:
        return f"{end:%H:%M}"
    # the hour alone is not clear if that is more than a day away
    return f"{end:%a %H:%M}" if seconds < 6 * 24 * 3600 else f"{end:%Y-%m-%d}"
