from __future__ import annotations

from datetime import datetime

import pytest

from pymmcore_gui.widgets.CustomWidgets._pl_mapping import ScanArea, scan_axes
from pymmcore_gui.widgets.CustomWidgets._pl_time import (
    MapSize,
    MapTimes,
    TimeLeft,
    Timing,
    axis_count,
    format_duration,
    format_end,
)


@pytest.mark.parametrize("size", [0.5, 1, 3.3, 5, 10, 33.3])
@pytest.mark.parametrize("step", [0.1, 0.3, 0.5, 1, 1.1, 7])
@pytest.mark.parametrize("center", [0.0, 12.34])
def test_axis_count(size: float, step: float, center: float) -> None:
    x_axis, _ = scan_axes(ScanArea(size, size, step, "Center"), (center, 0))
    assert axis_count(size, step) == x_axis.size


def test_timing_learns() -> None:
    timing = Timing()
    assert timing.move_s("XY", stepper=True) == 0.4
    assert timing.move_s("Piezo", stepper=False) == 0.05
    timing.learn_move("XY", 0.7)
    assert timing.move_s("XY", stepper=True) == 0.7
    assert timing.move_s("Other", stepper=True) == 0.4

    # a spectrometer that takes twice the integration time, and 5 ms to read out
    assert timing.scan_s("CCS100", 1000) == pytest.approx(1.01)
    timing.learn_scan("CCS100", 1000, 2.005)
    assert timing.scan_s("CCS100", 1000) == pytest.approx(2.005, rel=0.01)
    assert timing.scan_s("CCS100", 10_000) == pytest.approx(20, rel=0.01)
    timing.learn_scan("CCS100", 1, 0.007)
    assert timing.scan_s("CCS100", 1) == pytest.approx(0.007, abs=1e-4)
    assert timing.scan_s("CCS100", 2) == pytest.approx(0.009, abs=1e-4)
    # others are not affected
    assert timing.scan_s("CCT11", 1000) == pytest.approx(1.01)

    # can be stored in the settings
    again = Timing(timing.values)
    assert again.scan_s("CCS100", 10_000) == timing.scan_s("CCS100", 10_000)


def test_map_size() -> None:
    size = MapSize(
        sample_points=100,
        inner_points=25,
        background_points=25,
        scans=2,
        camera="CCS100",
        sample_stage="XY",
        inner_stage="Spectro",
    )
    timing = Timing({"move:XY": 0.5, "move:Spectro": 0.2, "scan_overhead:CCS100": 0})
    assert size.spectra == 2500
    assert size.map_s(timing, 1000) == pytest.approx(100 * 0.5 + 2500 * (0.2 + 2))
    assert size.map_s(timing, 1000, 2.0) == pytest.approx(50 + 2500 * (0.2 + 4))
    assert size.background_s(timing, 1000) == pytest.approx(25 * 2.2)

    # a map tells how long everything really takes
    times = MapTimes(
        sample_moves=100, sample_s=80, spectra=2500, scan_s=10_000, total_s=10_830
    )
    size.learn(timing, 1000, times)
    assert size.map_s(timing, 1000) == pytest.approx(10_830, rel=1e-3)
    # nothing is learned from a map that was stopped right away
    before = dict(timing.values)
    size.learn(timing, 1000, MapTimes())
    assert timing.values == before

    # the piezo alone, with a single background
    piezo = MapSize(1, 100, 1, 1, "CCS100", "", "Piezo", inner_stepper=False)
    timing = Timing({"scan_overhead:CCS100": 0})
    assert piezo.map_s(timing, 1000) == pytest.approx(100 * 1.05)
    assert piezo.background_s(timing, 1000) == pytest.approx(1)


def test_time_left() -> None:
    now = 0.0
    left = TimeLeft([100, 1000, 50], now=lambda: now)
    assert left.total() == 1150
    assert left.task() == 0
    left.start(0)
    assert (left.task(), left.total()) == (100, 1150)
    now = 60
    assert (left.task(), left.total()) == (40, 1090)
    # longer than expected
    now = 130
    assert (left.task(), left.total()) == (0, 1050)

    left.start(1)
    assert (left.until(1), left.until(2)) == (1000, 1050)
    now = 130 + 400
    left.progress(200, 1000)  # it takes 2000 s instead of 1000 s
    assert left.task() == pytest.approx(1600)
    now += 10
    assert left.total() == pytest.approx(1590 + 50)
    # what comes later can be estimated better now
    left.set_durations([100, 2000, 70])
    assert left.total() == pytest.approx(1590 + 70)
    left.progress(1000, 1000)
    assert left.task() == 0

    # a task was left out
    left.start(2)
    assert left.total() == 70


def test_time_left_does_not_jump_at_the_beginning_of_a_task() -> None:
    now = 0.0
    left = TimeLeft([1000], now=lambda: now)
    left.start(0)
    previous = left.task()
    for done in range(1, 1001):
        # the first spectrum takes much longer
        now = 20 + done * 2
        left.progress(done, 1000)
        assert abs(left.task() - previous) < 120
        previous = left.task()
    assert previous == 0


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (0, "1 s"),
        (42.1, "43 s"),
        (59.9, "1 min"),
        (25 * 60, "25 min"),
        (3600, "1 h"),
        (4320, "1 h 12 min"),
        (3599, "1 h"),
        (47 * 3600 + 120, "47 h 2 min"),
        (50 * 3600 + 120, "2 days 2 h"),
        (72 * 3600, "3 days"),
    ],
)
def test_format_duration(seconds: float, text: str) -> None:
    assert format_duration(seconds) == text


def test_format_end() -> None:
    now = datetime(2026, 12, 16, 18, 30)
    assert format_end(900, now) == "18:45"
    assert format_end(10 * 3600, now) == "04:30"
    # more than a day away
    assert format_end(30 * 3600, now).endswith("00:30")
    assert len(format_end(30 * 3600, now)) > 5
    assert format_end(8 * 24 * 3600, now) == "2026-12-24"
    assert format_end(1e18, now) == "never"
