from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from pymmcore_gui.widgets.CustomWidgets._pl_exposure import (
    ExposureSearch,
    ExposureSearchCanceled,
    SpectrumLevel,
    TooBrightError,
    find_exposure,
    measuring_points,
    parse_powers,
    peak_level,
    round_exposure,
)

if TYPE_CHECKING:
    from collections.abc import Callable

FULL_SCALE = 65535
LIMITS = (0.01, 10_000.0)
PIXELS = np.arange(3648)
PEAK = np.exp(-0.5 * ((PIXELS - 1800) / 60) ** 2)


def spectrometer(
    rate: float,
    *,
    offset: float = 0.0,
    dark_rate: float = 0.0,
    hot_pixel: bool = False,
    cosmic_rays: float = 0.0,
    noise: float = 0.0,
    seed: int = 0,
) -> tuple[Callable[[float], SpectrumLevel], list[float]]:
    """Return a function that measures a spectrum, and the list of times it was used.

    `rate` is the height of the PL peak in counts per ms.
    """
    rng = np.random.default_rng(seed)
    used: list[float] = []

    def measure(exposure_ms: float) -> SpectrumLevel:
        used.append(exposure_ms)
        signal = rate * (1 + noise * rng.normal()) * exposure_ms * PEAK
        counts = signal + offset + dark_rate * exposure_ms
        counts = rng.poisson(np.clip(counts, 0, 1e9)) + rng.normal(0, 15, PIXELS.size)
        if hot_pixel:
            counts[700] = FULL_SCALE
        if rng.random() < cosmic_rays:
            start = rng.integers(3640)
            counts[start : start + rng.integers(1, 5)] += 60_000
        counts = np.clip(np.round(counts), 0, FULL_SCALE)
        return SpectrumLevel(peak_level(counts, FULL_SCALE), exposure_ms / 1000)

    return measure, used


def test_peak_level() -> None:
    spectrum = np.zeros((1, 20))
    spectrum[0, 5:8] = [300, 500, 400]
    spectrum[0, 15] = 1000  # a hot pixel or a cosmic ray
    assert peak_level(spectrum, 1000) == 0.4
    spectrum[0, 15:17] = 1000
    level = SpectrumLevel(peak_level(spectrum, 1000))
    assert level.level == 1 and level.saturated
    assert peak_level(np.array([5.0]), 10) == 0.5


@pytest.mark.parametrize(
    ("exposure", "expected"),
    [(685.1550123, 685), (5849.857, 5850), (0.017773, 0.0178), (10_000, 10_000)],
)
def test_round_exposure(exposure: float, expected: float) -> None:
    assert round_exposure(exposure) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("0.1, 0.5, 1, 5", [0.1, 0.5, 1, 5]),
        # with a decimal comma
        ("0,1; 0,5; 1; 5", [0.1, 0.5, 1, 5]),
        ("0,1, 0,5, 1, 5", [0.1, 0.5, 1, 5]),
        ("5,2,1", [1, 2, 5]),
        (" 10 2  2 ", [2, 10]),
        ("", []),
    ],
)
def test_parse_powers(text: str, expected: list[float]) -> None:
    assert parse_powers(text) == expected


@pytest.mark.parametrize("text", ["0, 1", "-1", "1 mW", "nan", "1 inf"])
def test_parse_powers_that_are_none(text: str) -> None:
    with pytest.raises(ValueError, match="power"):
        parse_powers(text)


def test_measuring_points() -> None:
    points = measuring_points(np.array([0.0, 5.0, 10.0]), np.array([-2.0, 2.0]))
    assert points[0] == (5, 0)
    assert len(points) == len(set(points)) == 9
    assert {(0, -2), (10, -2), (10, 2), (0, 2)} < set(points)
    # a scan along a line
    assert len(measuring_points(np.array([0.0, 10.0]), np.array([1.0]))) == 3


@pytest.mark.parametrize("rate", [1, 50, 1e3, 1e5, 2e6])
@pytest.mark.parametrize("start", [0.01, 10, 10_000])
@pytest.mark.parametrize("target", [0.3, 0.6, 0.9])
@pytest.mark.parametrize("dark", [(0, 0), (3000, 1.0)])
def test_find_exposure(
    rate: float, start: float, target: float, dark: tuple[float, float]
) -> None:
    measure, used = spectrometer(
        rate,
        offset=dark[0],
        dark_rate=dark[1],
        hot_pixel=True,
        cosmic_rays=0.02,
        noise=0.02,
        seed=int(rate + start),
    )
    found = find_exposure(measure, start_ms=start, limits_ms=LIMITS, target=target)
    level = ((rate + dark[1]) * found.exposure_ms + dark[0]) / FULL_SCALE
    if found.exposure_ms == LIMITS[1]:  # a weak signal
        assert level < target
    else:
        assert level == pytest.approx(target, rel=0.25)
    assert found.level < 1
    assert len(used) <= 20
    # found with two spectra in a row, the last of which was timed
    assert used[-2:] == [found.exposure_ms] * 2
    assert found.seconds_per_scan == found.exposure_ms / 1000


@pytest.mark.parametrize("rate", [10, 30, 1000])
def test_find_exposure_never_goes_back_to_a_time_that_saturated(rate: float) -> None:
    measure, used = spectrometer(rate)
    find_exposure(measure, start_ms=LIMITS[1], limits_ms=LIMITS, target=0.9)
    saturated = [time for time in used if rate * time >= FULL_SCALE]
    assert saturated == used[: len(saturated)]
    assert saturated == sorted(saturated, reverse=True)


def test_find_exposure_ignores_a_cosmic_ray() -> None:
    measure, _ = spectrometer(50)
    first = True

    def with_cosmic_ray(exposure_ms: float) -> SpectrumLevel:
        nonlocal first
        found = measure(exposure_ms)
        if first:
            first = False
            return SpectrumLevel(1.0)
        return found

    # the right time is above the one at which the cosmic ray was seen
    found = find_exposure(with_cosmic_ray, start_ms=100, limits_ms=LIMITS, target=0.6)
    assert found.exposure_ms == pytest.approx(0.6 * FULL_SCALE / 50, rel=0.1)


def test_find_exposure_limits() -> None:
    measure, _ = spectrometer(1e9)
    with pytest.raises(TooBrightError, match=r"shortest.*0\.01 ms.*less power"):
        find_exposure(measure, start_ms=100, limits_ms=LIMITS, target=0.6)
    # stronger than wanted with the shortest time, but not saturated
    measure, _ = spectrometer(0.8 * FULL_SCALE / 0.01)
    found = find_exposure(measure, start_ms=100, limits_ms=LIMITS, target=0.6)
    assert found.exposure_ms == 0.01
    assert found.level == pytest.approx(0.8, rel=0.05)
    # too weak
    measure, _ = spectrometer(1)
    found = find_exposure(measure, start_ms=100, limits_ms=(0.01, 5000), target=0.6)
    assert found.exposure_ms == 5000
    assert found.level == pytest.approx(5000 / FULL_SCALE, rel=0.05)


def test_find_exposure_gives_up_if_the_signal_is_not_stable() -> None:
    levels = iter([0.2, 0.9] * 50)
    with pytest.raises(ValueError, match="excitation stable"):
        find_exposure(
            lambda _ms: SpectrumLevel(next(levels)),
            start_ms=100,
            limits_ms=LIMITS,
            target=0.6,
        )


class _Sample:
    """A sample with a bright spot, excited with a laser."""

    def __init__(self) -> None:
        self.position = (0.0, 0.0)
        self.power = 0.0
        self.powers: list[float] = []
        self.spectra = 0

    def move(self, position: tuple[float, float]) -> None:
        self.position = position

    def set_power(self, power: float) -> None:
        self.power = power
        self.powers.append(power)

    def rate(self) -> float:
        x, y = self.position
        bright = 1 + 4 * np.exp(-((x - 5) ** 2 + (y + 5) ** 2) / 20)
        return float(40 * self.power**0.9 * bright)

    def measure(self, exposure_ms: float) -> SpectrumLevel:
        self.spectra += 1
        return SpectrumLevel(min(1.0, self.rate() * exposure_ms / FULL_SCALE), 0.5)


def test_search_uses_the_brightest_position() -> None:
    sample = _Sample()
    axis = np.linspace(-5, 5, 11)
    progress: list[tuple[int, int]] = []
    search = ExposureSearch(
        move=sample.move,
        set_power=sample.set_power,
        measure=sample.measure,
        points=measuring_points(axis, axis),
        powers=[0.1, 1, 10],
        start_ms=100,
        limits_ms=LIMITS,
        target=0.6,
        progress=lambda done, total: progress.append((done, total)),
    )
    found = search.run()
    assert search.brightest == (5, -5)
    assert [result.power for result in found] == [0.1, 1, 10]
    assert sample.powers == [0.1, 1, 10]
    assert progress[-1] == (11, 11)
    assert sample.spectra < 40
    for result in found:
        assert result.power is not None
        sample.power = result.power
        # nowhere saturated
        for x in axis:
            for y in axis:
                sample.move((x, y))
                assert not sample.measure(result.exposure_ms).saturated
        sample.move(search.brightest)
        level = sample.measure(result.exposure_ms).level
        assert level == pytest.approx(0.6, rel=0.15)


def test_search_tells_at_which_power_it_is_too_bright() -> None:
    sample = _Sample()
    with pytest.raises(TooBrightError, match=r"^100000 mW: .*less power"):
        ExposureSearch(
            move=sample.move,
            set_power=sample.set_power,
            measure=sample.measure,
            points=[(0, 0)],
            powers=[1, 100_000],
            start_ms=100,
            limits_ms=(1, 1000),
            target=0.6,
        ).run()


def test_search_cancel_and_wrong_settings() -> None:
    sample = _Sample()
    options = {
        "move": sample.move,
        "set_power": sample.set_power,
        "measure": sample.measure,
        "points": [(0.0, 0.0)],
        "powers": [1.0],
        "start_ms": 100.0,
    }
    with pytest.raises(ExposureSearchCanceled):
        ExposureSearch(
            **options,  # type: ignore[arg-type]
            limits_ms=LIMITS,
            target=0.6,
            canceled=lambda: sample.spectra >= 2,
        ).run()
    assert sample.spectra == 2
    with pytest.raises(ValueError, match="target level"):
        ExposureSearch(**options, limits_ms=LIMITS, target=1.2)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="range of integration times"):
        ExposureSearch(**options, limits_ms=(10, 1), target=0.6)  # type: ignore[arg-type]
