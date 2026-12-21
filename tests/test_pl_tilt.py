from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from pymmcore_gui.widgets.CustomWidgets._pl_tilt import (
    MAX_STEP_UP_UM,
    PROGRESS_EVERY,
    NoFocusError,
    TiltCheck,
    TiltCheckCanceled,
    TiltStages,
    best_focus,
    check_points,
    fit_plane,
    passed_peak,
    piezo_z_range,
    signal_band,
)

Z_RANGE = (0.0, 100.0)
RIG_RANGE = (0.0, 20.0)  # of the piezo Z on the microscope
AXIS = np.array([-10.0, 0.0, 10.0])
PIXELS = np.arange(1024)
PL_PIXEL = 300


class _Microscope:
    """A tilted sample, with the PL signal peaking where the piezo has it in focus.

    With `spectral`, it measures spectra: a narrow PL peak at `PL_PIXEL`, and broad
    light that is stronger in total but in focus `other_um` higher.
    """

    other_um = 20.0
    other_width = 10.0

    def __init__(
        self,
        height: float = 50.0,
        slope: tuple[float, float] = (0.0, 0.0),
        *,
        width: float = 3.0,
        focus_sign: int = 1,
        drift: float = 0.0,
        spectral: bool = False,
    ) -> None:
        self.height = height
        self.slope = slope
        self.width = width
        self.focus_sign = focus_sign
        self.drift = drift  # per measured spectrum
        self.spectral = spectral
        self.rng = np.random.default_rng(0)
        self.xy = (0.0, 0.0)
        self.piezo = 40.0
        self.focus = 1000.0
        self.focus_moves: list[float] = []
        self.measured = 0
        self.positions: list[float] = []  # of the piezo, at every spectrum

    def in_focus(self) -> float:
        """Piezo position that is in focus."""
        x, y = self.xy
        tilt = self.slope[0] * x + self.slope[1] * y
        moved = self.focus_sign * (self.focus - 1000.0)
        return self.height + tilt - moved + self.drift * self.measured

    def measure(self) -> Any:
        distance = (self.piezo - self.in_focus()) / self.width
        self.measured += 1
        self.positions.append(self.piezo)
        if not self.spectral:
            return 10_000.0 + 500.0 / (1 + distance**2)
        shape = np.exp(-(((PIXELS - PL_PIXEL) / 4.0) ** 2) / 2)
        pl = 2000.0 / (1 + distance**2) * shape
        other = (self.piezo - self.in_focus() - self.other_um) / self.other_width
        broad = 300.0 / (1 + other**2) * ((PIXELS >= 600) & (PIXELS < 1000))
        noise = self.rng.normal(0, 5.0, PIXELS.size)
        return (1000.0 + pl + broad + noise)[np.newaxis]  # one row of a camera

    def move_xy(self, x: float, y: float) -> None:
        self.xy = (x, y)

    def move_piezo(self, z: float) -> None:
        assert Z_RANGE[0] <= z <= Z_RANGE[1]
        self.piezo = z

    def move_focus(self, z: float) -> None:
        self.focus_moves.append(z)
        self.focus = z

    def check(self, **kwargs: Any) -> TiltCheck:
        stages = TiltStages(
            move_xy=self.move_xy,
            get_piezo_z=lambda: self.piezo,
            move_piezo_z=self.move_piezo,
            get_focus_z=lambda: self.focus,
            move_focus_z=kwargs.pop("move_focus_z", self.move_focus),
            measure=self.measure,
        )
        options: dict[str, Any] = {
            "points": check_points(AXIS, AXIS, "corners_center"),
            "corners": check_points(AXIS, AXIS, "corners_center")[:4],
            "center": (0.0, 0.0),
            "z_range": Z_RANGE,
            "sweep_step_um": 1.0,
        }
        return TiltCheck(stages, **{**options, **kwargs})


def test_check_points() -> None:
    x, y = np.array([0.0, 5.0, 10.0]), np.array([-2.0, 2.0])
    assert check_points(x, y, "corners_center") == [
        (0, -2),
        (10, -2),
        (10, 2),
        (0, 2),
        (5, 0),
    ]
    assert check_points(x, y, "three_corners") == [(0, -2), (10, -2), (0, 2)]
    with pytest.raises(ValueError, match="Unknown"):
        check_points(x, y, "two")
    with pytest.raises(ValueError, match="too small"):
        check_points(np.array([1.0]), y, "three_corners")


def test_fit_plane() -> None:
    plane, error = fit_plane([(0, 0, 1), (10, 0, 2), (0, 10, 0)])
    assert (plane.slope_x, plane.slope_y) == pytest.approx((0.1, -0.1))
    assert plane.z(10, 10) == pytest.approx(1)
    assert error == pytest.approx(0, abs=1e-9)
    # a point that is off the plane shows in the error
    _, error = fit_plane([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0.5, 0.5, 1)])
    assert error == pytest.approx(0.8)
    with pytest.raises(ValueError, match="not on a line"):
        fit_plane([(0, 0, 0), (1, 1, 0), (2, 2, 0)])


@pytest.mark.parametrize("focus", [30.0, 30.3, 30.5, 49.8])
def test_best_focus_is_refined_between_steps(focus: float) -> None:
    z = np.arange(0, 101.0)
    counts = 1e6 + 1000 * np.exp(-(((z - focus) / 2.5) ** 2))
    counts += np.random.default_rng(0).normal(0, 10, z.size)
    peak = best_focus(z, counts)
    assert peak.z_um == pytest.approx(focus, abs=0.1)
    assert peak.edge == 0


def test_best_focus_at_the_edge() -> None:
    z = np.linspace(0, 100, 51)
    assert best_focus(z, np.exp(z / 50)).edge == 1
    assert best_focus(z, np.exp(-z / 50)).edge == -1


@pytest.mark.parametrize("seed", range(5))
def test_best_focus_needs_a_clear_maximum(seed: int) -> None:
    z = np.arange(0, 101.0)
    noise = np.random.default_rng(seed).normal(1e6, 1e3, z.size)
    with pytest.raises(NoFocusError, match="by hand"):
        best_focus(z, noise)
    with pytest.raises(NoFocusError):
        best_focus(z, np.ones_like(z))
    with pytest.raises(ValueError, match="at least"):
        best_focus(z[:5], noise[:5])


@pytest.mark.parametrize("pattern", ["corners_center", "three_corners"])
def test_tilt_check(pattern: str) -> None:
    scope = _Microscope(50.0, (0.5, -0.2))
    progress: list[tuple[int, int]] = []
    check = scope.check(
        points=check_points(AXIS, AXIS, pattern),
        progress=lambda done, total: progress.append((done, total)),
    )
    result = check.run()

    assert result.plane.slope_x == pytest.approx(0.5, abs=0.01)
    assert result.plane.slope_y == pytest.approx(-0.2, abs=0.01)
    assert result.height_um == pytest.approx(14, abs=0.2)
    assert result.fit_error_um < 0.1
    assert result.drift_um == pytest.approx(0)
    assert result.focus_z_moved_um == 0
    assert not scope.focus_moves
    # in focus at the start position
    assert scope.piezo == pytest.approx(50, abs=0.1)
    assert progress[-1][0] == progress[-1][1]
    assert ("fit error" in result.describe()) == (pattern == "corners_center")
    # a single number is no spectrum with a peak in it
    assert result.signal_band_px is None
    assert "Whole spectrum used" in result.describe()


def test_tilt_check_reports_drift() -> None:
    scope = _Microscope(50.0, drift=0.002)
    # spectra measured when the first point is visited, at the start and at the end
    visits: list[int] = []
    move = scope.move_xy

    def move_xy(x: float, y: float) -> None:
        if (x, y) == (-10.0, -10.0):
            visits.append(scope.measured)
        move(x, y)

    scope.move_xy = move_xy  # type: ignore[method-assign]
    drift = scope.check().run().drift_um
    assert drift == pytest.approx(0.002 * (visits[-1] - visits[0]), abs=0.05)
    assert drift > 0.1


def test_tilt_check_needs_few_spectra() -> None:
    """The focus is looked for near where it is expected, not over the whole range."""
    scope = _Microscope(50.0, (0.5, -0.2))
    scope.check().run()
    # a sweep over the whole range at every point would take 6 * 103
    assert scope.measured < 150


@pytest.mark.parametrize("width", [1.0, 3.0, 10.0])
def test_tilt_check_with_peaks_of_any_width(width: float) -> None:
    scope = _Microscope(50.0, (0.5, -0.2), width=width)
    result = scope.check().run()
    assert result.plane.slope_x == pytest.approx(0.5, abs=0.01)
    assert result.plane.slope_y == pytest.approx(-0.2, abs=0.01)
    assert result.plane.z(0, 0) == pytest.approx(50, abs=0.1)
    assert result.focus_hwhm_um is not None


@pytest.mark.parametrize("noise", [0.0, 2.0])
def test_tilt_check_finds_a_focus_far_from_the_piezo(noise: float) -> None:
    """Without noise the window follows the signal, with it the range is swept."""
    scope = _Microscope(70.0, (0.5, -0.2))
    scope.piezo = 5.0
    signal = scope.measure
    rng = np.random.default_rng(1)
    scope.measure = lambda: signal() + rng.normal(0, noise)  # type: ignore[method-assign]
    result = scope.check().run()
    assert result.plane.slope_x == pytest.approx(0.5, abs=0.02)
    assert result.plane.slope_y == pytest.approx(-0.2, abs=0.02)
    assert result.plane.z(0, 0) == pytest.approx(70, abs=0.2)
    assert not scope.focus_moves
    assert scope.measured < 300


def test_tilt_check_reports_progress_every_few_spectra() -> None:
    scope = _Microscope(50.0, (0.5, -0.2))
    progress: list[tuple[int, int]] = []
    scope.check(progress=lambda done, total: progress.append((done, total))).run()
    *during, last = progress
    assert all(done % PROGRESS_EVERY == 0 for done, _ in during)
    assert all(done <= total for done, total in progress)
    assert last == (scope.measured, scope.measured)
    assert len(progress) < scope.measured / PROGRESS_EVERY + 2


@pytest.mark.parametrize("focus_sign", [1, -1])
@pytest.mark.parametrize(("height", "expected"), [(110.0, 1), (-10.0, -1)])
def test_tilt_check_moves_focus_z(
    focus_sign: int, height: float, expected: int
) -> None:
    scope = _Microscope(height, (0.1, 0), focus_sign=focus_sign)
    result = scope.check(focus_sign=focus_sign).run()

    move = expected * focus_sign * 25
    # in reach after the first move, but close to the end of the range: then into
    # its middle
    centered = expected * focus_sign * 60
    assert scope.focus_moves == [1000 + move, pytest.approx(1000 + centered, abs=0.2)]
    assert result.focus_z_moved_um == pytest.approx(centered, abs=0.2)
    assert result.focus_z_um == scope.focus_moves[-1]
    assert "Focus Z moved" in result.describe()
    assert "centered in the piezo range" in result.describe()
    # measured again after the moves
    assert result.plane.z(0, 0) == pytest.approx(50, abs=0.2)
    assert result.centered_um == pytest.approx(-expected * 35, abs=0.2)


def test_tilt_check_centers_the_tilt_in_the_piezo_range() -> None:
    scope = _Microscope(92.0, (0.1, 0))
    result = scope.check().run()
    assert scope.focus_moves == [pytest.approx(1042, abs=0.2)]
    assert result.plane.z(0, 0) == pytest.approx(50, abs=0.2)
    assert result.plane.slope_x == pytest.approx(0.1, abs=0.01)
    assert scope.piezo == pytest.approx(50, abs=0.2)
    assert not result.not_centered


def test_tilt_check_keeps_the_tilt_if_centering_fails() -> None:
    # Focus Z has no effect
    scope = _Microscope(92.0, (0.1, 0), focus_sign=0)
    result = scope.check().run()
    assert scope.focus_moves == [pytest.approx(1042, abs=0.2), 1000]
    assert result.plane.z(0, 0) == pytest.approx(92, abs=0.2)
    assert result.focus_z_moved_um == 0
    assert "instead of" in result.not_centered
    assert "Not centered" in result.describe()

    # the move is refused, for example by the stage guard
    scope = _Microscope(92.0, (0.1, 0))

    def move_focus(z: float) -> None:
        if z != 1000:
            raise RuntimeError("refused")
        scope.move_focus(z)

    result = scope.check(move_focus_z=move_focus).run()
    assert result.not_centered == "refused"
    assert result.plane.z(0, 0) == pytest.approx(92, abs=0.2)
    assert scope.focus == 1000


def test_tilt_check_moves_focus_z_if_the_map_needs_it() -> None:
    # in reach at all points, but not at the corners of the map
    scope = _Microscope(92.0, (0.5, 0))
    corners = [(-20.0, -20.0), (20.0, -20.0), (20.0, 20.0), (-20.0, 20.0)]
    result = scope.check(corners=corners).run()
    assert scope.focus_moves == [1025]
    assert result.plane.z(20, 0) == pytest.approx(77, abs=0.2)


@pytest.mark.parametrize("width", [3.0, 30.0])
def test_tilt_check_stops_if_focus_z_moves_the_wrong_way(width: float) -> None:
    scope = _Microscope(110.0, (0.2, 0), width=width, focus_sign=-1)
    with pytest.raises(ValueError, match="did not bring"):
        scope.check().run()
    # one move, and back
    assert scope.focus_moves == [1025, 1000]
    assert scope.piezo == 40


def test_tilt_check_stops_if_focus_z_moves_the_wrong_way_in_reach() -> None:
    # every point is in reach, so the signal alone does not tell
    scope = _Microscope(60.0, (0.5, 0), focus_sign=-1)
    corners = [(-20.0, 0.0), (90.0, 0.0)]
    with pytest.raises(ValueError, match="did not bring"):
        scope.check(corners=corners).run()
    assert scope.focus_moves == [1025, 1000]


def test_tilt_check_stops_if_focus_z_has_no_effect() -> None:
    # for example because it is the wrong stage
    scope = _Microscope(110.0, focus_sign=0)
    with pytest.raises(ValueError, match="did not bring"):
        scope.check().run()
    assert scope.focus_moves == [1025, 1000]

    # the same with a focus that is in reach at the points, but not over the map
    scope = _Microscope(60.0, (0.5, 0), focus_sign=0)
    with pytest.raises(ValueError, match="did not bring"):
        scope.check(corners=[(-20.0, 0.0), (90.0, 0.0)]).run()
    assert scope.focus_moves == [1025, 1000]


def test_tilt_check_limits_focus_z_moves() -> None:
    scope = _Microscope(240.0, width=60)
    with pytest.raises(ValueError, match="out of reach"):
        scope.check().run()
    assert scope.focus_moves == [1025, 1050, 1075, 1100, 1000]
    assert scope.piezo == 40


def test_tilt_check_with_too_much_tilt() -> None:
    scope = _Microscope(60.0, (6.0, 0))
    with pytest.raises(ValueError, match="Use a smaller scan area"):
        scope.check().run()
    assert scope.focus == 1000

    # in reach at the points, but not over the whole map
    scope = _Microscope(50.0, (4.0, 0))
    with pytest.raises(ValueError, match="Use a smaller scan area"):
        scope.check(corners=[(-15.0, 0.0), (15.0, 0.0)]).run()


def test_tilt_check_without_focus() -> None:
    scope = _Microscope()
    scope.measure = lambda: 1.0  # type: ignore[method-assign]
    with pytest.raises(NoFocusError, match=r"at X -10\.00, Y -10\.00"):
        scope.check().run()
    assert scope.piezo == 40


@pytest.mark.parametrize("change", [5.0, -5.0])
def test_tilt_check_ignores_a_signal_that_drifts(change: float) -> None:
    """It must not be mistaken for a focus that is out of reach of the piezo."""
    scope = _Microscope()

    def measure() -> float:
        scope.measured += 1
        return 10_000.0 + change * scope.measured

    scope.measure = measure  # type: ignore[method-assign]
    with pytest.raises(ValueError, match=r"changes by itself \(at X -10\.00"):
        scope.check().run()
    assert not scope.focus_moves
    assert scope.piezo == 40


@pytest.mark.parametrize("bleaching", [0.0005, 0.001])
def test_tilt_check_tolerates_some_drift_of_the_signal(bleaching: float) -> None:
    scope = _Microscope(50.0, (0.5, -0.2))
    signal = scope.measure
    scope.measure = lambda: signal() * (1 - bleaching / 100 * scope.measured)  # type: ignore[method-assign]
    result = scope.check().run()
    assert result.plane.slope_x == pytest.approx(0.5, abs=0.02)
    assert result.plane.slope_y == pytest.approx(-0.2, abs=0.02)


@pytest.mark.parametrize("spectrum", [20, 100, 101])
def test_tilt_check_tolerates_an_outlier(spectrum: int) -> None:
    """For example a cosmic ray."""
    scope = _Microscope(50.0, (0.5, -0.2))
    signal = scope.measure

    def measure() -> float:
        counts = float(signal())
        return counts + 5000 if scope.measured == spectrum else counts

    scope.measure = measure  # type: ignore[method-assign]
    result = scope.check().run()
    assert result.plane.z(0, 0) == pytest.approx(50, abs=0.2)
    assert result.fit_error_um < 0.1
    assert not scope.focus_moves


def test_tilt_check_moves_the_piezo_up_in_small_steps() -> None:
    """The stage guard may refuse large ones, if it protects the piezo."""
    scope = _Microscope(50.0, (0.5, -0.2))
    scope.piezo = 0.0
    largest = 0.0
    move = scope.move_piezo

    def move_piezo(z: float) -> None:
        nonlocal largest
        largest = max(largest, z - scope.piezo)
        move(z)

    scope.move_piezo = move_piezo  # type: ignore[method-assign]
    scope.check().run()
    assert 0 < largest <= MAX_STEP_UP_UM


def test_tilt_check_cancel() -> None:
    # canceled after Focus Z was moved
    scope = _Microscope(110.0)
    check = scope.check(canceled=lambda: scope.measured > 150)
    with pytest.raises(TiltCheckCanceled):
        check.run()
    assert scope.focus_moves == [1025, 1000]
    assert scope.piezo == 40


def test_tilt_check_tells_if_focus_z_could_not_be_moved_back() -> None:
    scope = _Microscope(110.0)

    def move_focus(z: float) -> None:
        if z == 1000:
            raise RuntimeError("stage is stuck")
        scope.move_focus(z)

    check = scope.check(move_focus_z=move_focus, canceled=lambda: scope.measured > 150)
    with pytest.raises(RuntimeError, match=r"could not be moved back: stage is stuck"):
        check.run()
    assert scope.piezo == 40  # the piezo is moved back all the same


def test_refocus() -> None:
    scope = _Microscope(50.0, (0.5, -0.2))
    result = scope.check().run()
    assert result.refocused_um is None
    for moved in (4.0, 1.5):
        # the sample drifts, and the stage is not at the center
        scope.height += moved
        scope.xy = (7.0, 7.0)
        before, scope.measured = result.plane, 0
        result = scope.check().refocus(result)
        # near where the focus was before
        assert scope.measured < 30
        assert scope.xy == (0, 0)
        assert result.plane.z(0, 0) == pytest.approx(scope.height, abs=0.1)
        assert scope.piezo == result.plane.z(0, 0)
        assert (result.plane.slope_x, result.plane.slope_y) == (
            before.slope_x,
            before.slope_y,
        )
    assert result.refocused_um == pytest.approx(5.5, abs=0.1)
    assert not scope.focus_moves


def test_refocus_without_focus() -> None:
    scope = _Microscope(50.0)
    result = scope.check().run()
    scope.height = 200.0  # out of reach
    with pytest.raises(NoFocusError):
        scope.check().refocus(result)
    assert scope.piezo == result.plane.z(0, 0)
    scope.measured = 0
    with pytest.raises(TiltCheckCanceled):
        scope.check(canceled=lambda: scope.measured > 10).refocus(result)
    assert scope.piezo == result.plane.z(0, 0)


def test_signal_band() -> None:
    rng = np.random.default_rng(0)
    # full width at half maximum: 9.4 pixels
    peak = 3000.0 * np.exp(-(((PIXELS - PL_PIXEL) / 4.0) ** 2) / 2)
    frame = (1000.0 + peak + rng.normal(0, 10, PIXELS.size))[np.newaxis]
    band = signal_band(frame)
    assert band is not None
    first, end = band
    assert first < PL_PIXEL < end
    # about one full width on either side of the center
    assert PL_PIXEL - first == pytest.approx(9.4, abs=2)
    assert end - PL_PIXEL == pytest.approx(9.4, abs=2)
    # the rows of a camera frame are added up
    assert signal_band(np.vstack([frame, frame])) == band
    # a cosmic ray is no peak
    frame[0, 700] += 50_000
    assert signal_band(frame) == band


@pytest.mark.parametrize("seed", range(5))
def test_signal_band_without_a_peak(seed: int) -> None:
    noise = np.random.default_rng(seed).normal(1000, 10, PIXELS.size)
    assert signal_band(noise) is None
    assert signal_band(np.full(PIXELS.size, 1000.0)) is None
    assert signal_band(np.ones((1, 3))) is None
    assert signal_band(1234.5) is None


def test_passed_peak() -> None:
    rise = list(np.linspace(100, 110, 6))
    assert passed_peak([*rise, 104, 103, 102, 101, 100])
    # only 4 positions clearly weaker
    assert not passed_peak([*rise, 106, 104, 103, 102, 101])
    # even with too few positions to find the focus in: the sweep goes back then
    assert passed_peak([100, 105, 110, 104, 103, 102, 101, 100])
    assert not passed_peak([100, 110, 104, 103, 102, 101])  # only 4 after the best
    assert not passed_peak(np.arange(15.0))  # still rising
    # falling only: the signal may just change with time
    assert not passed_peak(np.arange(15.0, 0, -1))
    for seed in range(5):
        noise = np.random.default_rng(seed).normal(1000, 10, 30)
        assert not passed_peak(noise)


def _band_scope() -> _Microscope:
    """PL in focus at 10 µm, other light 8 µm higher, focused by the user."""
    scope = _Microscope(10.0, (0.2, -0.1), spectral=True)
    scope.other_um, scope.other_width = 8.0, 3.0
    scope.piezo = 10.0
    return scope


def test_tilt_check_uses_the_pl_band() -> None:
    """Other light, in focus elsewhere, does not move the focus."""
    scope = _band_scope()
    wavelengths = np.linspace(500.0, 1000.0, PIXELS.size)
    result = scope.check(z_range=RIG_RANGE, wavelengths=wavelengths).run()
    assert result.signal_band_px is not None
    first, end = result.signal_band_px
    assert first < PL_PIXEL < end
    assert result.signal_band_nm == pytest.approx(
        (wavelengths[first], wavelengths[end - 1])
    )
    assert f"PL band {wavelengths[first]:.1f}" in result.describe()
    assert result.plane.z(0, 0) == pytest.approx(10, abs=0.1)
    assert result.plane.slope_x == pytest.approx(0.2, abs=0.01)
    assert result.plane.slope_y == pytest.approx(-0.1, abs=0.01)

    # all of the light together is in focus closer to the other light
    whole = _band_scope()
    spectrum = whole.measure
    whole.measure = lambda: float(spectrum().sum())  # type: ignore[method-assign]
    assert whole.check(z_range=RIG_RANGE).run().plane.z(0, 0) > 12

    # Refocusing uses the same band: no spectrum is taken where it starts.
    scope.height += 2.0
    scope.positions.clear()
    again = scope.check(z_range=RIG_RANGE, wavelengths=wavelengths).refocus(result)
    assert again.signal_band_px == result.signal_band_px
    assert again.plane.z(0, 0) == pytest.approx(12, abs=0.1)
    assert scope.positions[0] != pytest.approx(10)


def test_tilt_check_stops_sweeping_past_the_focus() -> None:
    """The whole piezo range is swept, but not much further than the focus."""
    scope = _Microscope(5.0, (0.05, -0.05), width=1.0)
    scope.piezo = 18.0  # far from the focus: nothing is seen around it
    signal = scope.measure
    rng = np.random.default_rng(2)
    scope.measure = lambda: signal() + rng.normal(0, 2.0)  # type: ignore[method-assign]
    result = scope.check(z_range=RIG_RANGE, sweep_step_um=0.5).run()
    assert result.plane.z(0, 0) == pytest.approx(5, abs=0.1)
    assert result.plane.slope_x == pytest.approx(0.05, abs=0.01)
    assert result.plane.slope_y == pytest.approx(-0.05, abs=0.01)
    # the window where it started, and around the focus (4 to 6 µm)
    assert min(p for p in scope.positions if p > 11) >= 15
    assert max(p for p in scope.positions if p < 15) < 11


def test_tilt_check_starts_a_sweep_below_the_expected_focus() -> None:
    """`BACK_POSITIONS` below it: the signal is low further away."""
    scope = _Microscope(10.0, width=1.0)
    scope.piezo = 10.0
    scope.check(z_range=RIG_RANGE).run()
    # where it started (to find the PL band), then up from 4 below it
    assert scope.positions[:3] == [10, 6, 7]
    assert min(scope.positions) == pytest.approx(6)


def test_tilt_check_traces_a_peak_close_to_the_start_again() -> None:
    """From BACK_POSITIONS below its best position, in one sweep up."""
    scope = _Microscope(10.0)
    scope.piezo = 13.0  # the window from 9 µm is best at 10 µm, its second position
    result = scope.check(z_range=RIG_RANGE).run()
    assert result.plane.z(0, 0) == pytest.approx(10, abs=0.1)
    assert scope.positions[1:3] == [9, 10]
    start = scope.positions.index(6.0)
    assert scope.positions[start : start + 8] == pytest.approx(np.arange(6, 14.0))


def test_tilt_check_needs_a_fine_sweep() -> None:
    with pytest.raises(ValueError, match="must be smaller"):
        _Microscope().check(sweep_step_um=20)
    with pytest.raises(ValueError, match="greater than zero"):
        _Microscope().check(sweep_step_um=0)


def test_piezo_z_range() -> None:
    def core(limits: tuple[float, float] | None) -> Any:
        return SimpleNamespace(
            hasProperty=lambda *_: True,
            hasPropertyLimits=lambda *_: limits is not None,
            getPropertyLowerLimit=lambda *_: limits and limits[0],
            getPropertyUpperLimit=lambda *_: limits and limits[1],
        )

    assert piezo_z_range(core((-5, 45)), "Z", (0, 100)) == (-5, 45, "device limits")
    assert piezo_z_range(core(None), "Z", (0, 80)) == (0, 80, "Settings")
    # some devices report an empty range if they do not know it
    assert piezo_z_range(core((0, 0)), "Z", (0, 80)) == (0, 80, "Settings")
    with pytest.raises(ValueError, match="settings"):
        piezo_z_range(core(None), "Z", (80, 80))
