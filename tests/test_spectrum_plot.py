from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from matplotlib.backend_bases import MouseEvent

from pymmcore_gui.widgets.image_preview._spectrum_plot import SpectrumPlotPreview

if TYPE_CHECKING:
    from pymmcore_plus import CMMCorePlus
    from pytestqt.qtbot import QtBot

DIM = np.linspace(0, 100, 50)[None, :]  # one-row frames, like the spectrometer
BRIGHT = np.linspace(0, 1000, 50)[None, :]


@pytest.fixture
def preview(qtbot: QtBot, mmcore: CMMCorePlus) -> SpectrumPlotPreview:
    widget = SpectrumPlotPreview(mmcore)
    qtbot.addWidget(widget)
    return widget


def test_auto_y_follows_data(preview: SpectrumPlotPreview) -> None:
    assert preview._auto_y.isChecked()
    assert not preview._y_min.isEnabled()
    preview.append(DIM)
    assert preview.axes.get_ylim()[1] < 1000
    preview.append(BRIGHT)
    assert preview.axes.get_ylim()[1] >= 1000


def _max_fraction(preview: SpectrumPlotPreview, data_max: float) -> float:
    """Where `data_max` sits in the visible Y range (0 = bottom, 1 = top)."""
    bottom, top = preview.axes.get_ylim()
    if preview.axes.get_yscale() == "log":
        bottom, top, data_max = np.log10([bottom, top, data_max])
    return float((data_max - bottom) / (top - bottom))


def test_auto_y_rescales_max_to_75_percent(preview: SpectrumPlotPreview) -> None:
    preview.append(DIM)
    assert _max_fraction(preview, 100) == pytest.approx(0.75)


def test_auto_y_holds_while_max_in_50_to_95_percent(
    preview: SpectrumPlotPreview,
) -> None:
    preview.append(DIM)  # max 100 lands at 75%
    limits = preview.axes.get_ylim()
    for scale in (1.2, 0.8):  # max moves to ~90% / ~60%: inside the band
        preview.append(DIM * scale)
        assert preview.axes.get_ylim() == limits


@pytest.mark.parametrize("scale", [1.4, 0.5])  # max moves above 95% / below 50%
def test_auto_y_rescales_outside_band(
    preview: SpectrumPlotPreview, scale: float
) -> None:
    preview.append(DIM)
    limits = preview.axes.get_ylim()
    preview.append(DIM * scale)
    assert preview.axes.get_ylim() != limits
    assert _max_fraction(preview, 100 * scale) == pytest.approx(0.75)


def test_log_y_toggle(preview: SpectrumPlotPreview) -> None:
    data = np.logspace(0, 4, 50)[None, :]  # 1 .. 10000
    preview.append(data)
    preview._log_y.setChecked(True)
    assert preview.axes.get_yscale() == "log"
    assert preview.axes.get_ylim()[0] > 0
    assert _max_fraction(preview, 1e4) == pytest.approx(0.75)

    preview._log_y.setChecked(False)
    assert preview.axes.get_yscale() == "linear"
    assert _max_fraction(preview, 1e4) == pytest.approx(0.75)


def test_log_y_ignores_nonpositive_manual_min(preview: SpectrumPlotPreview) -> None:
    preview.append(DIM + 1)
    preview._log_y.setChecked(True)
    preview._auto_y.setChecked(False)
    preview._y_min.setValue(1)
    preview._y_max.setValue(1000)
    assert preview.axes.get_ylim() == (1, 1000)
    preview._y_min.setValue(0)  # can't be shown on a log axis
    assert preview.axes.get_ylim() == (1, 1000)


def test_auto_y_off_keeps_range(preview: SpectrumPlotPreview) -> None:
    preview.append(DIM)
    preview._auto_y.setChecked(False)
    assert preview._y_min.isEnabled()
    # the boxes start from what was on screen
    limits = preview.axes.get_ylim()
    # (the boxes show 1 decimal)
    assert (preview._y_min.value(), preview._y_max.value()) == pytest.approx(
        limits, abs=0.05
    )

    preview.append(BRIGHT)
    assert preview.axes.get_ylim() == pytest.approx(limits, abs=0.05)


def test_typed_ranges_are_applied_and_kept(preview: SpectrumPlotPreview) -> None:
    preview.append(DIM)
    preview._auto_x.setChecked(False)
    preview._auto_y.setChecked(False)
    preview._x_min.setValue(10)
    preview._x_max.setValue(20)
    preview._y_min.setValue(-5)
    preview._y_max.setValue(50)
    assert preview.axes.get_xlim() == (10, 20)
    assert preview.axes.get_ylim() == (-5, 50)

    preview.append(BRIGHT)
    assert preview.axes.get_xlim() == (10, 20)
    assert preview.axes.get_ylim() == (-5, 50)


def test_min_not_below_max_is_ignored(preview: SpectrumPlotPreview) -> None:
    preview.append(DIM)
    preview._auto_y.setChecked(False)
    preview._y_min.setValue(0)
    preview._y_max.setValue(10)
    preview._y_min.setValue(20)  # min > max
    assert preview.axes.get_ylim() == (0, 10)


def test_auto_back_on_rescales(preview: SpectrumPlotPreview) -> None:
    preview.append(DIM)
    preview._auto_y.setChecked(False)
    preview._y_min.setValue(0)
    preview._y_max.setValue(10)
    preview._auto_y.setChecked(True)
    assert not preview._y_min.isEnabled()
    preview.append(BRIGHT)
    assert preview.axes.get_ylim()[1] >= 1000


def _hover(preview: SpectrumPlotPreview, x: float, y: float) -> None:
    """Simulate moving the mouse to data coordinates (x, y)."""
    preview.canvas.draw()
    px, py = preview.axes.transData.transform((x, y))
    event = MouseEvent("motion_notify_event", preview.canvas, px, py)
    preview.canvas.callbacks.process("motion_notify_event", event)


def test_cursor_off_by_default(preview: SpectrumPlotPreview) -> None:
    preview.append(DIM)
    _hover(preview, 10, 20)
    assert preview._cursor is None


def _peak(center: float, height: float = 1000.0) -> np.ndarray:
    """One-row frame, pixels 0..199, with a parabolic peak at `center`."""
    x = np.arange(200, dtype=float)
    return np.maximum(height - (x - center) ** 2, 0)[None, :]


def test_cursor_snaps_to_peak_and_follows_it(preview: SpectrumPlotPreview) -> None:
    preview.append(_peak(100))
    preview._cursor_box.setChecked(True)
    _hover(preview, 102, 996)  # on the line, just beside the top of the peak

    assert preview._cursor is not None
    (sel,) = preview._cursor.selections
    vline, hline, readout = sel.extras[-3:]
    # snapped to the highest point nearby: the top of the peak
    assert list(vline.get_xdata()) == [100, 100]
    assert list(hline.get_ydata()) == [1000, 1000]
    assert readout.get_text() == "x =    100 px\ny =    1000.0"
    # the crosshair spans the whole plot (axes coordinates 0..1)
    assert list(vline.get_ydata()) == [0, 1]
    assert list(hline.get_xdata()) == [0, 1]
    # mplcursors' own label (which moves with the point) is hidden
    assert not sel.annotation.get_visible()

    # the crosshair doesn't stretch the auto-scaled X range past the data
    preview.canvas.draw()
    assert preview.axes.get_xlim()[0] > -15

    # the peak drifts and grows in the next frame: the cursor stays on top of it,
    # and the readout box stays in the same corner
    preview.append(_peak(102, height=1500))
    assert list(vline.get_xdata()) == [102, 102]
    assert list(hline.get_ydata()) == [1500, 1500]
    assert readout.get_position() == (0.02, 0.97)
    assert readout.get_transform() == preview.axes.transAxes

    # unticking removes the cursor, its crosshair and the readout
    preview._cursor_box.setChecked(False)
    assert preview._cursor is None
    assert vline not in preview.axes.lines
    assert hline not in preview.axes.lines
    assert readout not in preview.axes.texts


def test_x_unit_follows_calibration(preview: SpectrumPlotPreview) -> None:
    preview.append(DIM)  # 50 pixels: no calibration applies
    assert preview._x_min.suffix() == " px"
    if preview._wavelengths is not None:
        preview.append(np.ones((1, preview._wavelengths.size)))
        assert preview._x_min.suffix() == " nm"
