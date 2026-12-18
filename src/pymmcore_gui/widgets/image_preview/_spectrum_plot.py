from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import matplotlib as mpl

mpl.use("Qt5Agg")
import mplcursors  # type: ignore[import-untyped]
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.ticker import (
    FormatStrFormatter,
    LogFormatterSciNotation,
    NullFormatter,
    ScalarFormatter,
)
from superqt.utils import create_worker

from pymmcore_gui._qt.QtCore import QTimer
from pymmcore_gui._qt.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from pymmcore_gui._settings import Settings
from pymmcore_gui._wavelength_calibration import (
    camera_corrects,
    sensitivity_table,
    wavelength_axis,
)

from ._preview_base import ImagePreviewBase

if TYPE_CHECKING:
    from pymmcore_plus import CMMCorePlus

logger = logging.getLogger(__name__)

COLOR = "xkcd:light grey"
Y_AXIS_DECIMAL_PLACES = 1
mpl.rcParams["text.color"] = COLOR
mpl.rcParams["axes.labelcolor"] = COLOR
mpl.rcParams["xtick.color"] = COLOR
mpl.rcParams["ytick.color"] = COLOR

# Colors of the locked cursors (one per slot, at most 5 locked cursors)
LOCK_COLORS = (
    "xkcd:orange",
    "xkcd:bright green",
    "xkcd:hot pink",
    "xkcd:yellow",
    "xkcd:lavender",
)


@dataclass
class _LockedCursor:
    """A cursor fixed at one x position; its y follows the live signal."""

    x: float
    slot: int  # 0..4: picks the color and the readout box position
    vline: Any  # matplotlib Line2D
    hline: Any  # matplotlib Line2D
    label: Any  # matplotlib Annotation (the colored readout box)

    def remove(self) -> None:
        for artist in (self.vline, self.hline, self.label):
            artist.remove()


class SpectrumPlotPreview(ImagePreviewBase):
    """Live line plot preview for a one-row camera such as a spectrometer."""

    def __init__(
        self,
        mmcore: CMMCorePlus,
        parent: QWidget | None = None,
        *,
        use_with_mda: bool = True,
    ) -> None:
        super().__init__(parent, mmcore, use_with_mda=use_with_mda)
        default_bg_color = "xkcd:dark grey"
        self.figure = Figure(facecolor=default_bg_color)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.axes = self.figure.add_subplot(111)
        # Keep the left and bottom margins for axis labels and ticks, while using
        # the otherwise empty space at the top and right for the spectrum itself.
        self.figure.subplots_adjust(left=0.10, right=0.99, top=0.985)
        self.axes.set_facecolor(default_bg_color)
        self.axes.set_xlabel("Pixel")
        self.axes.set_ylabel("Intensity")
        self.axes.grid(True, alpha=0.25)
        (self._line,) = self.axes.plot([], [], linewidth=0.7)
        self._accumulation_number = Settings.instance().accumulation_number
        self._spectra: deque[np.ndarray] = deque()
        self._spectrum_sum: np.ndarray | None = None
        self._wavelengths: np.ndarray | None = None
        self._sensitivity: np.ndarray | None = None
        self._camera_corrects = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas)
        # Axis range controls, one row per axis (X above Y): "Auto" follows the
        # data; unticked, the min/max boxes set the visible range and new frames
        # no longer rescale that axis.
        self._auto_x = QCheckBox("Auto X", self)
        self._x_min, self._x_max = self._make_range_pair()
        self._auto_y = QCheckBox("Auto Y", self)
        self._y_min, self._y_max = self._make_range_pair()
        rows = []
        for auto, lo, hi in (
            (self._auto_x, self._x_min, self._x_max),
            (self._auto_y, self._y_min, self._y_max),
        ):
            auto.setChecked(True)
            lo.setEnabled(False)
            hi.setEnabled(False)
            row = QHBoxLayout()
            row.addWidget(auto)
            row.addWidget(lo)
            row.addWidget(QLabel("to", self))
            row.addWidget(hi)
            row.addStretch()
            rows.append(row)
            layout.addLayout(row)
        self._auto_x.toggled.connect(lambda on: self._on_auto_toggled("x", on))
        self._auto_y.toggled.connect(lambda on: self._on_auto_toggled("y", on))
        for box in (self._x_min, self._x_max, self._y_min, self._y_max):
            box.valueChanged.connect(self._on_range_edited)
        self._set_x_unit(calibrated=False)

        # Corrections of the CCT11 and the CCS100 (X row)
        self._dark = QCheckBox(self.DARK_TEXT, self)
        self._dark.setToolTip("Subtract a dark spectrum, recorded when you tick this")
        self._dark.clicked.connect(self._on_dark_clicked)
        rows[0].addWidget(self._dark)
        self._intensity = QCheckBox("Intensity correction", self)
        self._intensity.clicked.connect(self._on_intensity_clicked)
        rows[0].addWidget(self._intensity)
        # Messages about the camera, in the middle of the upper edge of the plot
        self._overexposed = False
        self._message = self.axes.text(
            0.5,
            0.97,
            "",
            transform=self.axes.transAxes,
            ha="center",
            va="top",
            color="xkcd:light red",
            weight="bold",
        )
        self._dark_ended_timer = QTimer(self)
        self._dark_ended_timer.setSingleShot(True)
        self._dark_ended_timer.setInterval(10_000)
        self._dark_ended_timer.timeout.connect(self._show_messages)

        # Data-reading cursor (right end of the X row): when ticked, hovering the
        # plot shows a crosshair over the whole plot at the nearest data point,
        # with its x/y values.
        self._cursor: mplcursors.Cursor | None = None
        self._cursor_box = QCheckBox("Cursor", self)
        self._cursor_box.toggled.connect(self._on_cursor_toggled)
        rows[0].addWidget(self._cursor_box)
        # Right-click with the cursor on locks it at that x (up to 5, each with its
        # own color); right-click next to a locked one or on its box removes it.
        self._locked: list[_LockedCursor] = []
        self.canvas.mpl_connect("button_press_event", self._on_canvas_click)

        # Log scale for the intensity axis (Y row)
        self._log_y = QCheckBox("Log Y", self)
        self._log_y.toggled.connect(self._on_log_toggled)
        rows[1].addWidget(self._log_y)

        # Scientific notation for the Y tick labels (off by default; turned on and
        # off together with Log Y): 1.2e+03 on a linear axis, 10^3 on a log axis.
        # Off: plain numbers (1200, 1000).
        self._sci_y = QCheckBox("Sci Y", self)
        self._sci_y.toggled.connect(self._on_sci_toggled)
        rows[1].addWidget(self._sci_y)
        self._apply_y_format()

        # Save button at the right end of the Y row
        self._save_button = QPushButton("Save spectrum…", self)
        self._save_button.setEnabled(False)
        self._save_button.clicked.connect(self._save_spectrum)
        rows[1].addWidget(self._save_button)

        self._on_camera_changed()

    def append(self, data: np.ndarray) -> None:
        """Add one CCD row to the active accumulation and update the plot."""
        self.append_many([data])

    def append_many(self, data: list[np.ndarray]) -> None:
        """Accumulate every pending CCD row, then redraw their rolling sum."""
        configured_number = max(1, Settings.instance().accumulation_number)
        if configured_number != self._accumulation_number:
            self._accumulation_number = configured_number
            self._spectra.clear()
            self._spectrum_sum = None

        for image in data:
            row = np.asarray(image).squeeze()
            if row.ndim == 0:
                row = row.reshape(1)
            elif row.ndim > 1:
                row = row[0].reshape(-1)

            row = np.asarray(row, dtype=np.float64)
            if self._spectrum_sum is not None and row.size != self._spectrum_sum.size:
                self._spectra.clear()
                self._spectrum_sum = None
            if len(self._spectra) >= self._accumulation_number:
                expired = self._spectra.popleft()
                if self._spectrum_sum is not None:
                    self._spectrum_sum -= expired
            self._spectra.append(row)
            if self._spectrum_sum is None:
                self._spectrum_sum = row.copy()
            else:
                self._spectrum_sum += row

        self._show_spectrum()

    def _show_spectrum(self) -> None:
        """Draw the accumulated spectrum, with the intensity correction if it is on."""
        spectrum = self._spectrum_sum
        if spectrum is None:
            return
        factors = self._sensitivity if self._intensity.isChecked() else None
        if factors is not None and factors.size == spectrum.size:
            spectrum = spectrum * factors
            self.axes.set_ylabel("Corrected intensity")
        else:
            self.axes.set_ylabel(
                "Corrected intensity" if self._camera_corrects else "Intensity"
            )
        x = self._x_axis(spectrum.size)
        self._line.set_data(x, spectrum)
        self._save_button.setEnabled(True)
        calibrated = (
            self._wavelengths is not None and self._wavelengths.size == spectrum.size
        )
        self.axes.set_xlabel("Wavelength (nm)" if calibrated else "Pixel")
        self._set_x_unit(calibrated)
        self._refresh_cursor()  # before relim, so old crosshairs can't skew scaling
        self.axes.relim()
        self.axes.autoscale_view(scalex=self._auto_x.isChecked(), scaley=False)
        if self._auto_y.isChecked():
            self._auto_scale_y()
        self._apply_manual_limits()
        self._redraw()

    def _on_streaming_start(self) -> None:
        """Start a fresh accumulation for each finite or continuous sequence."""
        self._accumulation_number = max(1, Settings.instance().accumulation_number)
        self._spectra.clear()
        self._spectrum_sum = None
        super()._on_streaming_start()

    # ------------------- corrections and camera messages -------------------

    DARK_TEXT = "Dark correction"

    def _camera_has(self, prop: str) -> bool:
        if (core := self._mmc) is None or not (camera := core.getCameraDevice()):
            return False
        return bool(core.hasProperty(camera, prop))

    def _on_camera_changed(self) -> None:
        """Read the calibration and the state of the current camera."""
        if (core := self._mmc) is None:
            return
        self._wavelengths = self._sensitivity = None
        try:
            self._wavelengths = wavelength_axis(core)
        except (OSError, ValueError) as exc:
            # The live preview keeps working on a pixel axis.
            logger.warning("Wavelength calibration unavailable: %s", exc)
        try:
            self._sensitivity = sensitivity_table(core)
        except ValueError as exc:
            logger.warning("Intensity correction unavailable: %s", exc)

        self._intensity.setEnabled(self._sensitivity is not None)
        self._intensity.setToolTip(
            "Multiply by the factory correction for the sensitivity of each pixel"
            if self._sensitivity is not None
            else "There is no table for this spectrometer yet.\n"
            "scripts/save_sensitivity.py reads it from the spectrometer."
        )
        if self._sensitivity is None:
            self._intensity.setChecked(False)
        was_corrected, self._camera_corrects = (
            self._camera_corrects,
            camera_corrects(core),
        )
        if self._camera_corrects:
            self._intensity.setChecked(True)
            self._intensity.setToolTip(
                "The camera corrects its spectra (property AmplitudeCorrection)"
            )
        elif was_corrected:
            self._intensity.setChecked(False)

        def state(prop: str) -> str:
            if not self._camera_has(prop):
                return ""
            return str(core.getProperty(core.getCameraDevice(), prop))

        dark = state("DarkCorrection")
        self._dark.setEnabled(bool(dark))
        self._dark.setChecked(dark == "On")
        self._overexposed = state("Overexposed") == "1"
        self._show_messages()

    def _on_dark_clicked(self, on: bool) -> None:
        if (core := self._mmc) is None:
            return
        camera = core.getCameraDevice()
        if not on or self._camera_has("InternalShutter"):
            core.setProperty(camera, "DarkCorrection", "On" if on else "Off")
            return

        # The light must be off while the CCS100 records its dark spectrum.
        source = Settings.instance().pl_map_parameters.get("excitation_device", "")
        if source not in core.getLoadedDevices():
            source = ""
            answer = QMessageBox.information(
                self,
                "Dark correction",
                "Block the light to the spectrometer, then click OK.\n\nThis happens "
                "automatically if you choose the excitation device in PL mapping.",
                QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Ok:
                self._dark.setChecked(False)
                return

        from pymmcore_gui.widgets.CustomWidgets._pl_mapping import record_dark_spectrum

        self._dark.setEnabled(False)
        self._dark.setText("Recording dark spectrum…")
        worker = create_worker(record_dark_spectrum, core, camera, source)
        worker.returned.connect(self._on_dark_recorded)
        worker.start()

    def _on_dark_recorded(self, error: str) -> None:
        self._dark.setText(self.DARK_TEXT)
        self._on_camera_changed()
        if error:
            QMessageBox.warning(self, "Dark correction", error)

    def _on_dark_correction_changed(self, on: bool) -> None:
        # The CCS100 ends it by itself, because a dark spectrum only fits one exposure.
        if self._dark.isChecked() and not on:
            self._dark_ended_timer.start()
        elif on:
            self._dark_ended_timer.stop()
        self._dark.setChecked(on)
        if (
            not on
            and self._camera_has("InternalShutter")
            and not self._camera_corrects  # it subtracts the dark level by itself
        ):
            self._intensity.setChecked(False)  # see _on_intensity_clicked
        # don't add up spectra with and without dark correction
        self._spectra.clear()
        self._spectrum_sum = None
        self._show_messages()

    def _on_intensity_clicked(self, on: bool) -> None:
        # The dark level must not be multiplied. The driver of the CCS100 subtracts it,
        # the CCT11 needs the dark correction for this.
        needs_dark = self._camera_has("InternalShutter") and not self._dark.isChecked()
        if on and needs_dark:
            self._dark.setChecked(True)
            self._on_dark_clicked(True)
        self._show_spectrum()
        if self._auto_y.isChecked():
            self._auto_scale_y(force=True)
            self._redraw()

    def _show_messages(self) -> None:
        lines = []
        if self._overexposed:
            lines.append("Overexposed for more than 2 s")
        if self._dark_ended_timer.isActive():
            lines.append("Dark correction is off. Record it again for a new exposure")
        self._message.set_text("\n".join(lines))
        self._redraw()

    # Auto Y: keep the Y range while the data maximum sits within this band of the
    # visible range; otherwise rescale so the maximum lands at Y_TARGET.
    Y_HOLD_BAND = (0.50, 0.95)
    Y_TARGET = 0.75

    def _auto_scale_y(self, force: bool = False) -> None:
        """Hold the Y range, or rescale so the data maximum sits at 75% of it.

        The range is held while the data maximum is between 50% and 95% of the
        visible Y range (and the data minimum is still visible). Otherwise the
        bottom goes just below the data minimum and the top is placed so the
        maximum is at 75%. With Log Y on, the fractions are taken on the log axis.
        """
        ys = np.asarray(self._line.get_ydata(), dtype=float)
        ys = ys[np.isfinite(ys)]
        log = self._log_y.isChecked()
        if log:
            ys = ys[ys > 0]  # zero and negative values can't be shown on a log axis
        if ys.size == 0:
            return
        to_axis = np.log10 if log else (lambda v: v)
        lo, hi = to_axis(ys.min()), to_axis(ys.max())

        bottom, top = self.axes.get_ylim()
        if not force and (not log or bottom > 0):
            b, t = to_axis(bottom), to_axis(top)
            if t > b:
                frac = (hi - b) / (t - b)
                low, high = self.Y_HOLD_BAND
                if lo >= b and low <= frac <= high:
                    return  # hold the current range

        span = (hi - lo) or (1.0 if log else (abs(hi) or 1.0))  # flat data
        new_b = lo - 0.05 * span  # small gap under the minimum
        new_t = new_b + (hi - new_b) / self.Y_TARGET
        if log:
            new_b, new_t = 10.0**new_b, 10.0**new_t
        self.axes.set_ylim(new_b, new_t)

    def _on_log_toggled(self, on: bool) -> None:
        self.axes.set_yscale("log" if on else "linear")
        # Sci Y follows Log Y: on with a log axis, off with a linear one. The user
        # can still change it afterwards; the next Log Y toggle sets it again.
        self._sci_y.blockSignals(True)
        self._sci_y.setChecked(on)
        self._sci_y.blockSignals(False)
        self._apply_y_format()  # changing the scale resets the tick formatters
        if self._auto_y.isChecked():
            self._auto_scale_y(force=True)
        else:
            self._apply_manual_limits()
        self._redraw()

    def _on_sci_toggled(self, _on: bool) -> None:
        self._apply_y_format()
        self._redraw()

    def _apply_y_format(self) -> None:
        """Set the Y tick labels to scientific or plain, for the current scale."""
        yaxis = self.axes.yaxis
        sci = self._sci_y.isChecked()
        if self._log_y.isChecked():
            if sci:  # matplotlib's log default: 10^3
                yaxis.set_major_formatter(LogFormatterSciNotation())
                yaxis.set_minor_formatter(LogFormatterSciNotation(labelOnlyBase=False))
            else:  # 1000, with no labels on the minor ticks
                yaxis.set_major_formatter(self._plain_formatter())
                yaxis.set_minor_formatter(NullFormatter())
        elif sci:
            yaxis.set_major_formatter(FormatStrFormatter(f"%.{Y_AXIS_DECIMAL_PLACES}e"))
        else:
            yaxis.set_major_formatter(self._plain_formatter())

    @staticmethod
    def _plain_formatter() -> ScalarFormatter:
        """Plain numbers: no scientific notation and no offset."""
        formatter = ScalarFormatter()
        formatter.set_scientific(False)
        formatter.set_useOffset(False)
        return formatter

    def _redraw(self) -> None:
        self.canvas.draw_idle()  # type: ignore[no-untyped-call]

    # ------------------------- data-reading cursor -------------------------

    def _on_cursor_toggled(self, on: bool) -> None:
        if on and self._cursor is None:
            cursor = mplcursors.cursor(self._line, hover=mplcursors.HoverMode.Transient)
            cursor.connect("add", self._on_cursor_add)
            self._cursor = cursor
        elif not on and self._cursor is not None:
            self._cursor.remove()  # also removes the crosshair lines
            self._cursor = None
            for locked in self._locked:  # locked cursors go with it
                locked.remove()
            self._locked.clear()
        self._redraw()

    # ---------------------------- locked cursors ----------------------------

    MAX_LOCKED = len(LOCK_COLORS)
    # A right-click this close (screen pixels, left/right) to a locked cursor's
    # vertical line removes it.
    UNLOCK_RADIUS_PX = 10

    def _on_canvas_click(self, event: Any) -> None:
        """Right-click: remove the locked cursor clicked on, or lock a new one."""
        if event.button != 3 or self._cursor is None:
            return
        for locked in self._locked:  # on a readout box
            if locked.label.contains(event)[0]:
                self._unlock(locked)
                return
        if event.inaxes is not self.axes or event.xdata is None:
            return
        for locked in self._locked:  # right next to its vertical line
            line_x = self.axes.transData.transform((locked.x, 1.0))[0]
            if abs(line_x - event.x) <= self.UNLOCK_RADIUS_PX:
                self._unlock(locked)
                return
        if len(self._locked) >= self.MAX_LOCKED:
            return
        # Lock where the hover cursor is shown (it sits on the nearby peak)
        if self._cursor.selections:
            x_target = float(self._cursor.selections[-1].annotation.xy[0])
        else:
            x_target = float(event.xdata)
        point = self._peak_near(x_target)
        if point is not None:
            self._lock(point)
        self._redraw()

    def _lock(self, point: tuple[float, float]) -> None:
        used = {locked.slot for locked in self._locked}
        slot = min(set(range(self.MAX_LOCKED)) - used)
        color = LOCK_COLORS[slot]
        x, y = point
        # Created at the data point: autoscaling counts these lines as data.
        vline = self.axes.axvline(x, color=color, lw=1.0, ls="--")
        hline = self.axes.axhline(y, color=color, lw=1.0, ls="--")
        # Readout boxes stack in the top-right corner, one row per slot.
        label = self.axes.annotate(
            "",
            xy=(0.98, 0.97),
            xycoords="axes fraction",
            xytext=(0, -22 * slot),
            textcoords="offset points",
            ha="right",
            va="top",
            family="monospace",
            color=color,
            bbox={
                "boxstyle": "round",
                "facecolor": "xkcd:dark grey",
                "edgecolor": color,
                "alpha": 0.9,
            },
        )
        locked = _LockedCursor(x=x, slot=slot, vline=vline, hline=hline, label=label)
        self._locked.append(locked)
        self._update_locked(locked)

    def _unlock(self, locked: _LockedCursor) -> None:
        locked.remove()
        self._locked.remove(locked)
        self._redraw()

    def _update_locked(self, locked: _LockedCursor) -> None:
        """Read the signal at the locked x (x stays fixed, y follows the data)."""
        xs, ys = (np.asarray(v, dtype=float) for v in self._line.get_data())
        if xs.size == 0:
            return
        i = int(np.argmin(np.abs(xs - locked.x)))
        y = float(ys[i])
        locked.vline.set_xdata([locked.x, locked.x])
        locked.hline.set_ydata([y, y])
        n = locked.slot + 1
        if self.axes.get_xlabel().startswith("Wavelength"):
            locked.label.set_text(f"{n}: x = {locked.x:9.2f} nm  y = {y:9.1f}")
        else:
            locked.label.set_text(f"{n}: x = {locked.x:6.0f} px  y = {y:9.1f}")

    # The cursor snaps to the highest data point within this many screen pixels
    # (left/right) of the mouse, so it sits on a peak instead of beside it.
    CURSOR_WINDOW_PX = 10

    def _on_cursor_add(self, sel: mplcursors.Selection) -> None:
        """Snap a new selection to the nearby peak; draw crosshair and readout."""
        point = self._peak_near(float(sel.target[0]))
        if point is None:
            return
        # Created at the data point itself: matplotlib counts these lines as data
        # when autoscaling, so they must never sit outside the spectrum.
        x, y = point
        sel.extras.append(self.axes.axvline(x, color=COLOR, lw=0.8, ls="--"))
        sel.extras.append(self.axes.axhline(y, color=COLOR, lw=0.8, ls="--"))
        # The readout sits in a fixed corner with a fixed-width font, so it doesn't
        # jump around while frames arrive. mplcursors' own label is hidden.
        sel.extras.append(
            self.axes.text(
                0.02,
                0.97,
                "",
                transform=self.axes.transAxes,
                ha="left",
                va="top",
                family="monospace",
                color=COLOR,
                bbox={
                    "boxstyle": "round",
                    "facecolor": "xkcd:dark grey",
                    "edgecolor": COLOR,
                    "alpha": 0.9,
                },
            )
        )
        sel.annotation.set_visible(False)
        self._place_selection(sel, x)

    def _refresh_cursor(self) -> None:
        """On a new frame: update locked cursors, keep the hover one on its peak."""
        for locked in self._locked:
            self._update_locked(locked)
        if self._cursor is None:
            return
        for sel in self._cursor.selections:
            self._place_selection(sel, sel.annotation.xy[0])

    def _peak_near(self, x_target: float) -> tuple[float, float] | None:
        """Return the highest data point within CURSOR_WINDOW_PX of `x_target`."""
        xs, ys = (np.asarray(v, dtype=float) for v in self._line.get_data())
        if xs.size == 0:
            return None
        # compare in screen pixels (y=1 is valid on both linear and log axes)
        to_screen = self.axes.transData.transform
        screen_x = to_screen(np.column_stack([xs, np.ones_like(xs)]))[:, 0]
        target_x = to_screen((x_target, 1.0))[0]
        near = np.flatnonzero(np.abs(screen_x - target_x) <= self.CURSOR_WINDOW_PX)
        if near.size == 0:  # zoomed far in: just take the closest point
            near = np.array([int(np.argmin(np.abs(xs - x_target)))])
        i = int(near[np.argmax(np.nan_to_num(ys[near], nan=-np.inf))])
        return float(xs[i]), float(ys[i])

    def _place_selection(self, sel: mplcursors.Selection, x_target: float) -> None:
        point = self._peak_near(x_target)
        if point is None or len(sel.extras) < 3:
            return
        x, y = point
        sel.annotation.xy = (x, y)  # remembers the x for the next frame
        vline, hline, readout = sel.extras[-3:]
        vline.set_xdata([x, x])
        hline.set_ydata([y, y])
        if self.axes.get_xlabel().startswith("Wavelength"):
            readout.set_text(f"x = {x:9.2f} nm\ny = {y:9.1f}")
        else:
            readout.set_text(f"x = {x:6.0f} px\ny = {y:9.1f}")

    # ----------------------- axis range controls -----------------------

    def _make_range_pair(self) -> tuple[QDoubleSpinBox, QDoubleSpinBox]:
        """Create the min and max boxes for one axis."""
        boxes = []
        for _ in range(2):
            box = QDoubleSpinBox(self)
            box.setRange(-1e9, 1e9)
            box.setDecimals(1)
            box.setKeyboardTracking(False)  # apply when Enter is pressed
            box.setMaximumWidth(110)  # the 1e9 range would otherwise size it wide
            boxes.append(box)
        return boxes[0], boxes[1]

    def _range_boxes(
        self, axis: Literal["x", "y"]
    ) -> tuple[QDoubleSpinBox, QDoubleSpinBox]:
        if axis == "x":
            return self._x_min, self._x_max
        return self._y_min, self._y_max

    def _on_auto_toggled(self, axis: Literal["x", "y"], auto: bool) -> None:
        lo, hi = self._range_boxes(axis)
        lo.setEnabled(not auto)
        hi.setEnabled(not auto)
        if auto and axis == "x":
            # Re-enable autoscaling for this axis and fit it to the data.
            self.axes.relim()
            self.axes.autoscale(enable=True, axis="x")
        elif auto:
            self._auto_scale_y(force=True)
        else:
            # Start from what is on screen, so the view doesn't jump.
            limits = self.axes.get_xlim() if axis == "x" else self.axes.get_ylim()
            self._set_spin_pair(lo, hi, limits)
            self._apply_manual_limits()
        self._redraw()

    def _on_range_edited(self, *_: object) -> None:
        self._apply_manual_limits()
        self._redraw()

    def _apply_manual_limits(self) -> None:
        """Apply the min/max boxes to each axis whose Auto box is unticked."""
        if not self._auto_x.isChecked() and self._x_min.value() < self._x_max.value():
            self.axes.set_xlim(self._x_min.value(), self._x_max.value())
        y_lo, y_hi = self._y_min.value(), self._y_max.value()
        log_ok = not self._log_y.isChecked() or y_lo > 0  # log axis needs min > 0
        if not self._auto_y.isChecked() and y_lo < y_hi and log_ok:
            self.axes.set_ylim(y_lo, y_hi)
        # min >= max (or min <= 0 on a log axis): ignored, the axis keeps its range

    @staticmethod
    def _set_spin_pair(
        lo: QDoubleSpinBox, hi: QDoubleSpinBox, limits: tuple[float, float]
    ) -> None:
        for box, value in zip((lo, hi), limits, strict=True):
            box.blockSignals(True)
            box.setValue(value)
            box.blockSignals(False)

    def _set_x_unit(self, calibrated: bool) -> None:
        suffix = " nm" if calibrated else " px"
        if self._x_min.suffix() != suffix:
            self._x_min.setSuffix(suffix)
            self._x_max.setSuffix(suffix)

    def _x_axis(self, size: int) -> np.ndarray:
        if self._wavelengths is not None and self._wavelengths.size == size:
            return self._wavelengths
        return np.arange(size)

    def _save_spectrum(self) -> None:
        """Save the currently displayed spectrum as CSV data or a PNG plot."""
        filters = "CSV files (*.csv);;PNG images (*.png)"
        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Save spectrum",
            "spectrum.csv",
            filters,
        )
        if not path:
            return

        extension = ".png" if "PNG" in selected_filter else ".csv"
        destination = Path(path)
        if destination.suffix.casefold() != extension:
            destination = destination.with_suffix(extension)

        if extension == ".png":
            self.figure.savefig(
                destination, format="png", facecolor=self.figure.get_facecolor()
            )
            return

        x, intensity = self._line.get_data()
        x_label = self.axes.get_xlabel()
        x_header = "wavelength_nm" if x_label == "Wavelength (nm)" else "pixel"
        corrected = self.axes.get_ylabel().startswith("Corrected")
        y_header = "corrected_intensity" if corrected else "intensity"
        np.savetxt(
            destination,
            np.column_stack((x, intensity)),
            delimiter=",",
            header=f"{x_header},{y_header}",
            comments="",
        )

    def _on_system_config_loaded(self) -> None:
        self._on_camera_changed()

    def _on_property_changed(self, dev: str, prop: str, value: str) -> None:
        if (core := self._mmc) is None:
            return
        if (dev, prop) == ("Core", "Camera"):
            self._on_camera_changed()
        elif dev != core.getCameraDevice():
            return
        elif prop == "Overexposed":
            self._overexposed = value == "1"
            self._show_messages()
        elif prop == "DarkCorrection":
            self._on_dark_correction_changed(value == "On")
        elif prop == "AmplitudeCorrection":
            # don't add up spectra with and without correction
            self._spectra.clear()
            self._spectrum_sum = None
            self._on_camera_changed()
