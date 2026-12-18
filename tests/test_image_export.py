from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import tifffile
from PIL import Image

from pymmcore_gui._image_export import (
    save_normalized_png,
    save_tif_and_png,
    to_8bit_for_viewing,
)
from pymmcore_gui._qt.QtWidgets import QFileDialog, QMessageBox
from pymmcore_gui.widgets._save_image_widget import SaveImageWidget

if TYPE_CHECKING:
    from pathlib import Path

    from pymmcore_plus import CMMCorePlus
    from pytest import MonkeyPatch
    from pytestqt.qtbot import QtBot


def test_tif_keeps_raw_values_and_png_is_stretched(tmp_path: Path) -> None:
    # 12-bit camera data: tops out at 4095 of the uint16 range
    image = np.array([[100, 1000], [2000, 4095]], dtype=np.uint16)
    tif_path, png_path = save_tif_and_png(image, tmp_path / "frame.tif")

    assert (tif_path.name, png_path.name) == ("frame.tif", "frame.png")
    raw = tifffile.imread(tif_path)
    assert raw.dtype == np.uint16
    np.testing.assert_array_equal(raw, image)

    view = np.asarray(Image.open(png_path))
    assert view.dtype == np.uint8
    assert (view.min(), view.max()) == (0, 255)


def test_extensions_are_normalised_and_other_dots_kept(tmp_path: Path) -> None:
    image = np.zeros((2, 2), dtype=np.uint16)
    for name in ("frame", "frame.png", "frame.TIFF"):
        tif_path, png_path = save_tif_and_png(image, tmp_path / name)
        assert (tif_path.name, png_path.name) == ("frame.tif", "frame.png")

    tif_path, png_path = save_tif_and_png(image, tmp_path / "z_1.5um")
    assert (tif_path.name, png_path.name) == ("z_1.5um.tif", "z_1.5um.png")


def test_normalized_png_uses_fixed_scale(tmp_path: Path) -> None:
    # 0 -> black, 4095 -> white, values above the range are clipped to white
    image = np.array([[0, 1000], [4095, 5000]], dtype=np.uint16)
    png_path = save_normalized_png(image, tmp_path / "step_000.tif", 4095)

    assert png_path.name == "step_000_normalized.png"
    view = np.asarray(Image.open(png_path))
    np.testing.assert_array_equal(view, [[0, 62], [255, 255]])


def test_flat_image_gives_black_view() -> None:
    view = to_8bit_for_viewing(np.full((3, 3), 7, dtype=np.uint16))
    assert view.dtype == np.uint8
    assert not view.any()


def test_save_button_writes_tif_and_png(
    qtbot: QtBot, tmp_path: Path, mmcore: CMMCorePlus, monkeypatch: MonkeyPatch
) -> None:
    widget = SaveImageWidget(mmcore)
    qtbot.addWidget(widget)
    mmcore.snap()

    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", lambda *_, **__: (str(tmp_path / "snap"), "")
    )

    def _fail(*args: object) -> None:
        raise AssertionError(f"error dialog shown: {args[2:]}")

    monkeypatch.setattr(QMessageBox, "critical", _fail)

    widget.save_current_image()

    np.testing.assert_array_equal(
        tifffile.imread(tmp_path / "snap.tif"), mmcore.getImage()
    )
    assert (tmp_path / "snap.png").exists()
    assert widget.status_label.text() == "Saved: snap.tif + snap.png"
