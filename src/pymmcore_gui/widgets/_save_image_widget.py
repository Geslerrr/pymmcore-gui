from __future__ import annotations

from typing import TYPE_CHECKING

from pymmcore_gui._image_export import save_tif_and_png
from pymmcore_gui._qt.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QWidget,
)

if TYPE_CHECKING:
    from pymmcore_plus import CMMCorePlus


class SaveImageWidget(QWidget):
    def __init__(
        self,
        mmcore: CMMCorePlus,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)

        self._mmc = mmcore

        self.save_button = QPushButton("Save Current Image")
        self.status_label = QLabel("")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(6)

        layout.addWidget(self.save_button)
        layout.addWidget(self.status_label)

        self.save_button.clicked.connect(self.save_current_image)

    def save_current_image(self) -> None:
        try:
            image = self._mmc.getImage()

            if image is None:
                QMessageBox.warning(
                    self,
                    "No image",
                    "There is no image available to save.",
                )
                return

            filename, _ = QFileDialog.getSaveFileName(
                self,
                "Save image (TIFF for analysis + PNG for viewing)",
                "image.tif",
                "TIFF + PNG (*.tif *.png)",
            )

            if not filename:
                return

            # Raw values go in the .tif; a stretched 8-bit copy goes in the .png
            tif_path, png_path = save_tif_and_png(image, filename)

            self.status_label.setText(f"Saved: {tif_path.name} + {png_path.name}")

        except Exception as e:
            QMessageBox.critical(
                self,
                "Image saving error",
                str(e),
            )
