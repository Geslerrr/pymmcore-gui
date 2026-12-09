from pymmcore_plus import CMMCorePlus

from pymmcore_gui._qt.QtWidgets import QMainWindow, QMenu

# from .CustomWidgets.<widget name> import add_menu_entry as <your function name>
from pymmcore_gui.widgets.CustomWidgets.average_pixel_value import (
    add_menu_entry as average_pixel,
)
from pymmcore_gui.widgets.CustomWidgets.stage_sweep import add_menu_entry as stage_sweep


class CustomMenu(QMenu):
    def __init__(
        self,
        mmc: CMMCorePlus,
        parent: QMainWindow,
    ):
        super().__init__("Custom Menu", parent)

        self._mmc = mmc
        self._window = parent

        # Get the shared log window from the main window
        log = parent.custom_log

        # <your function name>(self, mmc, log)
        average_pixel(self, mmc, log)
        stage_sweep(self, mmc, log)
