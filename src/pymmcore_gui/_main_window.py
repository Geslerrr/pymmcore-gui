from __future__ import annotations

import logging
import sys
from collections.abc import Callable
from contextlib import suppress
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast, overload
from weakref import WeakValueDictionary

from pymmcore_plus import CMMCorePlus
from superqt import QIconifyIcon

from pymmcore_gui._qt.QtAds import CDockManager, CDockWidget, SideBarLocation
from pymmcore_gui._qt.QtCore import Qt
from pymmcore_gui._qt.QtGui import QAction, QCloseEvent, QGuiApplication, QIcon
from pymmcore_gui._qt.QtOpenGLWidgets import QOpenGLWidget
from pymmcore_gui._qt.QtWidgets import (
    QAbstractButton,
    QApplication,
    QDialog,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QStatusBar,
    QToolBar,
    QWidget,
)
from pymmcore_gui.widgets.CustomWidgets._custom_menu import CustomMenu

from ._ndv_viewers import NDVViewersManager
from ._notification_manager import NotificationManager
from ._settings import Settings
from ._stage_guard import (
    StageMoveRefusedError,
    install_stage_guard,
    next_refusal_number,
)
from .actions import CoreAction, QCoreAction, WidgetAction, WidgetActionInfo
from .actions._action_info import ActionInfo
from .widgets._custom_log import CustomLog
from .widgets._toolbars import ExposureTimeToolBar, OCToolBar, SaveImageToolBar

if TYPE_CHECKING:
    from collections.abc import Mapping

    import ndv
    from pymmcore_widgets import (
        CameraRoiWidget,
        ConfigWizard,
        GroupPresetTableWidget,
        InstallWidget,
        MDAWidget,
        PixelConfigurationWidget,
        PropertyBrowser,
    )
    from useq import MDASequence

    from pymmcore_gui.widgets._about_widget import AboutWidget
    from pymmcore_gui.widgets._exception_log import ExceptionLog
    from pymmcore_gui.widgets._mm_console import MMConsole
    from pymmcore_gui.widgets._stage_control import StagesControlWidget
    from pymmcore_gui.widgets.CustomWidgets._pl_mapping import PLMappingWidget

    from ._app import MMQApplication


logger = logging.getLogger("pymmcore_gui")

RESOURCES = Path(__file__).parent / "resources"
ICON = RESOURCES / ("icon.ico" if sys.platform.startswith("win") else "logo.png")


class Menu(str, Enum):
    """Menu names."""

    PYMM_GUI = "pymmcore-gui"
    WINDOW = "Window"
    DEVICE = "Devices"
    HELP = "Help"
    CUSTOM = "Custom"

    def __str__(self) -> str:
        return str(self.value)


class Toolbar(str, Enum):
    """Toolbar names."""

    CAMERA_ACTIONS = "Camera Actions"
    OPTICAL_CONFIGS = "Optical Configs"
    EXPOSURE_TIME = "Exposure Time"
    ACCUMULATION_NUMBER = "Number of Accumulations"
    SAVE_IMAGE = "Save Image"
    WIDGETS = "Widgets"
    SHUTTERS = "Shutters"

    def __str__(self) -> str:
        return str(self.value)


ToolDictValue = list[str | None] | Callable[[CMMCorePlus, "MicroManagerGUI"], QToolBar]
MenuDictValue = list[str | None] | Callable[[CMMCorePlus, "MicroManagerGUI"], QMenu]


def _create_window_menu(mmc: CMMCorePlus, parent: MicroManagerGUI) -> QMenu:
    """
    Create the Window menu, containing all WidgetActions not in other menus.

    This function assumes lazy evaluation, i.e. that all Actions that want to be on
    other menus are already there.
    """
    all_actions = set(ActionInfo.widget_actions())

    # Ignore those already in other menus
    parented_actions: set[str] = set()
    for other_menu in parent.MENUS.values():
        if isinstance(other_menu, list):
            parented_actions.update(str(action) for action in other_menu)
    parentless_actions = all_actions - parented_actions

    # Create a new menu with the remaining parentless actions
    menu = QMenu(Menu.WINDOW.value, parent)
    for action in sorted(parentless_actions):
        menu.addAction(parent.get_action(action))

    # Add custom log windows
    menu.addSeparator()
    log_action = menu.addAction("Custom Log")
    log_action.triggered.connect(parent.show_custom_log)

    return menu


def _release_held_buttons() -> None:
    """Release the buttons that repeat while held down, such as the stage arrows.

    A message box blocks the window, so the mouse release never reaches them: they
    would go on repeating while it is open, and after it is closed.
    """
    for widget in QApplication.allWidgets():
        if (
            isinstance(widget, QAbstractButton)
            and widget.autoRepeat()
            and widget.isDown()
        ):
            widget.setDown(False)  # stops the repeating, without a click


class MicroManagerGUI(QMainWindow):
    """Micro-Manager minimal GUI."""

    # Toolbars are a mapping of strings to either a list of ActionKeys or a callable
    # that takes a CMMCorePlus instance and QMainWindow and returns a QToolBar.
    TOOLBARS: Mapping[str, ToolDictValue] = {
        Toolbar.CAMERA_ACTIONS: [
            CoreAction.SNAP,
            CoreAction.TOGGLE_LIVE,
        ],
        Toolbar.OPTICAL_CONFIGS: OCToolBar,
        Toolbar.EXPOSURE_TIME: ExposureTimeToolBar,
        Toolbar.SAVE_IMAGE: SaveImageToolBar,
        # Toolbar.SHUTTERS: ShuttersToolbar,
        Toolbar.WIDGETS: [
            WidgetAction.CONSOLE,
            WidgetAction.PROP_BROWSER,
            WidgetAction.MDA_WIDGET,
            WidgetAction.STAGE_CONTROL,
            WidgetAction.CAMERA_ROI,
            WidgetAction.PL_MAPPING,
        ],
    }
    # Menus are a mapping of strings to either a list of ActionKeys or a callable
    # that takes a CMMCorePlus instance and QMainWindow and returns a QMenu.
    MENUS: Mapping[str, MenuDictValue] = {
        Menu.PYMM_GUI: [WidgetAction.ABOUT, None, WidgetAction.SETTINGS],
        Menu.WINDOW: _create_window_menu,
        Menu.DEVICE: [
            WidgetAction.PROP_BROWSER,
            WidgetAction.CONFIG_WIZARD,
            None,
            CoreAction.LOAD_CONFIG,
            CoreAction.LOAD_DEMO,
            CoreAction.SAVE_CONFIG,
            None,
            WidgetAction.INSTALL_DEVICES,
        ],
        Menu.HELP: [],
        Menu.CUSTOM: CustomMenu,
    }

    def __init__(self, *, mmcore: CMMCorePlus | None = None) -> None:
        super().__init__()
        self.setWindowTitle("pyMM")
        self.setWindowIcon(QIcon(str(ICON)))
        self.setObjectName("MicroManagerGUI")

        self._custom_log = CustomLog(self)

        # Serves to cache created QAction objects so that they can be re-used
        # when the same action is requested multiple times. This is useful to
        # synchronize the state of actions that may appear in multiple menus or
        # toolbars.
        self._qactions = WeakValueDictionary[str, QAction]()
        # widgets that are associated with a QAction
        self._action_widgets = WeakValueDictionary[str, QWidget]()
        # the wrapping QDockWidget for widgets that are associated with a QAction
        self._dock_widgets = WeakValueDictionary[str, CDockWidget]()

        # get global CMMCorePlus instance
        # NOTE If we create the core, we are responsible for cleaning it up
        self._owns_mmcore = mmcore is None
        self._mmc = install_stage_guard(mmcore or CMMCorePlus.instance())
        self._showing_refused_move = False
        # refusals with a lower number were made before the user last answered
        self._refusals_answered = 0
        # queued, so that a message never opens in the middle of a move
        self._mmc.guard_signals.moveRefused.connect(
            self._on_move_refused, Qt.ConnectionType.QueuedConnection
        )
        self._mmc.events.systemConfigurationLoaded.connect(
            self._on_system_config_loaded
        )
        self._mmc.events.propertyChanged.connect(self._on_property_changed)

        self._viewers_manager = NDVViewersManager(self, self._mmc)
        self._viewers_manager.mdaViewerCreated.connect(self._on_mda_viewer_created)
        self._viewers_manager.previewViewerCreated.connect(self._on_previewer_created)
        self._notification_manager = NotificationManager(self)
        if app := QApplication.instance():
            if hasattr(app, "exceptionRaised"):
                cast("MMQApplication", app).exceptionRaised.connect(self._on_exception)

        # Status bar -----------------------------------------

        self._status_bar = QStatusBar(self)
        self._status_bar.setMaximumHeight(26)
        self.setStatusBar(self._status_bar)

        self.bell_button = QPushButton(QIconifyIcon("codicon:bell"), None)
        self.bell_button.setFixedWidth(20)
        self.bell_button.setFlat(True)  # Make it blend nicely
        self._status_bar.addPermanentWidget(self.bell_button)

        # MENUS ====================================
        # To add menus or menu items, add them to the MENUS dict above

        for name, entry in self.MENUS.items():
            self._add_menubar(name, entry)

        # TOOLBARS =================================
        # To add toolbars or toolbar items, add them to the TOOLBARS dict above

        for name, tb_entry in self.TOOLBARS.items():
            self._add_toolbar(name, tb_entry)

        # LAYOUT ======================================

        # Create the dock manager. Because the parent parameter is a QMainWindow
        # the dock manager registers itself as the central widget.
        # It controls *all* widgets that are owned by the QMainWindow (both those that
        # are docked and floating).
        CDockManager.setConfigFlag(
            CDockManager.eConfigFlag.DockAreaHasCloseButton, False
        )
        CDockManager.setConfigFlag(CDockManager.eConfigFlag.OpaqueSplitterResize, True)
        CDockManager.setAutoHideConfigFlag(
            CDockManager.eAutoHideFlag.AutoHideFeatureEnabled, True
        )
        self.dock_manager = CDockManager(self)
        # Fix: QtAds default stylesheet uses palette(dark) for inactive tab text,
        # which is invisible on Windows dark themes.
        self.dock_manager.setStyleSheet(
            self.dock_manager.styleSheet()
            + "\nads--CDockWidgetTab QLabel { color: palette(placeholder-text); }"
        )

        self._central = CDockWidget(self.dock_manager, "Viewers", self)
        self._central.setFeature(CDockWidget.DockWidgetFeature.NoTab, True)
        blank = QWidget()
        blank.setObjectName("blank")
        blank.setStyleSheet(
            "background-color: qlineargradient("
            "x1: 0, y1: 0, x2: 0, y2: 1, stop: 0 #333, stop: 1 #111);"
        )
        self._central.setWidget(blank)
        self._central_dock_area = self.dock_manager.setCentralWidget(self._central)

        # Adding a QOpenGLWidget (e.g. ndv canvas) to a window that uses raster
        # rendering forces Qt to destroy and recreate the native window with an
        # OpenGL-compatible surface, causing a visible flash. Adding a zero-size
        # QOpenGLWidget before the first show() ensures the window is born with
        # the right surface type, avoiding the flash.
        _gl = QOpenGLWidget(self)
        _gl.setFixedSize(0, 0)
        _gl.close()

    # --------------------- Properties ----------------------
    @property
    def custom_log(self) -> CustomLog:
        return self._custom_log

    @property
    def nm(self) -> NotificationManager:
        """A callable that can be used to show a message in the status bar."""
        return self._notification_manager

    @property
    def mmcore(self) -> CMMCorePlus:
        return self._mmc

    # --------------------- Public methods ----------------------
    # -----------------------------------------------------------

    def show_custom_log(self):
        self._custom_log.show()
        self._custom_log.raise_()
        self._custom_log.activateWindow()

    def get_action(self, key: str, create: bool = True) -> QAction:
        """Create a QAction from this key."""
        if key not in self._qactions:
            if not create:  # pragma: no cover
                raise KeyError(
                    f"Action {key} has not been created yet, and 'create' is False"
                )
            # create and cache it
            info = ActionInfo.for_key(key)
            self._qactions[key] = action = info.to_qaction(self._mmc, self)
            # connect WidgetActions to toggle their widgets
            if isinstance(info, WidgetActionInfo):
                action.triggered.connect(self._toggle_action_widget)

        return self._qactions[key]

    # TODO: it's possible this could be expressed using Generics...
    # which would avoid the need for the manual overloads
    # fmt: off
    @overload
    def get_widget(self, key: Literal[WidgetAction.ABOUT], create: bool = ...) -> AboutWidget: ...  # noqa: E501
    @overload
    def get_widget(self, key: Literal[WidgetAction.CAMERA_ROI], create: bool = ...) -> CameraRoiWidget: ...  # noqa: E501
    @overload
    def get_widget(self, key: Literal[WidgetAction.CONFIG_GROUPS], create: bool = ...) -> GroupPresetTableWidget: ...  # noqa: E501
    @overload
    def get_widget(self, key: Literal[WidgetAction.CONFIG_WIZARD], create: bool = ...) -> ConfigWizard: ...  # noqa: E501
    @overload
    def get_widget(self, key: Literal[WidgetAction.CONSOLE], create: bool = ...) -> MMConsole: ...  # noqa: E501
    @overload
    def get_widget(self, key: Literal[WidgetAction.EXCEPTION_LOG], create: bool = ...) -> ExceptionLog: ...  # noqa: E501
    @overload
    def get_widget(self, key: Literal[WidgetAction.INSTALL_DEVICES], create: bool = ...) -> InstallWidget: ...  # noqa: E501
    @overload
    def get_widget(self, key: Literal[WidgetAction.MDA_WIDGET], create: bool = ...) -> MDAWidget: ...  # noqa: E501
    @overload
    def get_widget(self, key: Literal[WidgetAction.PIXEL_CONFIG], create: bool = ...) -> PixelConfigurationWidget: ...  # noqa: E501
    @overload
    def get_widget(self, key: Literal[WidgetAction.PROP_BROWSER], create: bool = ...) -> PropertyBrowser: ...  # noqa: E501
    @overload
    def get_widget(self, key: Literal[WidgetAction.STAGE_CONTROL], create: bool = ...) -> StagesControlWidget: ...  # noqa: E501
    @overload
    def get_widget(self, key: Literal[WidgetAction.PL_MAPPING], create: bool = ...) -> PLMappingWidget: ...  # noqa: E501
    # generic fallback
    @overload
    def get_widget(self, key: str, create: bool = ...) -> QWidget: ...
    # fmt: on
    def get_widget(self, key: str, create: bool = True) -> QWidget:
        """Get (or create) widget for `key` ensuring that it is linked to its QAction.

        If the widget has been "closed" (hidden), it will be re-shown.

        Note that all widgets created this way are singletons, so calling this method
        multiple times will return the same widget instance.

        Parameters
        ----------
        key : WidgetAction
            The widget to get.
        create : bool, optional
            Whether to create the widget if it doesn't exist yet, by default True.

        Raises
        ------
        KeyError
            If the widget doesn't exist and `create` is False.
        """
        if key not in self._action_widgets:
            if not create:  # pragma: no cover
                raise KeyError(
                    f"Widget {key} has not been created yet, and 'create' is False"
                )
            info: WidgetActionInfo = WidgetActionInfo.for_key(key)
            area = info.dock_area
            widget = info.create_widget(self)
            widget.setObjectName(info.key)
            if isinstance(widget, QDialog):
                widget.exec()
                return widget

            self._action_widgets[key] = widget

            action = self.get_action(key)
            dock = CDockWidget(self.dock_manager, info.text, self)
            dock.setWidget(widget, info.scroll_mode)
            dock.setObjectName(f"docked_{info.key}")
            dock.setToggleViewAction(action)
            dock.setMinimumSize(widget.minimumSize())
            dock.setIcon(action.icon())
            dock.resize(widget.sizeHint())
            if not info.floatable:
                dock.setFeature(
                    CDockWidget.DockWidgetFeature.DockWidgetFloatable, False
                )
            self._dock_widgets[key] = dock
            if area is None:
                self.dock_manager.addDockWidgetFloating(dock)
            elif isinstance(area, SideBarLocation):
                if container := self.dock_manager.addAutoHideDockWidget(area, dock):
                    dock.toggleView(True)
                    if area in {
                        SideBarLocation.SideBarLeft,
                        SideBarLocation.SideBarRight,
                    }:
                        size = widget.sizeHint().width()
                    else:
                        size = widget.sizeHint().height()
                    container.setSize(size + 5)
            else:
                self.dock_manager.addDockWidget(area, dock)

            # Set the action checked since the widget is now “open.”
            action.setChecked(True)

        return self._action_widgets[key]

    def get_dock_widget(self, key: str) -> CDockWidget:
        """Get the QDockWidget for `key`.

        Note, you can also get the QDockWidget by calling `get_widget(key)`, and then
        calling `widget.parent()`.  The parent will *either* be an instance of
        `QDockWidget` (if it's actually a docked widget), or `MicroManagerGUI`, if
        it's not docked.  You *should* use `isisinstance` in this case to check.

        Parameters
        ----------
        key : WidgetAction
            The key for the *inner* widget owned by the requested QDockWidget.

        Raises
        ------
        KeyError
            If the widget doesn't exist.
        """
        if key not in self._dock_widgets:
            raise KeyError(  # pragma: no cover
                f"Dock widget for {key} has not been created yet, "
                "or it is not owned by a dock widget"
            )
        return self._dock_widgets[key]

    # --------------------- Private methods ---------------------
    # -----------------------------------------------------------

    def _on_system_config_loaded(self) -> None:
        settings = Settings.instance()
        if cfg := self._mmc.systemConfigurationFile():
            settings.last_config = Path(cfg)
        else:
            settings.last_config = None
        settings.flush()

    def _on_property_changed(self, device: str, prop: str, value: str) -> None:
        if prop == "Overexposed" and value == "1":
            self.nm.show_warning_message(
                f"{device} has been overexposed for more than 2 s. "
                "Shorten the exposure or reduce the light."
            )

    def _add_toolbar(self, name: str, tb_entry: ToolDictValue) -> None:
        if callable(tb_entry):
            tb = tb_entry(self._mmc, self)
            self.addToolBar(tb)
        else:
            tb = self.addToolBar(name)
            for action in tb_entry:
                if action is None:
                    tb.addSeparator()
                else:
                    tb.addAction(self.get_action(action))
        tb.setObjectName(name)

    def _add_menubar(self, name: str, menu_entry: MenuDictValue) -> None:
        mb = self.menuBar()
        if callable(menu_entry):
            menu = menu_entry(self._mmc, self)
            mb.addMenu(menu)
        else:
            menu = mb.addMenu(name)
            for action in menu_entry:
                if action is None:
                    menu.addSeparator()
                else:
                    menu.addAction(self.get_action(action))

    def closeEvent(self, a0: QCloseEvent) -> None:
        self._save_state()
        if self._owns_mmcore:
            self._mmc.reset()
        return super().closeEvent(a0)

    def restore_state(self, *, show: bool = False) -> None:
        """Restore the state of the window from settings (or load default state).

        show is added as a convenience here because it may be a common use case to
        restore the state in a single shot timer and (only) then show the window.
        This avoids the window flashing on the screen before it is properly positioned.
        """
        settings = Settings.instance()
        open_widgets = settings.window.open_widgets
        for widget in self._open_widgets():
            if widget not in open_widgets:
                # if the widget is not in the settings, close it
                with suppress(KeyError):
                    dw = self.get_dock_widget(widget)
                    dw.toggleView(False)

        # we need to create the widgets first, before calling restoreState.
        for key in open_widgets:
            try:
                self.get_widget(key)
            except KeyError:
                self.nm.show_warning_message(
                    f"Unable to reload widget key stored in settings: {key!r}",
                )

        # restore position and size of the main window
        if geo := settings.window.geometry:
            self.restoreGeometry(geo)
        elif screen := QGuiApplication.primaryScreen():
            # if no geometry is saved, center the window taking up 90% of the screen
            percent = 0.9
            ageo = screen.availableGeometry()
            ageo.setSize(ageo.size() * percent)
            margin = (1 - percent) / 2
            ageo.translate(int(ageo.width() * margin), int(ageo.height() * margin))
            self.setGeometry(ageo)

        # restore state of toolbars and dockwidgets, but only after event loop start
        # https://forum.qt.io/post/794120
        if open_widgets and (state := settings.window.dock_manager_state):
            self.dock_manager.restoreState(state)
            for key in self._open_widgets():
                self.get_action(key).setChecked(True)
            if wdg := self.dock_manager.centralWidget():
                self._central_dock_area = wdg.dockAreaWidget()

        if show:
            self.show()
            self.nm.reposition_notifications()

    def _save_state(self) -> None:
        """Save the state of the window to settings."""
        # save position and size of the main window
        settings = Settings.instance()
        settings.window.geometry = bytes(self.saveGeometry().data())
        # remember which widgets are open, and preserve their state.
        settings.window.open_widgets = open_ = self._open_widgets()
        if open_:
            # note that dock_manager.saveState mostly replaces QMainWindow.saveState
            # the one thing it doesn't capture is the Toolbar state.
            # so we will need to add that separately if that is desired.
            settings.window.dock_manager_state = self.dock_manager.saveState().data()
        else:
            settings.window.dock_manager_state = None
        # write to disk, blocking up to 5 seconds
        settings.flush(timeout=5000)

    def _open_widgets(self) -> set[str]:
        """Return the set of open widgets."""
        return {
            key
            for key, widget in self._dock_widgets.items()
            if (action := widget.toggleViewAction()) and action.isChecked()
        }

    def _toggle_action_widget(self, checked: bool) -> None:
        """Callback that toggles the visibility of a widget.

        This is connected to the triggered signal of WidgetAction QActions above in
        `get_action`, so it is assumed that the sender is a QCoreAction with a
        WidgetAction key.  Calling otherwise will do nothing.
        """
        if not (isinstance(action := self.sender(), QCoreAction)):
            return

        # if the widget is a dock widget, we want to toggle the dock widget
        # rather than the inner widget
        if action.key in self._dock_widgets:
            widget = self.get_dock_widget(action.key)
        else:
            # this will create the widget if it doesn't exist yet,
            # e.g. for a click event on a Toolbutton that doesn't yet have a widget
            widget = self.get_widget(action.key)
        widget.setVisible(checked)
        if checked:
            widget.raise_()

    def _on_mda_viewer_created(
        self, ndv_viewer: ndv.ArrayViewer, sequence: MDASequence
    ) -> None:
        q_viewer = cast("QWidget", ndv_viewer.widget())

        sha = str(sequence.uid)[:8]
        q_viewer.setObjectName(f"ndv-{sha}")
        q_viewer.setWindowTitle(f"MDA {sha}")
        q_viewer.setWindowFlags(Qt.WindowType.Dialog)

        dw = CDockWidget(self.dock_manager, f"ndv-{sha}", self)
        # small hack ... we need to retain a pointer to the viewer
        # otherwise the viewer will be garbage collected
        dw._viewer = ndv_viewer  # pyright: ignore reportAttributeAccessIssue]``
        dw.setWidget(q_viewer)
        dw.setFeature(dw.DockWidgetFeature.DockWidgetFloatable, False)
        self.dock_manager.addDockWidgetTabToArea(dw, self._central_dock_area)

    def _on_previewer_created(self, dock_widget: CDockWidget) -> None:
        self.dock_manager.addDockWidgetTabToArea(dock_widget, self._central_dock_area)

    def _on_move_refused(self, error: StageMoveRefusedError) -> None:
        """Ask whether to make a stage move that was refused, or say that it was."""
        # opening the message takes the focus from the position box that asked for the
        # move, which makes it ask again. A held arrow asks again every 100 ms: the
        # user has answered for those too.
        if self._showing_refused_move or error.number < self._refusals_answered:
            return
        _release_held_buttons()

        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Protect the objective")
        box.setText(str(error))
        move_anyway = None
        if error.retry is None:
            box.setStandardButtons(QMessageBox.StandardButton.Ok)
        else:
            move_anyway = box.addButton(
                "Move anyway", QMessageBox.ButtonRole.AcceptRole
            )
            box.setDefaultButton(box.addButton(QMessageBox.StandardButton.Cancel))

        self._showing_refused_move = True
        try:
            box.exec()
        finally:
            self._showing_refused_move = False
            self._refusals_answered = next_refusal_number()
            box.deleteLater()

        if error.retry is not None and box.clickedButton() is move_anyway:
            with self._mmc.confirmed_moves():
                error.retry()
        else:
            self._mmc.clear_queued_moves()

    def _on_exception(self, exc: BaseException) -> None:
        """Show a notification when an exception is raised."""
        see_tb = "See traceback"

        def _open_traceback(choice: str | None) -> None:
            if choice == see_tb:
                log = self.get_widget(WidgetAction.EXCEPTION_LOG)
                log.show_exception(exc)
                log.show()

        self._notification_manager.show_error_message(
            str(exc), see_tb, on_action=_open_traceback
        )
