"""Tests of the checks that keep stage moves from damaging the objective."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import useq
from pymmcore_widgets.control._q_stage_controller import QStageMoveAccumulator
from pymmcore_widgets.control._stage_widget import MoveStageButton

from pymmcore_gui import MicroManagerGUI
from pymmcore_gui._app import EXCEPTION_LOG, ndv_excepthook
from pymmcore_gui._qt.QtCore import Qt, QTimer
from pymmcore_gui._qt.QtWidgets import QApplication, QMessageBox
from pymmcore_gui._stage_guard import (
    GuardedCore,
    StageMoveRefusedError,
    high_magnification_presets,
    install_stage_guard,
)
from pymmcore_gui.actions import WidgetAction
from pymmcore_gui.widgets.CustomWidgets._stage_positions import StagePositionsWidget

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from pymmcore_plus import CMMCorePlus
    from pytestqt.qtbot import QtBot

    from pymmcore_gui._settings import Settings

Z = "Z"
"""Label of the Z stage that is protected by default."""

# different ways to move Z up by 25 µm
MOVES: dict[str, Callable[[GuardedCore], None]] = {
    "setPosition": lambda core: core.setPosition(25),
    "setPosition-named": lambda core: core.setPosition(Z, 25),
    "setZPosition": lambda core: core.setZPosition(25),
    "setRelativePosition": lambda core: core.setRelativePosition(25),
    "setRelativePosition-named": lambda core: core.setRelativePosition(Z, 25),
    "setRelativeXYZPosition": lambda core: core.setRelativeXYZPosition(dz=25),
    "property": lambda core: core.setProperty(Z, "Position", "25"),
    "preset": lambda core: core.setConfig("Focus", "Up"),
}
all_moves = pytest.mark.parametrize("move", MOVES.values(), ids=MOVES)


@pytest.fixture
def core(qapp: QApplication, mmcore: CMMCorePlus) -> GuardedCore:
    """A guarded core with the 100x objective selected, and Z at 0."""
    core = install_stage_guard(mmcore)
    core.defineConfig("Focus", "Up", Z, "Position", "25")
    core.defineConfig("Objective", "100X", "Objective", "State", "5")
    core.setChannelGroup("Objective")
    core.setConfig("Objective", "100X")
    assert core.getFocusDevice() == Z
    assert core.getPosition(Z) == 0
    return core


@pytest.fixture
def gui(qtbot: QtBot, core: GuardedCore) -> Iterator[MicroManagerGUI]:
    gui = MicroManagerGUI(mmcore=core)
    qtbot.addWidget(gui)
    # only the main window should tell the user about a refused move
    with patch.object(QMessageBox, "warning", side_effect=AssertionError):
        yield gui


@pytest.fixture
def answer(
    monkeypatch: pytest.MonkeyPatch, core: GuardedCore
) -> Callable[[str], list[str]]:
    """Return a function that sets the button to click in the message boxes.

    It returns a list, to which the texts of the message boxes are added.
    """

    def _answer(button: str) -> list[str]:
        shown: list[str] = []

        def _exec(box: QMessageBox) -> int:
            shown.append(box.text())
            # opening the box takes the focus from a position box, which moves again
            with pytest.raises(StageMoveRefusedError):
                core.setPosition(Z, 10_000)
            QApplication.processEvents()
            buttons = {b.text().replace("&", ""): b for b in box.buttons()}
            buttons[button].click()
            return 0

        monkeypatch.setattr(QMessageBox, "exec", _exec)
        return shown

    return _answer


# ------------------------- Which moves are refused -------------------------


@all_moves
def test_big_step_up_at_100x(
    core: GuardedCore, move: Callable[[GuardedCore], None]
) -> None:
    with pytest.raises(StageMoveRefusedError, match="10 µm at once with the 100X"):
        move(core)
    assert core.getPosition(Z) == 0

    with core.confirmed_moves():
        move(core)
    core.waitForDevice(Z)
    assert core.getPosition(Z) == 25


@all_moves
def test_big_step_up_with_another_objective(
    core: GuardedCore, move: Callable[[GuardedCore], None]
) -> None:
    core.setConfig("Objective", "10X")
    move(core)
    core.waitForDevice(Z)
    assert core.getPosition(Z) == 25


@all_moves
def test_move_above_the_z_limit(
    core: GuardedCore, settings: Settings, move: Callable[[GuardedCore], None]
) -> None:
    core.setConfig("Objective", "10X")
    settings.z_limit_um = 20
    with pytest.raises(StageMoveRefusedError, match="above your limit of 20 µm"):
        move(core)
    assert core.getPosition(Z) == 0


def test_stage_sequence(core: GuardedCore, settings: Settings) -> None:
    """The steps between the positions of a sequence are checked, too."""
    core.setProperty(Z, "UseSequences", "Yes")
    core.loadStageSequence(Z, [5, 10, 15, -100, -95])
    with pytest.raises(StageMoveRefusedError):
        core.loadStageSequence(Z, [5, 10, 35])

    settings.z_limit_um = 8
    with pytest.raises(StageMoveRefusedError, match="limit of 8 µm"):
        core.loadStageSequence(Z, [5, 10])


def test_safe_moves(core: GuardedCore, settings: Settings) -> None:
    core.setPosition(Z, 10)  # not more than 10 µm
    core.setPosition(Z, 20.05)  # or hardly
    core.setPosition(Z, -200)  # down
    core.setXYPosition(5000, 5000)  # other stages
    core.setPosition("Z1", 200)

    settings.z_limit_um = -250
    core.setPosition(Z, -210)  # down, even if still above the limit
    settings.z_limit_um = -205
    core.setPosition(Z, -205)  # up to the limit
    with pytest.raises(StageMoveRefusedError):
        core.setPosition(Z, -204)


def test_message_gives_all_reasons(core: GuardedCore, settings: Settings) -> None:
    settings.z_limit_um = 20
    with pytest.raises(StageMoveRefusedError) as exc:
        core.setPosition(Z, 25)
    assert str(exc.value) == (
        "Z would move up 25 µm, to 25 µm.\n\n"
        "That is more than 10 µm at once with the 100X objective.\n\n"
        "That is above your limit of 20 µm."
    )


def test_protected_z_stage(core: GuardedCore, settings: Settings) -> None:
    settings.protected_z_stage = "Z1"
    core.setPosition(Z, 100)
    with pytest.raises(StageMoveRefusedError):
        core.setPosition("Z1", 100)

    # the default stage is protected if the chosen one is not in this config
    settings.protected_z_stage = "not loaded"
    core.setPosition("Z1", 100)
    with pytest.raises(StageMoveRefusedError):
        core.setPosition(Z, 200)


@pytest.mark.parametrize("stage", ["Z", "Z1", "XY"])
def test_homing_at_100x(core: GuardedCore, stage: str) -> None:
    with pytest.raises(StageMoveRefusedError, match="Homing is blocked"):
        core.home(stage)

    homed: list[str] = []
    core.guard_signals.homed.connect(homed.append)
    core.setConfig("Objective", "10X")
    assert not core.homing_refusal()
    assert not homed
    core.home("XY")  # (the simulated Z stages can't home)
    assert homed == ["XY"]


# ------------------------- Which objective it is -------------------------


@pytest.mark.parametrize(
    ("preset", "expected"),
    [
        ("100X", True),
        ("Nikon 100x NA 0.9", True),
        ("100x_NIR", True),
        ("x100", True),
        ("100 X Plan", True),
        ("150x", True),
        (f"100{chr(0xD7)}", True),  # a multiplication sign
        ("50x", False),
        ("10x NA 0.25", False),
        ("1000 nm", False),
        ("DAPI", False),
    ],
)
def test_magnification_in_preset_name(
    core: GuardedCore, preset: str, expected: bool
) -> None:
    core.defineConfig("Turret", preset, "Objective", "State", "1")
    core.setChannelGroup("Turret")
    assert high_magnification_presets(core) == ([preset] if expected else [])


def test_magnification_in_objective_label(core: GuardedCore) -> None:
    core.defineStateLabel("Objective", 5, "Nikon 100X")
    core.defineConfig("Turret", "Oil", "Objective", "Label", "Nikon 100X")
    core.setChannelGroup("Turret")
    assert high_magnification_presets(core) == ["Oil"]
    with pytest.raises(StageMoveRefusedError, match="the Oil objective"):
        core.setPosition(Z, 25)


def test_only_the_active_channel_group_counts(core: GuardedCore) -> None:
    for group in ("Channel", ""):
        core.setChannelGroup(group)
        assert high_magnification_presets(core) == []
        assert not core.homing_refusal()
        core.setPosition(Z, core.getPosition(Z) + 25)


def test_objective_without_a_current_preset(core: GuardedCore) -> None:
    """There is no current preset if one of its properties was changed since."""
    core.defineConfig("Objective", "100X", "Camera", "Binning", "2")
    core.setConfig("Objective", "100X")
    core.setProperty("Camera", "Binning", "1")
    assert core.getCurrentConfig("Objective") == ""

    # the last preset that was selected counts ...
    with pytest.raises(StageMoveRefusedError, match="the 100X objective"):
        core.setPosition(Z, 25)
    # (and if the current one can't be read)
    core.setConfig("Objective", "100X")
    with patch.object(core, "getCurrentConfig", side_effect=RuntimeError):
        with pytest.raises(StageMoveRefusedError, match="the 100X objective"):
            core.setPosition(Z, 25)
    core.setConfig("Objective", "10X")
    core.setProperty("Objective", "State", "2")
    assert core.getCurrentConfig("Objective") == ""
    core.setPosition(Z, 25)

    # ... and if none was, it could be the 100x
    core.events.systemConfigurationLoaded.emit()
    with pytest.raises(StageMoveRefusedError, match="an unknown objective"):
        core.setPosition(Z, 50)


# ------------------------- Acquisitions -------------------------


def _run_mda(core: GuardedCore, sequence: useq.MDASequence) -> BaseException | None:
    """Run an MDA in another thread, as the app does, and return its error."""
    with ThreadPoolExecutor() as pool:
        return pool.submit(core.mda.run, sequence).exception(timeout=30)


def _z_stack(*, step: float, slices: int = 3) -> useq.MDASequence:
    return useq.MDASequence(
        stage_positions=(useq.Position(x=0, y=0, z=0),),
        z_plan=useq.ZAboveBelow(above=step * (slices - 1), below=0, step=step),
    )


def test_mda_stops(qtbot: QtBot, core: GuardedCore) -> None:
    refused: list[StageMoveRefusedError] = []
    core.guard_signals.moveRefused.connect(refused.append)

    error = _run_mda(core, _z_stack(step=20))
    assert isinstance(error, StageMoveRefusedError)
    assert error.retry is None  # there may be nobody to ask
    assert "The acquisition was stopped." in str(error)
    assert core.getPosition(Z) == 0
    qtbot.waitUntil(lambda: refused == [error])

    # this doesn't affect the next one
    assert _run_mda(core, _z_stack(step=5)) is None
    assert core.getPosition(Z) == 10


def test_mda_stops_at_a_preset_that_moves_z(qtbot: QtBot, core: GuardedCore) -> None:
    """The MDA engine ignores errors from presets, so it has to be canceled."""
    frames: list[int] = []
    canceled: list[object] = []
    core.mda.events.frameReady.connect(lambda *_: frames.append(1))
    core.mda.events.sequenceCanceled.connect(canceled.append)

    sequence = useq.MDASequence(
        channels=(useq.Channel(group="Focus", config="Up", exposure=None),),
        time_plan=useq.TIntervalLoops(interval=timedelta(0), loops=5),
    )
    assert _run_mda(core, sequence) is None
    qtbot.waitUntil(lambda: len(canceled) == 1)
    assert len(frames) <= 1
    assert core.getPosition(Z) == 0


# ------------------------- What the user sees -------------------------


def test_stage_control(
    qtbot: QtBot,
    gui: MicroManagerGUI,
    core: GuardedCore,
    answer: Callable[[str], list[str]],
) -> None:
    stage = gui.get_widget(WidgetAction.STAGE_CONTROL)._stages[Z]

    def _type_position(position: float) -> None:
        stage._y_pos.setValue(position)
        stage._y_pos.editingFinished.emit()

    shown = answer("Cancel")
    _type_position(25)
    qtbot.waitUntil(lambda: len(shown) == 1)
    assert core.getPosition(Z) == 0
    qtbot.waitUntil(lambda: stage._y_pos.value() == 0)  # the real position

    shown = answer("Move anyway")
    _type_position(25)
    qtbot.waitUntil(lambda: core.getPosition(Z) == 25)
    qtbot.waitUntil(lambda: stage._y_pos.value() == 25)
    assert len(shown) == 1

    # that was for one move only
    shown = answer("Cancel")
    stage._on_move_requested(0, 20)
    qtbot.waitUntil(lambda: len(shown) == 1)
    assert core.getPosition(Z) == 25
    stage._on_move_requested(0, 5)
    qtbot.waitUntil(lambda: core.getPosition(Z) == 30)
    assert len(shown) == 1


def test_held_arrow(
    qtbot: QtBot,
    gui: MicroManagerGUI,
    core: GuardedCore,
    answer: Callable[[str], list[str]],
) -> None:
    """The message takes the mouse release: the arrow must not go on repeating."""
    stage = gui.get_widget(WidgetAction.STAGE_CONTROL)._stages[Z]
    stage.setStep(20)
    up = next(b for b in stage._move_btns.findChildren(MoveStageButton) if b.ymag == 1)

    shown = answer("Cancel")
    qtbot.mousePress(up, Qt.MouseButton.LeftButton)  # type: ignore [no-untyped-call]
    qtbot.waitUntil(lambda: len(shown) == 1)
    assert not up.isDown()
    qtbot.wait(600)  # it repeats every 100 ms
    assert len(shown) == 1
    assert core.getPosition(Z) == 0
    qtbot.mouseRelease(up, Qt.MouseButton.LeftButton)  # type: ignore [no-untyped-call]
    assert len(shown) == 1


def test_cancel_clears_queued_steps(
    qtbot: QtBot,
    gui: MicroManagerGUI,
    core: GuardedCore,
    answer: Callable[[str], list[str]],
) -> None:
    """Stage Control adds up steps while the stage is busy, refused ones included."""
    stage = gui.get_widget(WidgetAction.STAGE_CONTROL)._stages[Z]
    shown = answer("Cancel")
    with patch.object(core, "deviceBusy", return_value=True):
        stage._on_move_requested(0, 5)
        assert core.getPosition(Z) == 5
        stage._on_move_requested(0, 20)  # aims at 25
        qtbot.waitUntil(lambda: len(shown) == 1)
        assert core.getPosition(Z) == 5

        # counted from where the stage is, not from 25
        stage._on_move_requested(0, 5)
        assert core.getPosition(Z) == 10
    qtbot.wait(100)
    assert len(shown) == 1


def test_refusals_from_before_the_answer_are_ignored(
    gui: MicroManagerGUI, answer: Callable[[str], list[str]]
) -> None:
    shown = answer("Cancel")
    stale = StageMoveRefusedError("stale", retry=lambda: None)
    gui._on_move_refused(StageMoveRefusedError("first", retry=lambda: None))
    gui._on_move_refused(stale)
    assert shown == ["first"]

    gui._on_move_refused(StageMoveRefusedError("later", retry=lambda: None))
    assert shown == ["first", "later"]


def test_saved_position(
    qtbot: QtBot,
    gui: MicroManagerGUI,
    core: GuardedCore,
    settings: Settings,
    answer: Callable[[str], list[str]],
) -> None:
    settings.saved_stage_positions = [
        {"name": "up", "positions": {Z: [25], "XY": [100, 200]}}
    ]
    widget = gui.get_widget(WidgetAction.STAGE_POSITIONS)
    assert isinstance(widget, StagePositionsWidget)
    item = widget._list.item(0)

    shown = answer("Cancel")
    widget._go_to_item(item)
    qtbot.waitUntil(lambda: len(shown) == 1)
    assert core.getPosition(Z) == 0

    # goes on to the other stages
    shown = answer("Move anyway")
    widget._go_to_item(item)
    qtbot.waitUntil(lambda: core.getPosition(Z) == 25)
    assert core.getXYPosition() == pytest.approx((100, 200), abs=0.1)
    assert len(shown) == 1


def test_preset(
    qtbot: QtBot,
    gui: MicroManagerGUI,
    core: GuardedCore,
    answer: Callable[[str], list[str]],
) -> None:
    shown = answer("Move anyway")
    with pytest.raises(StageMoveRefusedError):
        core.setConfig("Focus", "Up")
    assert not shown  # not in the middle of the move
    qtbot.waitUntil(lambda: core.getPosition(Z) == 25)
    assert len(shown) == 1


def test_stopped_acquisition(
    qtbot: QtBot,
    gui: MicroManagerGUI,
    core: GuardedCore,
    answer: Callable[[str], list[str]],
) -> None:
    shown = answer("OK")
    with ThreadPoolExecutor() as pool:
        error = pool.submit(core.setPosition, Z, 25).exception()
    assert isinstance(error, StageMoveRefusedError)
    qtbot.waitUntil(lambda: shown == [str(error)])
    assert core.getPosition(Z) == 0


@pytest.mark.parametrize("key", [Qt.Key.Key_Return, Qt.Key.Key_Escape])
def test_cancel_is_the_default(qtbot: QtBot, gui: MicroManagerGUI, key: Qt.Key) -> None:
    moved: list[bool] = []
    closed: list[bool] = []

    def _press_key() -> None:
        box = QApplication.activeModalWidget()
        assert isinstance(box, QMessageBox)
        qtbot.keyClick(box, key)  # type: ignore [no-untyped-call]
        closed.append(not box.isVisible())
        box.close()

    QTimer.singleShot(100, _press_key)
    gui._on_move_refused(
        StageMoveRefusedError("message", retry=lambda: moved.append(True))
    )
    assert closed == [True]
    assert not moved


def test_refused_moves_are_not_errors(
    core: GuardedCore, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.ERROR)
    QStageMoveAccumulator.for_device(Z, core).move_absolute(25)
    assert core.getPosition(Z) == 0
    assert not caplog.records

    error = StageMoveRefusedError("message")
    ndv_excepthook(type(error), error, None)
    assert not [e for e in EXCEPTION_LOG if e[0] is StageMoveRefusedError]


def test_install_twice(core: GuardedCore) -> None:
    cls, signals = type(core), core.guard_signals
    assert install_stage_guard(core) is core
    assert type(core) is cls
    assert core.guard_signals is signals
