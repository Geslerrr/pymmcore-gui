"""The table of config groups and their presets."""

from __future__ import annotations

from pymmcore_widgets import GroupPresetTableWidget

from pymmcore_gui._qt.QtCore import Qt
from pymmcore_gui._qt.QtWidgets import QWidget
from pymmcore_gui.widgets.CustomWidgets._pl_stages import PL_STAGES_GROUP


class ConfigGroupsWidget(GroupPresetTableWidget):
    """Table of config groups, without the one that names the stages of PL mapping.

    The presets of a group must all set the same properties: `PresetsWidget` deletes
    the others from the core. In that group they differ, so it would lose most of its
    stages as soon as it is shown.
    """

    def _populate_table(self) -> None:
        super()._populate_table()
        exactly = Qt.MatchFlag.MatchExactly
        items = self.table_wdg.findItems(PL_STAGES_GROUP, exactly)  # type: ignore [arg-type]
        for item in items:
            self.table_wdg.removeRow(item.row())

    def _create_group_widget(self, group: str) -> QWidget:
        if group == PL_STAGES_GROUP:
            return QWidget()  # its row is removed right away
        widget: QWidget = super()._create_group_widget(group)
        return widget
