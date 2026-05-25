"""Table helpers for the ops governance center page."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QTableWidget, QTableWidgetItem

from yolov8.gui.widgets.ops_governance_center_details import value
from yolov8.gui.widgets.ui_components import card_frame, configure_data_table, section_title

__all__ = [
    "build_table_card",
    "setup_table",
    "set_item",
    "selected_action",
    "selected_by_table",
]


def build_table_card(title: str) -> QFrame:
    card, layout = card_frame(margins=(10, 10, 10, 10))
    layout.addWidget(section_title(title, parent=card))
    return card


def setup_table(table: QTableWidget) -> None:
    configure_data_table(table, stretch_all=True, single_selection=True)


def set_item(table: QTableWidget, row: int, col: int, text: Any, data: Any = None) -> None:
    item = QTableWidgetItem(str(text))
    item.setToolTip(str(text))
    if data is not None:
        item.setData(Qt.ItemDataRole.UserRole, data)
    table.setItem(row, col, item)


def selected_by_table(table: QTableWidget, records: list, id_key: str):
    selected = table.selectedItems()
    if not selected:
        return None
    row = selected[0].row()
    item = table.item(row, 0)
    wanted = str(item.data(Qt.ItemDataRole.UserRole) if item else "")
    return next((record for record in records if str(value(record, id_key)) == wanted), None)


def selected_action(table: QTableWidget, records: list):
    selected = table.selectedItems()
    if not selected:
        return None
    row = selected[0].row()
    item = table.item(row, 0)
    wanted = str(item.data(Qt.ItemDataRole.UserRole) if item else "")
    issue_id, _, action_key = wanted.partition("|")
    return next(
        (
            record
            for record in records
            if str(value(record, "issue_id")) == issue_id and str(value(record, "action_key")) == action_key
        ),
        None,
    )
