#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Small reusable Qt widgets used by GUI pages."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from typing import ClassVar, Literal

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from yolov8.gui.widgets.control_metrics import apply_action_button_metrics


ActionDefinition = tuple[str, Callable[[], None], str]
KeyboardHint = tuple[str, str]
ActionButtonRole = Literal["primary", "secondary", "danger", "success", "warning"]

_ACTION_BUTTON_OBJECT_NAMES: dict[ActionButtonRole, str] = {
    "primary": "BtnPrimary",
    "secondary": "BtnSecondary",
    "danger": "BtnDanger",
    "success": "BtnSuccess",
    "warning": "BtnWarning",
}


def muted_label(text: str, *, word_wrap: bool = False, parent: QWidget | None = None) -> QLabel:
    label = QLabel(text, parent)
    label.setObjectName("MutedText")
    label.setWordWrap(word_wrap)
    return label


def section_title(text: str, parent: QWidget | None = None) -> QLabel:
    label = QLabel(text, parent)
    label.setObjectName("SectionTitle")
    return label


def primary_button(text: str, *, width: int | None = None, parent: QWidget | None = None) -> QPushButton:
    return action_button(text, role="primary", width=width, parent=parent)


def secondary_button(text: str, *, width: int | None = None, parent: QWidget | None = None) -> QPushButton:
    return action_button(text, role="secondary", width=width, parent=parent)


def danger_button(text: str, *, width: int | None = None, parent: QWidget | None = None) -> QPushButton:
    return action_button(text, role="danger", width=width, parent=parent)


def success_button(text: str, *, width: int | None = None, parent: QWidget | None = None) -> QPushButton:
    return action_button(text, role="success", width=width, parent=parent)


def warning_button(text: str, *, width: int | None = None, parent: QWidget | None = None) -> QPushButton:
    return action_button(text, role="warning", width=width, parent=parent)


def action_button(
    text: str,
    *,
    role: ActionButtonRole = "secondary",
    width: int | None = None,
    parent: QWidget | None = None,
) -> QPushButton:
    """Create a consistently sized action button styled by its semantic role."""
    try:
        object_name = _ACTION_BUTTON_OBJECT_NAMES[role]
    except KeyError as exc:
        raise ValueError(f"Unsupported action button role: {role}") from exc
    return _button(text, object_name, width=width, parent=parent)


def _button(
    text: str,
    object_name: str,
    *,
    width: int | None = None,
    parent: QWidget | None = None,
) -> QPushButton:
    button = QPushButton(text, parent)
    button.setObjectName(object_name)
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    button.setAccessibleName(text.replace("\n", " "))
    apply_action_button_metrics(button)
    if width is not None:
        button.setFixedWidth(width)
    return button


def button_bar(
    buttons: Iterable[QPushButton],
    *,
    stretch_first: bool = False,
    stretch_last: bool = True,
) -> QHBoxLayout:
    layout = QHBoxLayout()
    if stretch_first:
        layout.addStretch()
    for button in buttons:
        layout.addWidget(button)
    if stretch_last:
        layout.addStretch()
    return layout


def create_action_toolbar(
    actions: Iterable[ActionDefinition],
    *,
    parent: QWidget | None = None,
    align_right: bool = True,
) -> QWidget:
    toolbar = QFrame(parent)
    toolbar.setObjectName("ActionToolbar")
    toolbar.setProperty("align", "right" if align_right else "left")
    toolbar.setAccessibleName("操作工具栏")
    layout = QHBoxLayout(toolbar)
    layout.setContentsMargins(8, 6, 8, 6)
    layout.setSpacing(8)
    if align_right:
        layout.addStretch()
    for label, callback, variant in actions:
        if variant == "primary":
            button = primary_button(label, parent=toolbar)
        elif variant == "danger":
            button = danger_button(label, parent=toolbar)
        else:
            button = secondary_button(label, parent=toolbar)
        button.clicked.connect(callback)
        layout.addWidget(button)
    if not align_right:
        layout.addStretch()
    return toolbar


def create_keyboard_hint_bar(
    hints: Iterable[KeyboardHint],
    *,
    parent: QWidget | None = None,
) -> QFrame:
    """Compact reusable keyboard affordance strip for dense GUI pages."""
    frame = QFrame(parent)
    frame.setObjectName("KeyboardHintBar")
    layout = QHBoxLayout(frame)
    layout.setContentsMargins(8, 6, 8, 6)
    layout.setSpacing(8)
    for key, label in hints:
        item = QFrame(frame)
        item.setObjectName("KeyboardHintItem")
        item_layout = QHBoxLayout(item)
        item_layout.setContentsMargins(6, 3, 8, 3)
        item_layout.setSpacing(6)
        key_label = QLabel(key, item)
        key_label.setObjectName("KeyboardHintKey")
        key_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        value_label = muted_label(label, parent=item)
        value_label.setObjectName("KeyboardHintLabel")
        item_layout.addWidget(key_label)
        item_layout.addWidget(value_label)
        layout.addWidget(item)
    layout.addStretch()
    return frame


def apply_accessibility_basics(root: QWidget) -> None:
    """Normalize focus, pointer and accessible names for existing page widgets."""
    for button in root.findChildren(QPushButton):
        button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        if not button.accessibleName() and button.text():
            button.setAccessibleName(button.text().replace("\n", " "))
    for widget_class in (QLineEdit, QComboBox, QTextEdit, QTableWidget):
        for widget in root.findChildren(widget_class):
            widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)


class BatchActionBar(QFrame):
    """Reusable selection-aware action bar for dense data tables."""

    def __init__(self, actions: Iterable[ActionDefinition] = (), parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("BatchActionBar")
        self._title_label = QLabel("批量操作", self)
        self._title_label.setObjectName("BatchActionTitle")
        self._count_label = QLabel(self._format_count(0), self)
        self._count_label.setObjectName("BatchActionCount")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(8)
        layout.addWidget(self._title_label)
        layout.addWidget(self._count_label)
        layout.addStretch()
        for label, callback, variant in actions:
            button = primary_button(label, parent=self) if variant == "primary" else secondary_button(label, parent=self)
            button.clicked.connect(callback)
            layout.addWidget(button)
        self.set_selected_count(0)

    def set_selected_count(self, count: int) -> None:
        selected_count = max(0, int(count))
        active = selected_count > 0
        self._count_label.setText(self._format_count(selected_count))
        self._count_label.setProperty("active", active)
        self.setProperty("active", active)
        self._refresh_style(self._count_label)
        self._refresh_style(self)

    @staticmethod
    def _format_count(count: int) -> str:
        return f"已选择 {max(0, int(count))} 项"

    @staticmethod
    def _refresh_style(widget: QWidget) -> None:
        widget.style().unpolish(widget)
        widget.style().polish(widget)
        widget.update()


def card_frame(
    *,
    object_name: str = "Card",
    parent: QWidget | None = None,
    margins: tuple[int, int, int, int] = (12, 12, 12, 12),
    spacing: int = 8,
) -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame(parent)
    frame.setObjectName(object_name)
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(*margins)
    layout.setSpacing(spacing)
    return frame, layout


def overview_card_button(
    title: str,
    subtitle: str,
    *,
    parent: QWidget | None = None,
) -> QPushButton:
    button = QPushButton(f"{title}\n{subtitle}", parent)
    button.setObjectName("CenterOverviewCard")
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    button.setAccessibleName(title)
    button.setToolTip(subtitle)
    button.setMinimumHeight(78)
    return button


def workflow_step_button(
    title: str,
    subtitle: str,
    *,
    parent: QWidget | None = None,
) -> QPushButton:
    button = QPushButton(f"{title}\n{subtitle}", parent)
    button.setObjectName("WorkflowStepButton")
    button.setCursor(Qt.CursorShape.PointingHandCursor)
    button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    button.setAccessibleName(title)
    button.setToolTip(subtitle)
    button.setMinimumHeight(82)
    return button


def create_log_text_edit(
    *,
    read_only: bool = True,
    placeholder_text: str = "",
    parent: QWidget | None = None,
) -> QTextEdit:
    edit = QTextEdit(parent)
    edit.setObjectName("LogTextEdit")
    edit.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    edit.setReadOnly(read_only)
    if placeholder_text:
        edit.setPlaceholderText(placeholder_text)
    return edit


def create_log_panel(
    title: str,
    *,
    read_only: bool = True,
    placeholder_text: str = "",
    parent: QWidget | None = None,
) -> tuple[QFrame, QTextEdit]:
    frame, layout = card_frame(parent=parent, margins=(10, 10, 10, 10))
    layout.addWidget(section_title(title, parent=frame))
    edit = create_log_text_edit(read_only=read_only, placeholder_text=placeholder_text, parent=frame)
    layout.addWidget(edit, 1)
    return frame, edit


def configure_data_table(
    table: QTableWidget,
    headers: Iterable[str] | None = None,
    *,
    stretch_column: int | None = None,
    stretch_all: bool = False,
    sorting: bool = False,
    single_selection: bool = False,
    accessible_name: str = "",
) -> QTableWidget:
    """Apply the shared dense-table contract to an existing QTableWidget."""
    header_list = list(headers) if headers is not None else []
    if header_list:
        table.setColumnCount(len(header_list))
        table.setHorizontalHeaderLabels(header_list)
    table.setObjectName("DataTable")
    table.verticalHeader().setVisible(False)
    table.setAlternatingRowColors(True)
    table.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSortingEnabled(sorting)
    if single_selection:
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    if accessible_name:
        table.setAccessibleName(accessible_name)

    header = table.horizontalHeader()
    if stretch_all:
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
    else:
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        if stretch_column is not None and 0 <= stretch_column < table.columnCount():
            header.setSectionResizeMode(stretch_column, QHeaderView.ResizeMode.Stretch)
    return table


@contextmanager
def batch_table_update(
    table: QTableWidget,
    *,
    block_signals: bool = False,
) -> Iterator[None]:
    """Populate a data table without repeated column measurement and repaint work."""
    header = table.horizontalHeader()
    resize_modes = [
        header.sectionResizeMode(column)
        for column in range(table.columnCount())
    ]
    signals_were_blocked = table.signalsBlocked()
    updates_were_enabled = table.updatesEnabled()
    if block_signals:
        table.blockSignals(True)
    table.setUpdatesEnabled(False)
    header.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
    try:
        yield
    finally:
        for column, resize_mode in enumerate(resize_modes):
            header.setSectionResizeMode(column, resize_mode)
        table.setUpdatesEnabled(updates_were_enabled)
        if block_signals:
            table.blockSignals(signals_were_blocked)


def create_data_table(
    headers: Iterable[str],
    *,
    row_count: int = 0,
    stretch_column: int | None = None,
    stretch_all: bool = False,
    sorting: bool = False,
    single_selection: bool = False,
    accessible_name: str = "",
    parent: QWidget | None = None,
) -> QTableWidget:
    header_list = list(headers)
    table = QTableWidget(row_count, len(header_list), parent)
    return configure_data_table(
        table,
        header_list,
        stretch_column=stretch_column,
        stretch_all=stretch_all,
        sorting=sorting,
        single_selection=single_selection,
        accessible_name=accessible_name,
    )


def create_table_card(
    title: str,
    headers: Iterable[str],
    *,
    row_count: int = 0,
    stretch_column: int | None = None,
    stretch_all: bool = False,
    sorting: bool = False,
    single_selection: bool = False,
    parent: QWidget | None = None,
) -> tuple[QFrame, QTableWidget]:
    frame, layout = card_frame(parent=parent, margins=(10, 10, 10, 10))
    layout.addWidget(section_title(title, parent=frame))
    table = create_data_table(
        headers,
        row_count=row_count,
        stretch_column=stretch_column,
        stretch_all=stretch_all,
        sorting=sorting,
        single_selection=single_selection,
        accessible_name=title,
        parent=frame,
    )
    layout.addWidget(table, 1)
    return frame, table


def set_table_empty_state(
    table: QTableWidget,
    is_empty: bool,
    *,
    title: str = "\u6682\u65e0\u6570\u636e",
    message: str = "",
) -> None:
    """Expose a consistent empty-state contract for dense tables."""
    empty = bool(is_empty)
    text = message or title
    table.setProperty("empty", empty)
    table.setProperty("emptyTitle", title if empty else "")
    table.setProperty("emptyMessage", text if empty else "")
    table.setStatusTip(text if empty else "")
    table.setToolTip(text if empty else "")
    table.setAccessibleDescription(text if empty else "")
    table.style().unpolish(table)
    table.style().polish(table)
    table.update()


class StatePanel(QFrame):
    """Reusable empty/loading/error state panel that avoids dead-end screens."""

    _BADGE_TEXT: ClassVar[dict[str, str]] = {
        "empty": "待处理",
        "loading": "加载中",
        "error": "需处理",
    }

    def __init__(
        self,
        title: str,
        message: str,
        *,
        action_text: str = "",
        action_callback: Callable[[], None] | None = None,
        state: str = "empty",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName(f"{state.title()}StatePanel")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(8)

        self._badge_label = QLabel(self._BADGE_TEXT.get(state, "提示"), self)
        self._badge_label.setObjectName(f"{state.title()}StateBadge")
        self._badge_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge_row = QHBoxLayout()
        badge_row.addStretch()
        badge_row.addWidget(self._badge_label)
        badge_row.addStretch()
        layout.addLayout(badge_row)

        self._title_label = QLabel(title, self)
        self._title_label.setObjectName("SectionTitle")
        self._title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._title_label)

        self._message_label = muted_label(message, word_wrap=True, parent=self)
        self._message_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._message_label)
        if action_text and action_callback is not None:
            action = secondary_button(action_text, parent=self)
            action.clicked.connect(action_callback)
            row = QHBoxLayout()
            row.addStretch()
            row.addWidget(action)
            row.addStretch()
            layout.addLayout(row)


def empty_state_widget(
    title: str,
    message: str,
    *,
    action_text: str = "",
    action_callback: Callable[[], None] | None = None,
    parent: QWidget | None = None,
) -> StatePanel:
    return StatePanel(title, message, action_text=action_text, action_callback=action_callback, state="empty", parent=parent)


def loading_state_widget(message: str, *, parent: QWidget | None = None) -> StatePanel:
    return StatePanel("正在加载", message, state="loading", parent=parent)


def error_state_widget(
    title: str,
    message: str,
    *,
    action_text: str = "",
    action_callback: Callable[[], None] | None = None,
    parent: QWidget | None = None,
) -> StatePanel:
    return StatePanel(title, message, action_text=action_text, action_callback=action_callback, state="error", parent=parent)


__all__ = [
    "ActionDefinition",
    "ActionButtonRole",
    "BatchActionBar",
    "KeyboardHint",
    "StatePanel",
    "apply_accessibility_basics",
    "action_button",
    "batch_table_update",
    "button_bar",
    "card_frame",
    "create_action_toolbar",
    "create_keyboard_hint_bar",
    "create_data_table",
    "create_log_panel",
    "create_log_text_edit",
    "create_table_card",
    "configure_data_table",
    "danger_button",
    "empty_state_widget",
    "error_state_widget",
    "loading_state_widget",
    "muted_label",
    "overview_card_button",
    "primary_button",
    "secondary_button",
    "section_title",
    "set_table_empty_state",
    "workflow_step_button",
    "success_button",
    "warning_button",
]
