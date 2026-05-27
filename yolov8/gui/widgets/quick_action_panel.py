#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""First-screen quick action panel for the main GUI."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from yolov8.gui.main_window.quick_actions import QUICK_ACTIONS, QuickActionSpec


class QuickActionButton(QPushButton):
    """Compact command button bound to one primary workflow."""

    def __init__(self, action: QuickActionSpec, index: int, parent=None) -> None:
        super().__init__(parent)
        self.action_id = action.action_id
        self.setObjectName("QuickActionButton")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName(action.label)
        self.setToolTip(action.description)
        self.setMinimumHeight(74)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(10)

        index_label = QLabel(f"{index:02d}", self)
        index_label.setObjectName("QuickActionIndex")
        index_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        index_label.setFixedSize(34, 34)
        layout.addWidget(index_label)

        text_layout = QVBoxLayout()
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.setSpacing(3)
        title = QLabel(action.label, self)
        title.setObjectName("QuickActionTitle")
        title.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        desc = QLabel(action.description, self)
        desc.setObjectName("QuickActionDescription")
        desc.setWordWrap(True)
        desc.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        text_layout.addWidget(title)
        text_layout.addWidget(desc)
        layout.addLayout(text_layout, 1)

        shortcut = QLabel(action.shortcut, self)
        shortcut.setObjectName("QuickActionShortcut")
        shortcut.setAlignment(Qt.AlignmentFlag.AlignCenter)
        shortcut.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        layout.addWidget(shortcut)


class QuickActionPanel(QFrame):
    """Workflow launcher shown on the official home dashboard."""

    action_requested = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("QuickActionPanel")
        self.setAccessibleName("主流程快速入口")
        self._buttons: dict[str, QuickActionButton] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        header = QHBoxLayout()
        title = QLabel("主流程入口", self)
        title.setObjectName("QuickActionPanelTitle")
        subtitle = QLabel("统一从这里进入检测、训练、评估与接入流程", self)
        subtitle.setObjectName("QuickActionPanelSubtitle")
        header.addWidget(title)
        header.addWidget(subtitle, 1)
        root.addLayout(header)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)
        for index, action in enumerate(QUICK_ACTIONS, start=1):
            button = QuickActionButton(action, index, self)
            button.clicked.connect(lambda _checked=False, action_id=action.action_id: self.action_requested.emit(action_id))
            row = (index - 1) // 3
            col = (index - 1) % 3
            grid.addWidget(button, row, col)
            self._buttons[action.action_id] = button
        root.addLayout(grid)


__all__ = ["QuickActionButton", "QuickActionPanel"]
