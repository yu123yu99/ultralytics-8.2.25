#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Simple command palette dialog."""

from __future__ import annotations

from typing import ClassVar

from PySide6.QtWidgets import QDialog, QHBoxLayout, QListWidget, QPushButton, QVBoxLayout

from yolov8.gui.widgets.enhanced_search_widget import EnhancedSearchWidget


class CommandPanelDialog(QDialog):
    COMMANDS: ClassVar[list[str]] = [
        "Open Project",
        "Start Detection",
        "Start Training",
        "Open Settings",
        "Open Model Marketplace",
    ]

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("命令面板")
        self.setMinimumSize(520, 360)

        self.search_widget = EnhancedSearchWidget(self)
        self.search_widget.set_items(self.COMMANDS)
        self.command_list: QListWidget = self.search_widget.result_list
        self.search_widget.search_changed.connect(self._filter_commands)

        layout = QVBoxLayout(self)
        layout.addWidget(self.search_widget)

        button_row = QHBoxLayout()
        button_row.addStretch()
        run_button = QPushButton("执行", self)
        run_button.clicked.connect(self.accept)
        button_row.addWidget(run_button)

        close_button = QPushButton("关闭", self)
        close_button.clicked.connect(self.reject)
        button_row.addWidget(close_button)
        layout.addLayout(button_row)

    def _filter_commands(self, keyword: str) -> None:
        lowered = keyword.strip().lower()
        self.command_list.clear()
        filtered = [command for command in self.COMMANDS if not lowered or lowered in command.lower()]
        self.command_list.addItems(filtered)


__all__ = ["CommandPanelDialog"]
