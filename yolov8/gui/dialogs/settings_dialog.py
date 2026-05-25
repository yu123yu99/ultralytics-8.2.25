#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""设置对话框。"""

from __future__ import annotations

from PySide6.QtWidgets import QDialog, QDialogButtonBox, QVBoxLayout

from yolov8.gui.widgets.settings_page import SettingsPage


class SettingsDialog(QDialog):
    """将系统设置页封装为独立对话框。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("系统设置")
        self.setMinimumSize(980, 720)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        self.settings_page = SettingsPage(self)
        layout.addWidget(self.settings_page)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Close,
            self,
        )
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)
