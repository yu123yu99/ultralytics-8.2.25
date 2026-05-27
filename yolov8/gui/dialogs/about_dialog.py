#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""关于对话框。"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QLabel, QVBoxLayout

from yolov8.config.config_utils import GUIConfigManager


class AboutDialog(QDialog):
    """显示项目版本和简要说明。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("关于 YOLOv8")
        self.setMinimumSize(420, 220)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        title = QLabel("YOLOv8 综合平台", self)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setObjectName("AboutTitle")
        layout.addWidget(title)

        description = QLabel(
            "提供训练、推理、部署与运维相关能力的统一图形界面与命令行入口。",
            self,
        )
        description.setWordWrap(True)
        description.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(description)

        version = QLabel(f"版本：{self._resolve_display_version()}", self)
        version.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(version)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, self)
        buttons.rejected.connect(self.reject)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)

    @staticmethod
    def _resolve_display_version() -> str:
        try:
            return str(GUIConfigManager().get("version", "8.4.19"))
        except Exception:
            return "8.4.19"
