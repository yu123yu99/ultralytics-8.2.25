#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dialog for displaying recoverable runtime errors."""

from __future__ import annotations

from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QTextEdit, QVBoxLayout


class ErrorRecoveryDialog(QDialog):
    def __init__(self, error_type: str, message: str, context: str = "", parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("错误恢复")
        self.setMinimumSize(480, 320)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(f"错误类型: {error_type}", self))

        details = QTextEdit(self)
        details.setReadOnly(True)
        details.setPlainText(f"{message}\n\n上下文:\n{context}")
        layout.addWidget(details)

        button_row = QHBoxLayout()
        button_row.addStretch()

        retry_button = QPushButton("重试", self)
        retry_button.clicked.connect(self.accept)
        button_row.addWidget(retry_button)

        close_button = QPushButton("关闭", self)
        close_button.clicked.connect(self.reject)
        button_row.addWidget(close_button)
        layout.addLayout(button_row)


__all__ = ["ErrorRecoveryDialog"]
