#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Simple welcome wizard dialog."""

from __future__ import annotations

from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout


class WelcomeWizardDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("欢迎向导")
        self.setMinimumWidth(420)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("欢迎使用 YOLOv8 GUI。", self))

        button_row = QHBoxLayout()
        button_row.addStretch()

        self.next_button = QPushButton("Next", self)
        self.next_button.clicked.connect(self.accept)
        button_row.addWidget(self.next_button)

        self.finish_button = QPushButton("Finish", self)
        self.finish_button.clicked.connect(self.accept)
        button_row.addWidget(self.finish_button)
        layout.addLayout(button_row)


__all__ = ["WelcomeWizardDialog"]
