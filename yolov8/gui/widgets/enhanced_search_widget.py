#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reusable search widget with a filter input and suggestion list."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QLineEdit, QListWidget, QVBoxLayout, QWidget


class EnhancedSearchWidget(QWidget):
    """Small search widget used by legacy GUI tests and lightweight dialogs."""

    search_changed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.search_input = QLineEdit(self)
        self.search_input.setPlaceholderText("Search...")
        self.result_list = QListWidget(self)

        layout = QVBoxLayout(self)
        layout.addWidget(self.search_input)
        layout.addWidget(self.result_list)

        self.search_input.textChanged.connect(self.search_changed.emit)

    def set_items(self, items: list[str]) -> None:
        self.result_list.clear()
        self.result_list.addItems(items)


__all__ = ["EnhancedSearchWidget"]
