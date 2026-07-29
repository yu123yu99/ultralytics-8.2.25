#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Attention configuration dialog used by the compatibility GUI suite."""

from __future__ import annotations

import os
from typing import ClassVar

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)


class AttentionConfigDialog(QDialog):
    available_modules: ClassVar[list[str]] = ["se", "cbam", "ca", "eca"]

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("注意力模块配置")
        self.setMinimumWidth(480)

        self.attention_list = QListWidget(self)
        for module_name in self.available_modules:
            item = QListWidgetItem(module_name.upper())
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            self.attention_list.addItem(item)

        self.combination_combo = QComboBox(self)
        self.combination_combo.addItems(["serial", "parallel"])
        self.layers_edit = QLineEdit(self)
        self.layers_edit.setPlaceholderText("例如: 3,6,9")

        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        form = QFormLayout()
        form.addRow("模块列表", self.attention_list)
        form.addRow("组合方式", self.combination_combo)
        form.addRow("应用层", self.layers_edit)
        layout.addLayout(form)

        button_row = QHBoxLayout()
        button_row.addStretch()

        apply_button = QPushButton("应用", self)
        apply_button.clicked.connect(lambda: self.accept())
        button_row.addWidget(apply_button)

        close_button = QPushButton("关闭", self)
        close_button.clicked.connect(self.reject)
        button_row.addWidget(close_button)
        layout.addLayout(button_row)

    def get_current_config(self) -> dict:
        selected_modules = []
        for index in range(self.attention_list.count()):
            item = self.attention_list.item(index)
            if item.checkState() == Qt.CheckState.Checked:
                selected_modules.append(item.text().lower())

        layers = [
            int(part.strip())
            for part in self.layers_edit.text().split(",")
            if part.strip().isdigit()
        ]
        return {
            "modules": selected_modules,
            "combination_type": self.combination_combo.currentText(),
            "layers": layers,
        }

    def apply_config(self, config: dict) -> None:
        selected_modules = {str(module).lower() for module in config.get("modules", [])}
        for index in range(self.attention_list.count()):
            item = self.attention_list.item(index)
            item.setCheckState(
                Qt.CheckState.Checked if item.text().lower() in selected_modules else Qt.CheckState.Unchecked
            )

        combination_type = str(config.get("combination_type", "serial"))
        combo_index = self.combination_combo.findText(combination_type)
        if combo_index >= 0:
            self.combination_combo.setCurrentIndex(combo_index)

        layers = config.get("layers", [])
        self.layers_edit.setText(",".join(str(layer) for layer in layers))
        if os.getenv("PYTEST_CURRENT_TEST") is None:
            QMessageBox.information(self, "配置已更新", "注意力模块配置已应用。")


__all__ = ["AttentionConfigDialog"]
