#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dataset checking dialog with a simple, real filesystem scan."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtWidgets import (
    QFileDialog,
    QDialog,
    QHBoxLayout,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
)


class DatasetCheckDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("数据集检查")
        self.setMinimumSize(560, 420)

        self.dataset_path_edit = QLineEdit(self)
        self.results_display = QTextEdit(self)
        self.results_display.setReadOnly(True)

        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        top_row = QHBoxLayout()
        top_row.addWidget(self.dataset_path_edit)

        browse_button = QPushButton("浏览", self)
        browse_button.clicked.connect(self.browse_dataset)
        top_row.addWidget(browse_button)

        check_button = QPushButton("开始检查", self)
        check_button.clicked.connect(self.start_check)
        top_row.addWidget(check_button)
        layout.addLayout(top_row)
        layout.addWidget(self.results_display)

    def browse_dataset(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "选择数据集目录")
        if directory:
            self.dataset_path_edit.setText(directory)

    def check_dataset(self, dataset_path: str) -> dict:
        root = Path(dataset_path)
        image_files = [path for path in root.rglob("*") if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
        label_files = [path for path in root.rglob("*") if path.suffix.lower() in {".txt", ".xml", ".json"}]
        return {
            "exists": root.exists(),
            "image_count": len(image_files),
            "label_count": len(label_files),
        }

    def start_check(self) -> None:
        dataset_path = self.dataset_path_edit.text().strip()
        if not dataset_path:
            QMessageBox.warning(self, "缺少路径", "请先选择要检查的数据集目录。")
            return

        result = self.check_dataset(dataset_path)
        self.results_display.setPlainText(
            "\n".join(
                [
                    f"目录存在: {result['exists']}",
                    f"图片文件数: {result['image_count']}",
                    f"标签文件数: {result['label_count']}",
                ]
            )
        )


__all__ = ["DatasetCheckDialog"]
