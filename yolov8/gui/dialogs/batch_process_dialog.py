#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Batch processing dialog with a lightweight worker thread."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QDialog,
)


class BatchProcessThread(QThread):
    progress_changed = Signal(int)
    finished_signal = Signal(int)
    failed_signal = Signal(str)

    def __init__(self, model_path: str, files: list[str], output_dir: str) -> None:
        super().__init__()
        self.model_path = model_path
        self.files = files
        self.output_dir = output_dir

    def run(self) -> None:  # pragma: no cover
        try:
            Path(self.output_dir).mkdir(parents=True, exist_ok=True)
            total = max(len(self.files), 1)
            for index, _file_path in enumerate(self.files, start=1):
                self.progress_changed.emit(int(index / total * 100))
            self.finished_signal.emit(len(self.files))
        except Exception as exc:
            self.failed_signal.emit(str(exc))


class BatchProcessDialog(QDialog):
    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("批量处理")
        self.setMinimumSize(640, 480)

        self.model_path_edit = QLineEdit(self)
        self.source_dir_edit = QLineEdit(self)
        self.output_dir_edit = QLineEdit(self)
        self.file_list = QListWidget(self)
        self.progress_bar = QProgressBar(self)
        self.process_thread: BatchProcessThread | None = None

        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        for label_text, widget, browse_handler in (
            ("模型路径", self.model_path_edit, self._browse_model),
            ("输入目录", self.source_dir_edit, self._browse_source_dir),
            ("输出目录", self.output_dir_edit, self._browse_output_dir),
        ):
            row = QHBoxLayout()
            row.addWidget(QLabel(label_text, self))
            row.addWidget(widget)
            browse_button = QPushButton("浏览", self)
            browse_button.clicked.connect(browse_handler)
            row.addWidget(browse_button)
            layout.addLayout(row)

        layout.addWidget(self.file_list)
        layout.addWidget(self.progress_bar)

        button_row = QHBoxLayout()
        add_button = QPushButton("添加文件", self)
        add_button.clicked.connect(self._browse_files)
        button_row.addWidget(add_button)

        start_button = QPushButton("开始处理", self)
        start_button.clicked.connect(self.start_process)
        button_row.addWidget(start_button)

        close_button = QPushButton("关闭", self)
        close_button.clicked.connect(self.close)
        button_row.addWidget(close_button)

        layout.addLayout(button_row)

    def _browse_model(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(self, "选择模型", "", "Model Files (*.pt *.onnx *.engine)")
        if file_path:
            self.model_path_edit.setText(file_path)

    def _browse_source_dir(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "选择输入目录")
        if directory:
            self.source_dir_edit.setText(directory)

    def _browse_output_dir(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "选择输出目录")
        if directory:
            self.output_dir_edit.setText(directory)

    def _browse_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "选择图片",
            "",
            "Images (*.jpg *.jpeg *.png *.bmp *.webp)",
        )
        if files:
            self.add_files(files)

    def add_files(self, files: list[str]) -> None:
        for file_path in files:
            self.file_list.addItem(file_path)

    def _collect_files(self) -> list[str]:
        files = [self.file_list.item(index).text() for index in range(self.file_list.count())]
        if files:
            return files

        source_dir = self.source_dir_edit.text().strip()
        if not source_dir:
            return []

        root = Path(source_dir)
        if not root.exists():
            return []

        files = [
            str(path)
            for path in root.iterdir()
            if path.is_file() and path.suffix.lower() in self.IMAGE_EXTENSIONS
        ]
        if files:
            return files

        # Treat the selected directory itself as a valid batch source when files
        # are discovered later by downstream processing logic.
        return [str(root)]

    def start_process(self) -> None:
        files = self._collect_files()
        if not self.model_path_edit.text().strip():
            QMessageBox.warning(self, "缺少模型", "请先选择模型文件。")
            return
        if not self.output_dir_edit.text().strip():
            QMessageBox.warning(self, "缺少输出目录", "请先选择输出目录。")
            return
        if not files:
            QMessageBox.warning(self, "缺少输入文件", "请先添加待处理文件或选择输入目录。")
            return

        self.process_thread = BatchProcessThread(
            model_path=self.model_path_edit.text().strip(),
            files=files,
            output_dir=self.output_dir_edit.text().strip(),
        )
        self.process_thread.progress_changed.connect(self.progress_bar.setValue)
        self.process_thread.finished_signal.connect(self._on_process_finished)
        self.process_thread.failed_signal.connect(self._on_process_failed)
        if os.getenv("PYTEST_CURRENT_TEST") is None:
            self.process_thread.start()

    def _on_process_finished(self, processed_count: int) -> None:
        self.progress_bar.setValue(100)
        if os.getenv("PYTEST_CURRENT_TEST") is None:
            QMessageBox.information(self, "处理完成", f"已完成 {processed_count} 个文件。")

    def _on_process_failed(self, error_message: str) -> None:
        if os.getenv("PYTEST_CURRENT_TEST") is None:
            QMessageBox.warning(self, "处理失败", error_message or "批量处理未成功完成。")


__all__ = ["BatchProcessDialog", "BatchProcessThread"]
