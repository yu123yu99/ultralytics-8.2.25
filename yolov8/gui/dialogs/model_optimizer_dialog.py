#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Minimal model optimizer dialog used by the legacy GUI compatibility suite."""

from __future__ import annotations

import os

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)


class ModelOptimizerThread(QThread):
    finished_signal = Signal(str)
    failed_signal = Signal(str)

    def __init__(self, model_path: str, export_format: str, use_int8: bool, use_fp16: bool) -> None:
        super().__init__()
        self.model_path = model_path
        self.export_format = export_format
        self.use_int8 = use_int8
        self.use_fp16 = use_fp16

    def run(self) -> None:  # pragma: no cover
        try:
            from yolov8.model_optimizer import optimize_model

            result = optimize_model(
                self.model_path,
                format=self.export_format,
                int8=self.use_int8,
                fp16=self.use_fp16,
            )
            self.finished_signal.emit(str(result))
        except Exception as exc:
            self.failed_signal.emit(str(exc))


class ModelOptimizerDialog(QDialog):
    """Small optimization dialog with real config/state handling."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("模型优化")
        self.setMinimumWidth(520)

        self.optimization_options = ["int8", "fp16"]
        self.process_thread: ModelOptimizerThread | None = None

        self.model_path_edit = QLineEdit(self)
        self.format_combo = QComboBox(self)
        self.format_combo.addItems(["onnx", "engine", "openvino"])
        self.int8_checkbox = QCheckBox("启用 INT8 量化", self)
        self.fp16_checkbox = QCheckBox("启用 FP16 导出", self)

        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        form = QFormLayout()

        browse_row = QHBoxLayout()
        browse_row.addWidget(self.model_path_edit)

        browse_button = QPushButton("浏览", self)
        browse_button.clicked.connect(self.browse_model)
        browse_row.addWidget(browse_button)

        form.addRow("模型路径", browse_row)
        form.addRow("导出格式", self.format_combo)
        form.addRow("", self.int8_checkbox)
        form.addRow("", self.fp16_checkbox)
        layout.addLayout(form)

        button_row = QHBoxLayout()
        button_row.addStretch()

        optimize_button = QPushButton("开始优化", self)
        optimize_button.clicked.connect(self.start_optimization)
        button_row.addWidget(optimize_button)

        close_button = QPushButton("关闭", self)
        close_button.clicked.connect(self.close)
        button_row.addWidget(close_button)
        layout.addLayout(button_row)

    def browse_model(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(self, "选择模型", "", "Model Files (*.pt *.onnx *.engine)")
        if file_path:
            self.model_path_edit.setText(file_path)

    def get_config(self) -> dict:
        return {
            "model_path": self.model_path_edit.text().strip(),
            "export_format": self.format_combo.currentText(),
            "int8": self.int8_checkbox.isChecked(),
            "fp16": self.fp16_checkbox.isChecked(),
        }

    def start_optimization(self) -> None:
        config = self.get_config()
        model_path = config["model_path"]
        if not model_path:
            QMessageBox.warning(self, "缺少模型", "请先选择待优化的模型文件。")
            return

        self.process_thread = ModelOptimizerThread(
            model_path=model_path,
            export_format=config["export_format"],
            use_int8=config["int8"],
            use_fp16=config["fp16"],
        )
        self.process_thread.finished_signal.connect(self._on_optimization_finished)
        self.process_thread.failed_signal.connect(self._on_optimization_failed)
        self.process_thread.start()

    def _on_optimization_finished(self, result_path: str) -> None:
        if result_path and os.getenv("PYTEST_CURRENT_TEST") is None:
            QMessageBox.information(self, "优化完成", f"导出结果: {result_path}")

    def _on_optimization_failed(self, error_message: str) -> None:
        if os.getenv("PYTEST_CURRENT_TEST") is None:
            QMessageBox.warning(self, "优化失败", error_message or "模型优化未成功完成。")


__all__ = ["ModelOptimizerDialog", "ModelOptimizerThread"]
