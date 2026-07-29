#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Model export optimizer dialog with validated background execution."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QStyle,
    QVBoxLayout,
)

from yolov8.optimization.export_request import (
    ModelExportRequest,
    SUPPORTED_EXPORT_FORMATS,
    precision_capabilities,
)
from yolov8.gui.widgets.background_thread_lifecycle import (
    delete_thread_later,
    request_thread_stop,
    shutdown_thread,
    thread_is_running,
)
from yolov8.gui.widgets.control_metrics import apply_action_button_metrics
from yolov8.gui.widgets.gui_defaults import get_gui_int_default


class ModelOptimizerThread(QThread):
    finished_signal = Signal(str)
    failed_signal = Signal(str)
    cancelled_signal = Signal()

    def __init__(
        self,
        model_path: str,
        export_format: str,
        use_int8: bool,
        use_fp16: bool,
        optimize_func: Callable[..., Any] | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.model_path = model_path
        self.export_format = export_format
        self.use_int8 = use_int8
        self.use_fp16 = use_fp16
        self._optimize_func = optimize_func

    def request_stop(self) -> None:
        self.requestInterruption()

    def run(self) -> None:  # pragma: no cover
        try:
            if self.isInterruptionRequested():
                self.cancelled_signal.emit()
                return
            optimize_model = self._optimize_func
            if optimize_model is None:
                from yolov8.model_optimizer import optimize_model

            result = optimize_model(
                self.model_path,
                format=self.export_format,
                int8=self.use_int8,
                fp16=self.use_fp16,
            )
            if self.isInterruptionRequested():
                self.cancelled_signal.emit()
            else:
                self.finished_signal.emit(str(result))
        except Exception as exc:
            if self.isInterruptionRequested():
                self.cancelled_signal.emit()
            else:
                self.failed_signal.emit(str(exc))


class ModelOptimizerDialog(QDialog):
    """Export a PyTorch model without blocking or orphaning GUI threads."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("模型优化")
        self.setMinimumWidth(520)

        self.optimization_options = ["int8", "fp16"]
        self.process_thread: ModelOptimizerThread | None = None

        self.model_path_edit = QLineEdit(self)
        self.format_combo = QComboBox(self)
        self.format_combo.addItems(SUPPORTED_EXPORT_FORMATS)
        self.int8_checkbox = QCheckBox("启用 INT8 量化", self)
        self.fp16_checkbox = QCheckBox("启用 FP16 导出", self)
        self.status_label = QLabel("请选择 PyTorch 模型和目标格式", self)
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 0)
        self.progress_bar.hide()

        self._build_ui()
        self.format_combo.currentTextChanged.connect(self._refresh_precision_options)
        self.int8_checkbox.toggled.connect(self._on_int8_toggled)
        self.fp16_checkbox.toggled.connect(self._on_fp16_toggled)
        self._refresh_precision_options(self.format_combo.currentText())

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        form = QFormLayout()

        browse_row = QHBoxLayout()
        browse_row.addWidget(self.model_path_edit)

        browse_button = QPushButton("浏览", self)
        browse_button.setObjectName("BtnSecondary")
        browse_button.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_DialogOpenButton)
        )
        browse_button.setToolTip("选择 PyTorch 模型")
        browse_button.clicked.connect(self.browse_model)
        self.browse_button = browse_button
        browse_row.addWidget(browse_button)

        form.addRow("模型路径", browse_row)
        form.addRow("导出格式", self.format_combo)
        form.addRow("", self.int8_checkbox)
        form.addRow("", self.fp16_checkbox)
        layout.addLayout(form)
        layout.addWidget(self.status_label)
        layout.addWidget(self.progress_bar)

        button_row = QHBoxLayout()
        button_row.addStretch()

        self.optimize_button = QPushButton("开始优化", self)
        self.optimize_button.setObjectName("BtnPrimary")
        self.optimize_button.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay)
        )
        self.optimize_button.clicked.connect(self.start_optimization)
        apply_action_button_metrics(self.optimize_button)
        button_row.addWidget(self.optimize_button)

        self.cancel_button = QPushButton("取消优化", self)
        self.cancel_button.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_MediaStop)
        )
        self.cancel_button.setObjectName("BtnWarning")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel_optimization)
        apply_action_button_metrics(self.cancel_button)
        button_row.addWidget(self.cancel_button)

        self.close_button = QPushButton("关闭", self)
        self.close_button.setObjectName("BtnSecondary")
        self.close_button.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_DialogCloseButton)
        )
        self.close_button.clicked.connect(self.close)
        apply_action_button_metrics(self.close_button)
        button_row.addWidget(self.close_button)
        layout.addLayout(button_row)

    def browse_model(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择模型", "", "PyTorch Models (*.pt)"
        )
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
        if self.process_thread is not None and self.process_thread.isRunning():
            QMessageBox.information(self, "正在优化", "当前模型优化尚未结束，请稍候。")
            return

        config = self.get_config()
        try:
            request = ModelExportRequest.create(
                config["model_path"],
                export_format=config["export_format"],
                int8=config["int8"],
                fp16=config["fp16"],
            )
        except (FileNotFoundError, ValueError) as exc:
            QMessageBox.warning(self, "优化配置无效", str(exc))
            return

        self.process_thread = ModelOptimizerThread(
            model_path=str(request.model_path),
            export_format=request.export_format,
            use_int8=request.int8,
            use_fp16=request.fp16,
            parent=self,
        )
        self.process_thread.finished_signal.connect(self._on_optimization_finished)
        self.process_thread.failed_signal.connect(self._on_optimization_failed)
        self.process_thread.cancelled_signal.connect(self._on_optimization_cancelled)
        self.process_thread.finished.connect(self._on_thread_finished)
        self._set_running_state(True)
        self.process_thread.start()

    def _on_optimization_finished(self, result_path: str) -> None:
        self.status_label.setText(f"优化完成：{Path(result_path).name}")
        if result_path:
            QMessageBox.information(self, "优化完成", f"导出结果: {result_path}")

    def _on_optimization_failed(self, error_message: str) -> None:
        self.status_label.setText("优化失败，请检查模型、格式和运行环境")
        QMessageBox.warning(self, "优化失败", error_message or "模型优化未成功完成。")

    def cancel_optimization(self) -> None:
        if not thread_is_running(self.process_thread):
            return
        request_thread_stop(self.process_thread)
        self.cancel_button.setEnabled(False)
        self.status_label.setText("正在取消，等待当前导出步骤结束...")

    def _on_optimization_cancelled(self) -> None:
        self.status_label.setText("模型优化已取消。")

    def _on_thread_finished(self) -> None:
        thread = self.process_thread
        self.process_thread = None
        self._set_running_state(False)
        delete_thread_later(thread)

    def _set_running_state(self, running: bool) -> None:
        self.model_path_edit.setEnabled(not running)
        self.browse_button.setEnabled(not running)
        self.format_combo.setEnabled(not running)
        self.int8_checkbox.setEnabled(
            not running
            and "int8" in precision_capabilities(self.format_combo.currentText())
        )
        self.fp16_checkbox.setEnabled(not running)
        self.optimize_button.setEnabled(not running)
        self.cancel_button.setEnabled(running)
        self.close_button.setEnabled(True)
        self.progress_bar.setVisible(running)
        if running:
            self.status_label.setText("正在导出并校验模型产物...")

    def _refresh_precision_options(self, export_format: str) -> None:
        capabilities = precision_capabilities(export_format)
        supports_int8 = "int8" in capabilities
        self.int8_checkbox.setEnabled(supports_int8)
        if not supports_int8:
            self.int8_checkbox.setChecked(False)
        self.int8_checkbox.setToolTip("仅 TensorRT engine 导出支持 INT8")

    def _on_int8_toggled(self, checked: bool) -> None:
        if checked and self.fp16_checkbox.isChecked():
            self.fp16_checkbox.setChecked(False)

    def _on_fp16_toggled(self, checked: bool) -> None:
        if checked and self.int8_checkbox.isChecked():
            self.int8_checkbox.setChecked(False)

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self.shutdown_background_tasks():
            QMessageBox.information(
                self,
                "优化进行中",
                "当前导出步骤仍在停止，请稍后再次关闭。",
            )
            event.ignore()
            return
        super().closeEvent(event)

    def reject(self) -> None:
        if not self.shutdown_background_tasks():
            QMessageBox.information(
                self,
                "优化进行中",
                "当前导出步骤仍在停止，请稍后再次关闭。",
            )
            return
        super().reject()

    def shutdown_background_tasks(self, timeout_ms: int | None = None) -> bool:
        thread = self.process_thread
        if thread is None:
            return True
        if timeout_ms is None:
            timeout_ms = get_gui_int_default(
                "model_optimizer_dialog.background_thread_shutdown_timeout_ms"
            )
        if not shutdown_thread(thread, timeout_ms):
            return False
        if self.process_thread is thread:
            self.process_thread = None
        delete_thread_later(thread)
        self._set_running_state(False)
        return True


__all__ = ["ModelOptimizerDialog", "ModelOptimizerThread"]
