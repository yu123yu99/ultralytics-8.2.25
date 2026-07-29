#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Batch processing dialog with a lightweight worker thread."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QCloseEvent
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

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.background_thread_lifecycle import (
    delete_thread_later,
    shutdown_thread,
)
from yolov8.gui.widgets.gui_defaults import get_gui_int_default
from yolov8.utils.media_sources import IMAGE_EXTENSIONS, iter_image_files, result_image_path
from yolov8.utils.yolo_family_adapter import load_yolo_family_model


class BatchProcessThread(QThread):
    progress_changed = Signal(int)
    finished_signal = Signal(int)
    failed_signal = Signal(str)
    file_finished = Signal(str, str)
    summary_ready = Signal(dict)
    cancelled_signal = Signal(dict)

    def __init__(
        self,
        model_path: str,
        files: list[str],
        output_dir: str,
        source_root: str | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.model_path = model_path
        self.files = files
        self.output_dir = output_dir
        self.source_root = source_root
        self.outputs: list[str] = []
        self.failures: list[dict[str, str]] = []
        self._config = GUIConfigManager()

    def request_stop(self) -> None:
        self.requestInterruption()

    def _summary(self, *, cancelled: bool) -> dict:
        return {
            "processed": len(self.outputs),
            "failed": len(self.failures),
            "outputs": list(self.outputs),
            "failures": list(self.failures),
            "output_dir": str(self.output_dir),
            "cancelled": cancelled,
        }

    def _predict_kwargs(self) -> dict:
        params = self._config.get_prediction_params()
        return {
            "conf": params["conf"],
            "iou": params["iou"],
            "imgsz": params["imgsz"],
            "device": params["device"],
            "verbose": False,
        }

    def _save_result(self, result, file_path: str) -> str:
        output_suffix = str(self._config.get("gui.batch_processing.output_suffix", "_pred"))
        preserve_tree = bool(self._config.get("gui.batch_processing.preserve_input_tree", True))
        destination = result_image_path(
            file_path,
            self.output_dir,
            suffix=output_suffix,
            relative_to=self.source_root,
            preserve_tree=preserve_tree,
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        if callable(getattr(result, "save", None)):
            result.save(filename=str(destination))
        else:
            import cv2

            cv2.imwrite(str(destination), result.plot())
        return str(destination)

    def run(self) -> None:
        try:
            Path(self.output_dir).mkdir(parents=True, exist_ok=True)
            model, _profile = load_yolo_family_model(self.model_path)
            predict_kwargs = self._predict_kwargs()
            total = max(len(self.files), 1)
            for index, file_path in enumerate(self.files, start=1):
                if self.isInterruptionRequested():
                    break
                source = Path(file_path)
                if not source.is_file() or source.suffix.lower() not in IMAGE_EXTENSIONS:
                    reason = "unsupported or missing image file"
                    self.failures.append({"file": str(file_path), "error": reason})
                    self.file_finished.emit(str(file_path), "")
                    self.progress_changed.emit(int(index / total * 100))
                    continue
                try:
                    results = model.predict(str(source), **predict_kwargs)
                    if not results:
                        raise RuntimeError("model returned no prediction result")
                    saved_path = self._save_result(results[0], str(source))
                    self.outputs.append(saved_path)
                    self.file_finished.emit(str(source), saved_path)
                except Exception as exc:
                    self.failures.append({"file": str(file_path), "error": str(exc)})
                    self.file_finished.emit(str(file_path), "")
                self.progress_changed.emit(int(index / total * 100))
            cancelled = self.isInterruptionRequested()
            summary = self._summary(cancelled=cancelled)
            self.summary_ready.emit(summary)
            if cancelled:
                self.cancelled_signal.emit(summary)
                return
            if self.failures and not self.outputs:
                self.failed_signal.emit(self.failures[0]["error"])
            self.finished_signal.emit(len(self.outputs))
        except Exception as exc:
            if self.isInterruptionRequested():
                summary = self._summary(cancelled=True)
                self.summary_ready.emit(summary)
                self.cancelled_signal.emit(summary)
            else:
                self.failed_signal.emit(str(exc))


class BatchProcessDialog(QDialog):
    IMAGE_EXTENSIONS = IMAGE_EXTENSIONS

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("批量处理")
        self.setMinimumSize(640, 480)
        self._config = GUIConfigManager()
        self._last_batch_summary: dict | None = None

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

        self.start_button = QPushButton("开始处理", self)
        self.start_button.clicked.connect(self.start_process)
        button_row.addWidget(self.start_button)

        self.cancel_button = QPushButton("取消处理", self)
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel_process)
        button_row.addWidget(self.cancel_button)

        self.close_button = QPushButton("关闭", self)
        self.close_button.clicked.connect(self.close)
        button_row.addWidget(self.close_button)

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

        recursive = bool(self._config.get("gui.batch_processing.recursive_input", True))
        return [str(path) for path in iter_image_files(root, recursive=recursive)]

    def start_process(self) -> None:
        if self.process_thread is not None and self.process_thread.isRunning():
            return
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
            source_root=self.source_dir_edit.text().strip(),
            parent=self,
        )
        self._set_running_state(True)
        self.process_thread.progress_changed.connect(self.progress_bar.setValue)
        self.process_thread.summary_ready.connect(self._on_process_summary)
        self.process_thread.finished_signal.connect(self._on_process_finished)
        self.process_thread.failed_signal.connect(self._on_process_failed)
        self.process_thread.cancelled_signal.connect(self._on_process_cancelled)
        self.process_thread.finished.connect(self._on_thread_finished)
        self.process_thread.finished.connect(self.process_thread.deleteLater)
        if os.getenv("PYTEST_CURRENT_TEST") is None:
            self.process_thread.start()

    def cancel_process(self) -> None:
        thread = self.process_thread
        if thread is None or not thread.isRunning():
            return
        thread.request_stop()
        self.cancel_button.setEnabled(False)
        self.progress_bar.setFormat("正在取消，等待当前图片处理完成...")

    def _on_process_summary(self, summary: dict) -> None:
        self._last_batch_summary = dict(summary or {})
        for failure in self._last_batch_summary.get("failures", []):
            file_path = Path(str(failure.get("file", ""))).name or str(failure.get("file", ""))
            self.file_list.addItem(f"FAILED: {file_path} - {failure.get('error', '')}")

    def _on_process_finished(self, processed_count: int) -> None:
        self.progress_bar.setValue(100)
        if os.getenv("PYTEST_CURRENT_TEST") is None:
            QMessageBox.information(self, "处理完成", f"已完成 {processed_count} 个文件。")

    def _on_process_failed(self, error_message: str) -> None:
        if os.getenv("PYTEST_CURRENT_TEST") is None:
            QMessageBox.warning(self, "处理失败", error_message or "批量处理未成功完成。")

    def _on_process_cancelled(self, summary: dict) -> None:
        self.progress_bar.setFormat(
            "已取消：完成 %v%，保留已生成结果"
        )
        self.file_list.addItem(
            "CANCELLED: "
            f"已处理 {int(summary.get('processed', 0))}，"
            f"失败 {int(summary.get('failed', 0))}"
        )

    def _on_thread_finished(self) -> None:
        self.process_thread = None
        self._set_running_state(False)

    def _set_running_state(self, running: bool) -> None:
        self.start_button.setEnabled(not running)
        self.cancel_button.setEnabled(running)
        self.close_button.setEnabled(True)
        if running:
            self.progress_bar.setFormat("%p%")

    def shutdown_background_tasks(self, timeout_ms: int | None = None) -> bool:
        thread = self.process_thread
        if thread is None:
            return True
        if timeout_ms is None:
            timeout_ms = get_gui_int_default(
                "batch_process_dialog.background_thread_shutdown_timeout_ms"
            )
        if not shutdown_thread(thread, timeout_ms):
            return False
        if self.process_thread is thread:
            self.process_thread = None
        delete_thread_later(thread)
        return True

    def reject(self) -> None:
        if not self.shutdown_background_tasks():
            self.progress_bar.setFormat("任务仍在停止，请稍后再次关闭")
            return
        super().reject()

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self.shutdown_background_tasks():
            self.progress_bar.setFormat("任务仍在停止，请稍后再次关闭")
            event.ignore()
            return
        super().closeEvent(event)


__all__ = ["BatchProcessDialog", "BatchProcessThread"]
