#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""联合压缩页面。"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from PySide6.QtWidgets import QFileDialog, QTableWidgetItem, QWidget

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.compression_page_helpers import _CompressionThread
from yolov8.gui.widgets.compression_page_sections import (
    install_compression_page_sections,
)
from yolov8.gui.widgets.toast_notification import ToastNotification

logger = logging.getLogger(__name__)

_METHOD_LABELS = {
    "quantization": "量化",
    "pruning": "剪枝",
    "distillation": "蒸馏",
}


class CompressionPage(QWidget):
    """统一模型压缩流程页面。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._thread: Optional[_CompressionThread] = None
        self._model_path = ""
        self._output_dir = ""
        self._build_ui()

    def _choose_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择模型权重文件",
            "",
            "权重文件 (*.pt)",
        )
        if path:
            self._model_path = path
            self._model_lbl.setText(Path(path).name)

    def _choose_output(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "选择输出目录")
        if path:
            self._output_dir = path
            self._out_lbl.setText(Path(path).name)

    def _resolve_default_model_path(self) -> bool:
        try:
            from yolov8.utils.common.path import get_path_helper

            model_path = get_path_helper()._resolve_path(
                self._config.get_model_path("yolov8/weights/yolov8n.pt")
            )
            self._model_path = str(model_path)
            self._model_lbl.setText(Path(self._model_path).name)
            return True
        except Exception:
            ToastNotification.show_message(
                "请先选择模型权重文件。",
                level="WARN",
            )
            return False

    def _collect_methods(self) -> list[str]:
        methods = []
        if self._chk_quant.isChecked():
            methods.append("quantization")
        if self._chk_prune.isChecked():
            methods.append("pruning")
        if self._chk_distill.isChecked():
            methods.append("distillation")
        return methods

    def _on_run(self) -> None:
        if self._thread and self._thread.isRunning():
            return

        if not self._model_path and not self._resolve_default_model_path():
            return

        methods = self._collect_methods()
        if not methods:
            ToastNotification.show_message(
                "请至少启用一个压缩阶段。",
                level="WARN",
            )
            return

        self._log_edit.clear()
        self._table.setRowCount(0)
        self._btn_run.setEnabled(False)
        self._btn_run.setText("压缩中...")
        self._progress.setVisible(True)

        self._thread = _CompressionThread(
            model_path=self._model_path,
            output_dir=self._output_dir or "runs/compression",
            methods=methods,
            quant_type=self._quant_combo.currentData() or self._quant_combo.currentText().lower(),
            prune_ratio=self._prune_spin.value(),
            min_accuracy=self._min_acc_spin.value(),
            parent=self,
        )
        self._thread.log_line.connect(self._append_log)
        self._thread.finished_ok.connect(self._on_done)
        self._thread.error_occurred.connect(self._on_error)
        self._thread.finished.connect(self._on_thread_finished)
        self._thread.start()
        ToastNotification.show_message("联合压缩流程已启动。", level="INFO")

    def _append_log(self, line: str) -> None:
        self._log_edit.append(line)
        scroll = self._log_edit.verticalScrollBar()
        scroll.setValue(scroll.maximum())

    def _on_done(self, result: dict) -> None:
        stages = result.get("stages", [])
        self._table.setRowCount(len(stages))
        for row, stage in enumerate(stages):
            method_key = str(stage["method"])
            self._table.setItem(row, 0, QTableWidgetItem(str(stage["stage"])))
            self._table.setItem(
                row,
                1,
                QTableWidgetItem(_METHOD_LABELS.get(method_key, method_key)),
            )
            self._table.setItem(
                row,
                2,
                QTableWidgetItem(f"{stage['compression_ratio']:.1%}"),
            )
            self._table.setItem(
                row,
                3,
                QTableWidgetItem(f"{stage['accuracy_drop']:.4f}"),
            )

        final_ratio = result.get("total_compression_ratio", 0)
        ToastNotification.show_message(
            f"压缩完成，总压缩率: {final_ratio:.1%}",
            level="OK",
        )

    def _on_error(self, msg: str) -> None:
        self._append_log(f"[错误] {msg}")
        ToastNotification.show_message(
            f"压缩失败: {msg[:50]}",
            level="ERROR",
        )

    def _on_thread_finished(self) -> None:
        self._btn_run.setEnabled(True)
        self._btn_run.setText("开始压缩")
        self._progress.setVisible(False)


install_compression_page_sections(CompressionPage)


__all__ = ["CompressionPage"]
