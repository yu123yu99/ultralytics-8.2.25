#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""联合压缩页面。"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QFileDialog, QTableWidgetItem, QWidget

from yolov8.config.config_utils import GUIConfigManager
from yolov8.optimization.compression_pipeline_config import (
    load_compression_pipeline_config,
)
from yolov8.gui.widgets.compression_page_helpers import _CompressionThread
from yolov8.gui.widgets.compression_page_sections import (
    install_compression_page_sections,
)
from yolov8.gui.widgets.gui_defaults import get_gui_default
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.optimization.pruning_config import (
    load_structural_pruning_config,
)
from yolov8.utils.common.env_config import get_config_manager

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
        self._data_config = ""
        self._output_dir = ""
        runtime_config = get_config_manager()
        self._pipeline_config = load_compression_pipeline_config(runtime_config)
        self._pruning_policy = load_structural_pruning_config(runtime_config)
        self._shutdown_timeout_ms = self._pipeline_config.shutdown_timeout_ms
        self._build_ui()

    def _choose_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择模型权重文件",
            str(get_gui_default("compression.model_dialog_initial_dir")),
            "权重文件 (*.pt)",
        )
        if path:
            self._model_path = path
            self._model_lbl.setText(Path(path).name)

    def _choose_output(self) -> None:
        path = QFileDialog.getExistingDirectory(
            self,
            "选择输出目录",
            str(get_gui_default("compression.output_dialog_initial_dir")),
        )
        if path:
            self._output_dir = path
            self._out_lbl.setText(Path(path).name)

    def _choose_data(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择验收数据集配置",
            str(get_gui_default("compression.dataset_dialog_initial_dir")),
            "YAML 文件 (*.yaml *.yml)",
        )
        if path:
            self._data_config = path
            self._data_lbl.setText(Path(path).name)

    def _resolve_default_model_path(self) -> bool:
        try:
            from yolov8.utils.common.path import get_path_helper

            model_path = get_path_helper()._resolve_path(
                self._config.get_model_path()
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
        if self._chk_prune.isChecked():
            methods.append("pruning")
        if self._chk_quant.isChecked():
            methods.append("quantization")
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
        if not self._data_config:
            ToastNotification.show_message(
                "请选择用于精度验收和量化校准的数据集 YAML。",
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
            data_config=self._data_config,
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
            method_key = str(stage.get("method", ""))
            self._table.setItem(
                row,
                0,
                QTableWidgetItem(str(stage.get("stage", row + 1))),
            )
            self._table.setItem(
                row,
                1,
                QTableWidgetItem(_METHOD_LABELS.get(method_key, method_key)),
            )
            self._table.setItem(
                row,
                2,
                QTableWidgetItem(
                    f"{float(stage.get('compression_ratio', 0.0)):.1%}"
                ),
            )
            self._table.setItem(
                row,
                3,
                QTableWidgetItem(
                    f"{float(stage.get('accuracy_drop', 0.0)):.4f}"
                ),
            )

        errors = [str(item) for item in result.get("errors", []) if item]
        if result.get("cancelled"):
            self._append_log("[已取消] 压缩流程已停止。")
            ToastNotification.show_message("压缩流程已取消。", level="WARN")
        elif not result.get("success"):
            message = errors[-1] if errors else "没有生成可用的压缩模型"
            self._append_log(f"[失败] {message}")
            ToastNotification.show_message(
                f"压缩失败: {message[:50]}",
                level="ERROR",
            )
        else:
            final_ratio = float(result.get("total_compression_ratio", 0.0))
            level = "WARN" if result.get("partial_success") else "OK"
            ToastNotification.show_message(
                f"压缩完成，总压缩率: {final_ratio:.1%}",
                level=level,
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

    def closeEvent(self, event: QCloseEvent) -> None:
        thread = self._thread
        if thread is not None and thread.isRunning():
            thread.requestInterruption()
            if not thread.wait(self._shutdown_timeout_ms):
                self._append_log("[等待] 正在结束当前压缩阶段，请稍候。")
                event.ignore()
                return
        event.accept()


install_compression_page_sections(CompressionPage)


__all__ = ["CompressionPage"]
