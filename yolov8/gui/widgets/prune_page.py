#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""剪枝页面。"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QFileDialog, QWidget

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.utils.open_path import open_path
from yolov8.gui.widgets.operation_status import (
    STATUS_ERROR,
    STATUS_SUCCESS,
    STATUS_WARNING,
    set_status_label,
)
from yolov8.gui.widgets.prune_page_config import load_prune_page_config
from yolov8.gui.widgets.prune_page_helpers import _PruneThread
from yolov8.gui.widgets.prune_page_sections import install_prune_page_sections
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.optimization.pruning_config import load_structural_pruning_config
from yolov8.utils.common.env_config import get_config_manager
from yolov8.utils.common.runtime_paths import resolve_configured_path


logger = logging.getLogger(__name__)


class PrunePage(QWidget):
    """提供经过产物验证的物理结构化通道剪枝。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        runtime_config = get_config_manager()
        page_config = load_prune_page_config(runtime_config)
        pruning_config = load_structural_pruning_config(runtime_config)
        self._model_dialog_initial_dir = str(
            resolve_configured_path(
                page_config.model_dialog_initial_dir,
                config=runtime_config,
            )
        )
        self._dataset_dialog_initial_dir = str(
            resolve_configured_path(
                page_config.dataset_dialog_initial_dir,
                config=runtime_config,
            )
        )
        self._shutdown_timeout_ms = page_config.shutdown_timeout_ms
        self._minimum_ratio = pruning_config.minimum_ratio
        self._maximum_ratio = pruning_config.maximum_ratio
        self._thread: Optional[_PruneThread] = None
        self._model_path = ""
        self._data_path = ""
        self._out_path = ""
        self._build_ui()

    def _set_status(self, message: str, object_name: str = "MutedText") -> None:
        set_status_label(self._status_lbl, message, object_name)

    def _show_open_result_warning(self, message: str) -> None:
        self._set_status(message, STATUS_WARNING)
        ToastNotification.show_message(message, level="WARN")

    def _show_open_result_error(self, action_label: str, exc: Exception) -> None:
        logger.exception("[PrunePage] %s failed", action_label)
        message = f"{action_label}失败：{exc}"
        self._set_status(message, STATUS_ERROR)
        ToastNotification.show_message(message, level="ERROR")

    def _on_choose_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择模型权重文件",
            self._model_dialog_initial_dir,
            "权重文件 (*.pt)",
        )
        if path:
            self._model_path = path
            self._model_lbl.setText(Path(path).name)

    def _on_choose_data(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择剪枝验收数据集配置",
            self._dataset_dialog_initial_dir,
            "YAML 文件 (*.yaml *.yml)",
        )
        if path:
            self._data_path = path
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

    def _on_run(self) -> None:
        if self._thread and self._thread.isRunning():
            return

        if not self._model_path and not self._resolve_default_model_path():
            return
        if not self._data_path:
            ToastNotification.show_message(
                "请先选择用于剪枝前后精度验收的数据集配置。",
                level="WARN",
            )
            return

        for label in self._metrics.values():
            label.setText("-")

        self._out_path = ""
        self._btn_open.setEnabled(False)
        self._progress.setValue(0)
        self._btn_run.setEnabled(False)
        self._btn_run.setText("剪枝中...")

        self._thread = _PruneThread(
            model_path=self._model_path,
            ratio=self._ratio_spin.value(),
            prune_type=self._type_combo.currentData() or self._type_combo.currentText(),
            data_config=self._data_path,
            parent=self,
        )
        self._thread.progress_changed.connect(
            lambda progress, message: (
                self._progress.setValue(progress),
                self._status_lbl.setText(message),
            )
        )
        self._thread.result_ready.connect(self._on_result)
        self._thread.error_occurred.connect(self._on_error)
        self._thread.finished.connect(self._on_finished)
        self._thread.start()

        ToastNotification.show_message("模型剪枝已开始。", level="INFO")

    def _on_result(self, result: dict) -> None:
        output_path = Path(str(result.get("pruned_model_path", "")))
        if (
            not result.get("verified")
            or not result.get("quality_verified")
            or not output_path.is_file()
        ):
            self._on_error("剪枝任务未返回经过验证的模型产物")
            return
        self._metrics["original_size_mb"].setText(
            f"{result.get('original_size_mb', 0):.2f}"
        )
        self._metrics["pruned_size_mb"].setText(
            f"{result.get('pruned_size_mb', 0):.2f}"
        )
        self._metrics["compression_ratio"].setText(
            f"{result.get('compression_ratio', 0):.1f}"
        )
        self._metrics["parameter_reduction_ratio"].setText(
            f"{result.get('parameter_reduction_ratio', 0) * 100:.1f}"
        )
        self._metrics["macs_reduction_ratio"].setText(
            f"{result.get('macs_reduction_ratio', 0) * 100:.1f}"
        )
        self._metrics["baseline_map50"].setText(
            f"{result.get('baseline_map50', 0):.4f}"
        )
        self._metrics["pruned_map50"].setText(
            f"{result.get('pruned_map50', 0):.4f}"
        )
        self._metrics["map50_retention"].setText(
            f"{result.get('map50_retention', 0) * 100:.1f}"
        )
        self._out_path = str(output_path.resolve())
        self._btn_open.setEnabled(bool(self._out_path))
        self._set_status(
            "结构化剪枝完成，产物与 mAP50 质量门禁均已验证。",
            STATUS_SUCCESS,
        )
        ToastNotification.show_message(
            "结构化剪枝完成："
            f"参数减少 {result.get('parameter_reduction_ratio', 0) * 100:.1f}%，"
            f"MAC 减少 {result.get('macs_reduction_ratio', 0) * 100:.1f}%",
            level="OK",
        )

    def _on_error(self, msg: str) -> None:
        self._set_status(f"[错误] {msg[:80]}", STATUS_ERROR)
        ToastNotification.show_message(
            f"剪枝失败: {msg[:50]}",
            level="ERROR",
        )

    def _on_finished(self) -> None:
        self._btn_run.setEnabled(True)
        self._btn_run.setText("开始剪枝")

    def _on_open_dir(self) -> None:
        if not self._out_path:
            self._show_open_result_warning("暂无可打开的剪枝结果，请先完成一次模型剪枝。")
            return
        try:
            open_path(Path(self._out_path), select=True)
        except Exception as exc:
            self._show_open_result_error("打开剪枝结果目录", exc)

    def closeEvent(self, event: QCloseEvent) -> None:
        thread = self._thread
        if thread is not None and thread.isRunning():
            thread.requestInterruption()
            if not thread.wait(self._shutdown_timeout_ms):
                self._set_status(
                    "正在结束当前剪枝任务，请稍候。",
                    STATUS_WARNING,
                )
                event.ignore()
                return
        event.accept()


install_prune_page_sections(PrunePage)


__all__ = ["PrunePage", "_PruneThread"]
