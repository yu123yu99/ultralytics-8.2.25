#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""多模型对比评估页面。"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QTableWidgetItem, QWidget

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.compare_eval_page_helpers import _CompareThread
from yolov8.gui.widgets.compare_eval_page_sections import install_compare_eval_page_sections
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.gui.widgets.yolo_support_panel import populate_yolo_support_panel
from yolov8.utils.yolo_family_adapter import build_model_profile, infer_model_task_type


class CompareEvalPage(QWidget):
    """在同一数据集上对最多 6 个模型进行对比。"""

    MAX_MODELS = 6

    def __init__(self, parent=None):
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._thread: Optional[_CompareThread] = None
        self._model_paths: list[str] = []
        self._data_path = ""
        self._build_ui()
        self._apply_table_headers(["mAP50", "mAP50-95", "Precision", "Recall"])
        self._refresh_support_panel()

    def _apply_table_headers(self, metric_labels: list[str]) -> None:
        labels = list(metric_labels[:4])
        while len(labels) < 4:
            labels.append(f"指标{len(labels) + 1}")
        self._table.setColumnCount(6)
        self._table.setHorizontalHeaderLabels(["模型", *labels, "推理耗时(ms)"])

    def _pick_data(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择数据集配置",
            "",
            "YAML 文件 (*.yaml *.yml)",
        )
        if path:
            self._data_path = path
            self._data_lbl.setText(Path(path).name)

    def _add_model(self) -> None:
        if len(self._model_paths) >= self.MAX_MODELS:
            ToastNotification.show_message(
                f"最多只能添加 {self.MAX_MODELS} 个模型。",
                level="WARN",
            )
            return

        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择模型权重文件",
            "",
            "权重文件 (*.pt *.onnx)",
        )
        if path and path not in self._model_paths:
            self._model_paths.append(path)
            self._refresh_model_list()
            self._refresh_support_panel()

    def _clear_models(self) -> None:
        self._model_paths.clear()
        self._refresh_model_list()
        self._refresh_support_panel()

    def _refresh_model_list(self) -> None:
        self._model_list_lbl.setText("  ".join(Path(path).name for path in self._model_paths) if self._model_paths else "（空）")

    def _append_log(self, message: str) -> None:
        self._log.append(message)
        scroll = self._log.verticalScrollBar()
        scroll.setValue(scroll.maximum())

    def _refresh_support_panel(self) -> None:
        current_model = self._model_paths[0] if self._model_paths else self._config.get_model_path("yolov8/weights/yolov8n.pt")
        profile = build_model_profile(current_model, config=self._config)
        populate_yolo_support_panel(
            getattr(self, "_support_table", None),
            getattr(self, "_support_summary_lbl", None),
            config=self._config,
            current_profile=profile,
            summary_prefix="当前对比链已纳入",
        )

    def _on_run(self) -> None:
        if self._thread and self._thread.isRunning():
            return
        if len(self._model_paths) < 2:
            ToastNotification.show_message(
                "请至少添加两个模型后再进行对比。",
                level="WARN",
            )
            return
        if not self._data_path:
            ToastNotification.show_message(
                "请先选择数据集配置文件。",
                level="WARN",
            )
            return
        task_types = {infer_model_task_type(path) for path in self._model_paths if path}
        if len(task_types) > 1:
            ToastNotification.show_message(
                "当前对比仅支持同一任务类型的模型，请先按任务分组后再比较。",
                level="WARN",
            )
            return

        self._table.setRowCount(0)
        self._log.clear()
        self._btn.setEnabled(False)
        self._btn.setText("对比中...")
        imgsz = int(self._imgsz_combo.currentText())

        self._thread = _CompareThread(
            model_paths=list(self._model_paths),
            data_path=self._data_path,
            device=self._dev_combo.currentData() or self._dev_combo.currentText().lower(),
            imgsz=imgsz,
            parent=self,
        )
        self._thread.log_msg.connect(self._append_log)
        self._thread.result_ready.connect(self._on_done)
        self._thread.error_occurred.connect(self._on_error)
        self._thread.finished.connect(self._on_finished)
        self._thread.start()
        ToastNotification.show_message("模型对比已开始。", level="INFO")

    def _metric_value(self, model_info: dict, index: int) -> float | None:
        display_metrics = list(model_info.get("display_metrics", []))
        if index < len(display_metrics):
            return display_metrics[index][1]
        return None

    def _on_done(self, result: dict) -> None:
        models = result.get("models", [])
        summary = result.get("summary", {})
        metric_columns = list(summary.get("metric_columns", []))
        self._apply_table_headers(metric_columns or ["mAP50", "mAP50-95", "Precision", "Recall"])
        self._table.setRowCount(len(models))

        best_primary_metric = float(summary.get("best_primary_metric", -1.0) or -1.0)
        best_primary_metric_model = str(summary.get("best_primary_metric_model", "?") or "?")
        primary_metric_label = str(summary.get("primary_metric_label", "mAP50") or "mAP50")
        fastest = float(summary.get("fastest", float("inf")) or float("inf"))

        for row, model_info in enumerate(models):
            name = model_info.get("model_name", "?")
            speed = model_info.get("speed", {})
            metric_values = []
            for idx in range(4):
                value = self._metric_value(model_info, idx)
                metric_values.append("—" if value is None else f"{float(value):.4f}")

            values = [name, *metric_values, f"{speed.get('inference', 0):.2f}"]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col == 1 and name == best_primary_metric_model and best_primary_metric >= 0:
                    item.setForeground(Qt.GlobalColor.cyan)
                if col == 5 and abs(float(speed.get("inference", 0.0) or 0.0) - fastest) < 0.01:
                    item.setForeground(Qt.GlobalColor.green)
                self._table.setItem(row, col, item)

        ToastNotification.show_message(
            f"模型对比完成。最佳{primary_metric_label}: {best_primary_metric:.4f} ({best_primary_metric_model})",
            level="OK",
        )

    def _on_error(self, message: str) -> None:
        self._append_log(f"[错误] {message}")
        ToastNotification.show_message(
            f"模型对比失败: {message[:50]}",
            level="ERROR",
        )

    def _on_finished(self) -> None:
        self._btn.setEnabled(True)
        self._btn.setText("开始对比")


install_compare_eval_page_sections(CompareEvalPage)


__all__ = ["CompareEvalPage", "_CompareThread"]
