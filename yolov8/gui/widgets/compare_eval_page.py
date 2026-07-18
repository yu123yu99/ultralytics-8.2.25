#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""多模型对比评估页面。"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QTableWidgetItem, QWidget

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.background_thread_lifecycle import (
    delete_thread_later,
    request_thread_stop,
    shutdown_thread,
    thread_is_running,
)
from yolov8.gui.widgets.compare_eval_page_helpers import _CompareThread
from yolov8.gui.widgets.compare_eval_page_sections import install_compare_eval_page_sections
from yolov8.gui.widgets.gui_defaults import get_gui_default, get_gui_int_default
from yolov8.gui.widgets.table_csv_export import export_table_csv
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.gui.widgets.yolo_support_panel import populate_yolo_support_panel
from yolov8.utils.yolo_family_adapter import build_model_profile, infer_model_task_type

logger = logging.getLogger(__name__)


def _compare_eval_page_default_int(key: str) -> int:
    return get_gui_int_default(f"compare_eval_page.{key}")


def _compare_eval_page_preview(text: object, max_chars_key: str) -> str:
    value = str(text)
    try:
        max_chars = max(1, _compare_eval_page_default_int(max_chars_key))
    except (KeyError, TypeError, ValueError, OverflowError):
        return value
    if len(value) <= max_chars:
        return value
    return f"{value[:max_chars]}..."


def _show_compare_eval_toast(message: str, level: str, duration_name: str) -> None:
    try:
        duration_ms = _compare_eval_page_default_int(
            f"toast_{duration_name}_duration_ms"
        )
    except (KeyError, TypeError, ValueError, OverflowError):
        duration_ms = None
    try:
        ToastNotification.show_message(
            message,
            level=level,
            **({"duration_ms": duration_ms} if duration_ms is not None else {}),
        )
    except Exception as exc:
        logger.warning("模型对比通知显示失败: %s", exc)


class CompareEvalPage(QWidget):
    """在同一数据集上对最多 6 个模型进行对比。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._thread: Optional[_CompareThread] = None
        self._model_paths: list[str] = []
        self._data_path = ""
        self._max_models = max(
            2,
            _compare_eval_page_default_int("max_models"),
        )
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
        if len(self._model_paths) >= self._max_models:
            _show_compare_eval_toast(
                f"最多只能添加 {self._max_models} 个模型。",
                "WARN",
                "warning",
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
        current_model = self._model_paths[0] if self._model_paths else self._config.get_model_path()
        profile = build_model_profile(current_model, config=self._config)
        populate_yolo_support_panel(
            getattr(self, "_support_table", None),
            getattr(self, "_support_summary_lbl", None),
            config=self._config,
            current_profile=profile,
            summary_prefix="当前对比链已纳入",
        )

    def _on_run(self) -> None:
        if thread_is_running(self._thread):
            return
        if len(self._model_paths) < 2:
            _show_compare_eval_toast(
                "请至少添加两个模型后再进行对比。",
                "WARN",
                "warning",
            )
            return
        if not self._data_path:
            _show_compare_eval_toast(
                "请先选择数据集配置文件。",
                "WARN",
                "warning",
            )
            return
        task_types = {infer_model_task_type(path) for path in self._model_paths if path}
        if len(task_types) > 1:
            _show_compare_eval_toast(
                "当前对比仅支持同一任务类型的模型，请先按任务分组后再比较。",
                "WARN",
                "warning",
            )
            return
        missing_models = [path for path in self._model_paths if not Path(path).is_file()]
        if missing_models:
            _show_compare_eval_toast(
                f"模型文件不存在: {Path(missing_models[0]).name}",
                "WARN",
                "warning",
            )
            return
        if not Path(self._data_path).is_file():
            _show_compare_eval_toast(
                f"数据集配置不存在: {Path(self._data_path).name}",
                "WARN",
                "warning",
            )
            return

        self._table.setRowCount(0)
        self._log.clear()
        self._set_running_state(True)
        imgsz = int(self._imgsz_combo.currentText())

        self._thread = _CompareThread(
            model_paths=list(self._model_paths),
            data_path=self._data_path,
            device=self._dev_combo.currentData() or self._dev_combo.currentText().lower(),
            imgsz=imgsz,
            batch_size=self._batch_spin.value(),
            workers=self._workers_spin.value(),
            conf_threshold=self._conf_spin.value(),
            iou_threshold=self._iou_spin.value(),
            generate_plots=self._plots_check.isChecked(),
            parent=self,
        )
        self._thread.log_msg.connect(self._append_log)
        self._thread.result_ready.connect(self._on_done)
        self._thread.error_occurred.connect(self._on_error)
        self._thread.cancelled.connect(self._on_cancelled)
        self._thread.finished.connect(self._on_finished)
        self._thread.start()
        _show_compare_eval_toast("模型对比已开始。", "INFO", "start")

    @staticmethod
    def _finite_float(value: object, default: float | None = None) -> float | None:
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return default
        if number != number or number in (float("inf"), float("-inf")):
            return default
        return number

    def _metric_value(
        self,
        model_info: dict,
        index: int,
        metric_label: str = "",
    ) -> float | None:
        display_metrics = model_info.get("display_metrics", [])
        if not isinstance(display_metrics, (list, tuple)):
            return None
        if metric_label:
            for item in display_metrics:
                if (
                    isinstance(item, (list, tuple))
                    and len(item) >= 2
                    and str(item[0]) == metric_label
                ):
                    return self._finite_float(item[1])
        if index >= len(display_metrics):
            return None
        item = display_metrics[index]
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            return self._finite_float(item[1])
        return None

    def _on_done(self, result: dict) -> None:
        try:
            if not isinstance(result, dict):
                raise ValueError("后台返回的对比结果格式无效")
            models = result.get("models", [])
            summary = result.get("summary", {})
            if not isinstance(models, list) or not models:
                raise ValueError("后台未返回任何模型对比结果")
            if not isinstance(summary, dict):
                raise ValueError("后台返回的对比摘要格式无效")

            metric_columns = summary.get("metric_columns", [])
            if not isinstance(metric_columns, (list, tuple)):
                metric_columns = []
            metric_labels = [str(value) for value in metric_columns]
            if not metric_labels:
                metric_labels = ["mAP50", "mAP50-95", "Precision", "Recall"]
            self._apply_table_headers(metric_labels)
            metric_labels = metric_labels[:4]
            while len(metric_labels) < 4:
                metric_labels.append(f"指标{len(metric_labels) + 1}")
            self._table.setRowCount(len(models))

            best_primary_metric = self._finite_float(
                summary.get("best_primary_metric"),
                -1.0,
            )
            best_primary_metric_model = str(
                summary.get("best_primary_metric_model", "?") or "?"
            )
            primary_metric_label = str(
                summary.get("primary_metric_label", "主指标") or "主指标"
            )
            primary_metric_column = (
                metric_labels.index(primary_metric_label) + 1
                if primary_metric_label in metric_labels
                else 1
            )
            fastest = self._finite_float(summary.get("fastest"))

            for row, raw_model_info in enumerate(models):
                if not isinstance(raw_model_info, dict):
                    raise ValueError(f"第 {row + 1} 行模型结果格式无效")
                model_info = raw_model_info
                name = str(model_info.get("model_name", "?") or "?")
                raw_speed = model_info.get("speed", {})
                speed = raw_speed if isinstance(raw_speed, dict) else {}
                inference_ms = self._finite_float(speed.get("inference"), 0.0) or 0.0
                metric_values = []
                for index in range(4):
                    value = self._metric_value(
                        model_info,
                        index,
                        metric_labels[index],
                    )
                    metric_values.append("—" if value is None else f"{value:.4f}")

                values = [name, *metric_values, f"{inference_ms:.2f}"]
                for column, value in enumerate(values):
                    item = QTableWidgetItem(value)
                    if (
                        column == primary_metric_column
                        and name == best_primary_metric_model
                        and best_primary_metric is not None
                        and best_primary_metric >= 0
                    ):
                        item.setForeground(Qt.GlobalColor.cyan)
                    if (
                        column == 5
                        and fastest is not None
                        and abs(inference_ms - fastest) < 0.01
                    ):
                        item.setForeground(Qt.GlobalColor.green)
                    self._table.setItem(row, column, item)

            self._export_btn.setEnabled(True)
            _show_compare_eval_toast(
                f"模型对比完成。最佳{primary_metric_label}: "
                f"{best_primary_metric:.4f} ({best_primary_metric_model})",
                "OK",
                "success",
            )
        except Exception as exc:
            self._table.setRowCount(0)
            self._export_btn.setEnabled(False)
            self._on_error(f"无法展示模型对比结果: {exc}")

    def _on_error(self, message: str) -> None:
        self._append_log(f"[错误] {message}")
        _show_compare_eval_toast(
            f"模型对比失败: {_compare_eval_page_preview(message, 'toast_error_message_max_chars')}",
            "ERROR",
            "error",
        )

    def _set_running_state(self, running: bool) -> None:
        self._btn.setEnabled(not running)
        self._btn.setText("对比中..." if running else "开始对比")
        self._stop_btn.setEnabled(running)
        for control in (
            self._data_btn,
            self._dev_combo,
            self._imgsz_combo,
            self._batch_spin,
            self._workers_spin,
            self._conf_spin,
            self._iou_spin,
            self._plots_check,
            self._add_model_btn,
            self._clear_models_btn,
        ):
            control.setEnabled(not running)
        self._export_btn.setEnabled(not running and self._table.rowCount() > 0)

    def _on_stop(self) -> None:
        if not thread_is_running(self._thread):
            return
        request_thread_stop(self._thread)
        self._stop_btn.setEnabled(False)
        self._append_log("正在停止模型对比，将在当前模型评估结束后退出...")

    def _on_cancelled(self) -> None:
        self._append_log("模型对比已取消。")
        _show_compare_eval_toast("模型对比已取消。", "INFO", "cancel")

    def _on_finished(self) -> None:
        thread = self.sender()
        if thread is None or thread is self._thread:
            self._thread = None
        delete_thread_later(thread)
        self._set_running_state(False)

    def _on_export_csv(self) -> None:
        if self._table.rowCount() <= 0:
            _show_compare_eval_toast("暂无可导出的模型对比数据。", "WARN", "warning")
            return
        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出模型对比 CSV",
            str(get_gui_default("compare_eval_page.default_export_filename")),
            "CSV 文件 (*.csv)",
        )
        if not save_path:
            return
        try:
            exported_path = export_table_csv(self._table, save_path)
            _show_compare_eval_toast(
                f"已导出 {exported_path.name}",
                "OK",
                "success",
            )
        except Exception as exc:
            _show_compare_eval_toast(
                f"导出失败: {_compare_eval_page_preview(exc, 'toast_error_message_max_chars')}",
                "ERROR",
                "error",
            )

    def shutdown_background_tasks(self, timeout_ms: int | None = None) -> bool:
        thread = self._thread
        if thread is None:
            return True
        if timeout_ms is None:
            try:
                timeout_ms = _compare_eval_page_default_int(
                    "background_thread_shutdown_timeout_ms"
                )
            except (KeyError, TypeError, ValueError, OverflowError):
                timeout_ms = 0
        if not shutdown_thread(thread, timeout_ms):
            return False
        if thread is self._thread:
            self._thread = None
        delete_thread_later(thread)
        self._set_running_state(False)
        return True

    def closeEvent(self, event) -> None:
        if not self.shutdown_background_tasks():
            _show_compare_eval_toast(
                "模型对比仍在停止，请稍后再次关闭。",
                "WARN",
                "warning",
            )
            event.ignore()
            return
        super().closeEvent(event)


install_compare_eval_page_sections(CompareEvalPage)


__all__ = ["CompareEvalPage", "_CompareThread"]
