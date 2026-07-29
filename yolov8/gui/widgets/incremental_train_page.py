#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""增量训练页面，运行逻辑与 UI 装配分离。"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtWidgets import QFileDialog, QWidget

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.incremental_train_page_helpers import (
    _ForgettingEvalThread,
    _IncrementalThread,
)
from yolov8.gui.widgets.incremental_train_page_sections import (
    install_incremental_train_page_sections,
)
from yolov8.gui.widgets.toast_notification import ToastNotification
from yolov8.gui.widgets.yolo_support_panel import populate_yolo_support_panel
from yolov8.utils.yolo_family_adapter import build_model_profile


class IncrementalTrainPage(QWidget):
    """用于持续微调和遗忘评估的增量训练页面。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._train_thread: Optional[_IncrementalThread] = None
        self._eval_thread: Optional[_ForgettingEvalThread] = None
        self._base_model = ""
        self._new_model = ""
        self._data_path = ""
        self._test_data = ""
        self._build_ui()
        self._refresh_support_panel()

    def _current_model_for_support(self) -> str:
        if self._new_model:
            return self._new_model
        if self._base_model:
            return self._base_model
        return self._config.get_model_path()

    def _refresh_support_panel(self) -> None:
        profile = build_model_profile(
            self._current_model_for_support(),
            config=self._config,
        )
        populate_yolo_support_panel(
            getattr(self, "_support_table", None),
            getattr(self, "_support_summary_lbl", None),
            config=self._config,
            current_profile=profile,
            summary_prefix="当前增量训练链已纳入",
        )

    def _set_file_label(self, label, path: str, placeholder: str = "未选择文件") -> None:
        if path:
            label.setText(Path(path).name)
            label.setToolTip(path)
        else:
            label.setText(placeholder)
            label.setToolTip("")

    def _choose_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择基础模型权重",
            "",
            "权重文件 (*.pt)",
        )
        if path:
            self._base_model = path
            self._set_file_label(self._base_lbl, path)
            self._refresh_support_panel()

    def _choose_data(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择新数据集配置",
            "",
            "YAML 文件 (*.yaml *.yml)",
        )
        if path:
            self._data_path = path
            self._set_file_label(self._data_lbl, path)

    def _choose_test_data(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择旧数据集配置",
            "",
            "YAML 文件 (*.yaml *.yml)",
        )
        if path:
            self._test_data = path
            self._set_file_label(self._test_data_lbl, path)

    def _choose_new_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择更新后的模型权重",
            "",
            "权重文件 (*.pt)",
        )
        if path:
            self._new_model = path
            self._set_file_label(self._new_model_lbl, path, "训练完成后自动填入")
            self._refresh_support_panel()

    def _on_train(self) -> None:
        if self._train_thread and self._train_thread.isRunning():
            return

        if not self._base_model:
            try:
                from yolov8.utils.common.path import get_path_helper

                self._base_model = str(
                    get_path_helper()._resolve_path(
                        self._config.get_training_model_path()
                    )
                )
                self._set_file_label(self._base_lbl, self._base_model)
            except Exception:
                ToastNotification.show_message(
                    "请先选择基础模型权重文件",
                    level="WARN",
                )
                return

        if not self._data_path:
            ToastNotification.show_message(
                "请先选择新数据集 YAML 配置文件",
                level="WARN",
            )
            return

        self._log_edit.clear()
        self._btn_train.setEnabled(False)
        self._btn_train.setText("训练中...")

        self._train_thread = _IncrementalThread(
            model_path=self._base_model,
            data_config=self._data_path,
            epochs=self._ep_spin.value(),
            batch=self._bs_spin.value(),
            lr=self._lr_spin.value(),
            use_distill=self._distill_chk.isChecked(),
            freeze=self._freeze_spin.value(),
            parent=self,
        )
        self._train_thread.log_line.connect(self._append_log)
        self._train_thread.finished_ok.connect(self._on_train_done)
        self._train_thread.error_occurred.connect(
            lambda error: (
                self._append_log(f"[错误] {error}"),
                ToastNotification.show_message(
                    f"增量训练失败: {error[:60]}",
                    level="ERROR",
                ),
            )
        )
        self._train_thread.finished.connect(
            lambda: (
                self._btn_train.setEnabled(True),
                self._btn_train.setText("开始增量训练"),
            )
        )
        self._train_thread.start()
        ToastNotification.show_message("增量训练已开始", level="INFO")

    def _on_train_done(self, result: dict) -> None:
        model_path = result.get("model_path", "")
        if model_path:
            self._new_model = model_path
            self._set_file_label(
                self._new_model_lbl,
                model_path,
                "训练完成后自动填入",
            )
            self._refresh_support_panel()

        if result.get("success", True):
            message = "增量训练已完成"
        else:
            message = "训练已结束，请查看日志获取更多细节"
        ToastNotification.show_message(message, level="OK")

    def _on_eval(self) -> None:
        if self._eval_thread and self._eval_thread.isRunning():
            return

        if not all([self._base_model, self._new_model, self._test_data]):
            ToastNotification.show_message(
                "请先选择基础模型、更新后模型和旧数据集",
                level="WARN",
            )
            return

        self._eval_result_lbl.setStyleSheet("color:#9CA3AF; font-size:11px;")
        self._eval_result_lbl.setText("正在评估遗忘率...")
        self._btn_eval.setEnabled(False)

        self._eval_thread = _ForgettingEvalThread(
            model_path=self._base_model,
            new_model_path=self._new_model,
            test_data=self._test_data,
            parent=self,
        )
        self._eval_thread.log_line.connect(self._append_log)
        self._eval_thread.finished_ok.connect(self._on_eval_done)
        self._eval_thread.error_occurred.connect(
            lambda error: self._eval_result_lbl.setText(f"评估失败: {error}")
        )
        self._eval_thread.finished.connect(lambda: self._btn_eval.setEnabled(True))
        self._eval_thread.start()

    def _on_eval_done(self, result: dict) -> None:
        forgetting_rate = result.get("forgetting_rate", 0.0)
        maintained = result.get("performance_maintained", True)
        metric_label = str(result.get("metric_label") or "mAP50")
        base_metric = float(result.get("base_metric", result.get("base_map50", 0.0)))
        current_metric = float(result.get("current_metric", result.get("current_map50", 0.0)))
        color = "#10B981" if maintained else "#EF4444"
        status_text = "性能稳定" if maintained else "检测到漂移"
        self._eval_result_lbl.setStyleSheet(f"color:{color}; font-size:11px;")
        self._eval_result_lbl.setText(
            f"基础模型 {metric_label}: {base_metric:.4f} | "
            f"当前模型 {metric_label}: {current_metric:.4f} | "
            f"遗忘率: {forgetting_rate:.1f}% | {status_text}"
        )
        ToastNotification.show_message(
            f"遗忘率: {forgetting_rate:.1f}% | "
            f"{'稳定' if maintained else '偏高'}",
            level="OK",
        )

    def _append_log(self, line: str) -> None:
        self._log_edit.append(line)
        scroll_bar = self._log_edit.verticalScrollBar()
        scroll_bar.setValue(scroll_bar.maximum())


install_incremental_train_page_sections(IncrementalTrainPage)


__all__ = ["IncrementalTrainPage"]
