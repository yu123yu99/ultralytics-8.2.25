#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""蒸馏页面。"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtWidgets import QFileDialog, QWidget

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.distill_page_helpers import _DistillThread
from yolov8.gui.widgets.distill_page_sections import install_distill_page_sections
from yolov8.gui.widgets.toast_notification import ToastNotification


class DistillPage(QWidget):
    """用于教师-学生训练流程的知识蒸馏页面。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._thread: Optional[_DistillThread] = None
        self._teacher_path = ""
        self._student_path = ""
        self._data_path = ""
        self._build_ui()

    def _pick_file(self, attr: str) -> None:
        if "data" in attr:
            path, _ = QFileDialog.getOpenFileName(
                self,
                "选择数据集配置",
                "",
                "YAML 文件 (*.yaml *.yml)",
            )
        else:
            path, _ = QFileDialog.getOpenFileName(
                self,
                "选择模型权重文件",
                "",
                "权重文件 (*.pt)",
            )

        if path:
            setattr(self, f"{attr}_path", path)
            getattr(self, f"{attr}_lbl").setText(Path(path).name)

    def _append_log(self, message: str) -> None:
        self._log.append(message)
        scroll = self._log.verticalScrollBar()
        scroll.setValue(scroll.maximum())

    def _on_run(self) -> None:
        if self._thread and self._thread.isRunning():
            return

        if not all([self._teacher_path, self._student_path, self._data_path]):
            ToastNotification.show_message(
                "请先选择教师模型、学生模型和数据集配置文件。",
                level="WARN",
            )
            return

        self._btn.setEnabled(False)
        self._btn.setText("蒸馏中...")
        self._log.clear()

        self._thread = _DistillThread(
            teacher=self._teacher_path,
            student=self._student_path,
            data=self._data_path,
            epochs=self._ep.value(),
            batch=self._bs.value(),
            lr=self._lr.value(),
            temperature=self._temp.value(),
            alpha=self._alpha.value(),
            parent=self,
        )
        self._thread._use_intermediate = self._intermediate_chk.isChecked()
        self._thread.log_msg.connect(self._append_log)
        self._thread.result_ready.connect(self._on_result)
        self._thread.error_occurred.connect(self._on_error)
        self._thread.finished.connect(self._on_finished)
        self._thread.start()

        ToastNotification.show_message(
            "知识蒸馏已在后台启动。",
            level="INFO",
        )

    def _on_result(self, result: dict) -> None:
        success = bool(result.get("success", True))
        best_map50 = result.get("best_metrics", {}).get("map50", 0.0)
        self._append_log(f"蒸馏完成，最佳 mAP50 = {best_map50:.4f}")
        ToastNotification.show_message(
            "知识蒸馏已完成。"
            if success
            else "蒸馏结束但未返回成功标记，请检查日志。",
            level="OK",
        )

    def _on_error(self, message: str) -> None:
        self._append_log(f"[错误] {message}")
        ToastNotification.show_message(
            f"蒸馏失败: {message[:50]}",
            level="ERROR",
        )

    def _on_finished(self) -> None:
        self._btn.setEnabled(True)
        self._btn.setText("开始蒸馏")


install_distill_page_sections(DistillPage)


__all__ = ["DistillPage", "_DistillThread"]
