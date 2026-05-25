#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""逐层推理性能分析页面。"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QTableWidgetItem, QWidget

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.widgets.profiler_page_helpers import (
    create_profiler_thread,
    export_profiler_csv,
    open_hardware_profiler_dialog,
    open_precision_align_dialog,
)
from yolov8.gui.widgets.profiler_page_sections import (
    install_profiler_page_sections,
)
from yolov8.gui.widgets.toast_notification import ToastNotification

logger = logging.getLogger(__name__)


class ProfilerPage(QWidget):
    """逐层推理延迟分析页面。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._config = GUIConfigManager()
        self._thread = None
        self._model_path = ""
        self._build_ui()

    def _open_hw(self) -> None:
        try:
            open_hardware_profiler_dialog(self)
        except Exception as exc:
            ToastNotification.show_message(
                f"无法打开硬件压力分析器: {exc}",
                level="ERROR",
            )

    def _open_align(self) -> None:
        try:
            open_precision_align_dialog(self)
        except Exception as exc:
            ToastNotification.show_message(
                f"无法打开精度对齐窗口: {exc}",
                level="ERROR",
            )

    def _on_choose(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择模型权重文件",
            "",
            "权重文件 (*.pt)",
        )
        if path:
            self._model_path = path
            self._model_lbl.setText(Path(path).name)

    def _resolve_default_model_path(self) -> Optional[str]:
        try:
            from yolov8.utils.common.path import get_path_helper

            path = str(
                get_path_helper()._resolve_path(
                    self._config.get_model_path("yolov8/weights/yolov8n.pt")
                )
            )
            self._model_lbl.setText(Path(path).name)
            return path
        except Exception:
            ToastNotification.show_message(
                "请先选择模型权重文件。",
                level="WARN",
            )
            return None

    def _on_run(self) -> None:
        if self._thread and self._thread.isRunning():
            return

        model_path = self._model_path or self._resolve_default_model_path()
        if not model_path:
            return

        imgsz = int(self._imgsz_combo.currentText())
        device = self._dev_combo.currentData() or self._dev_combo.currentText().lower()

        self._table.setRowCount(0)
        self._btn.setEnabled(False)
        self._btn.setText("分析中...")
        self._progress.setVisible(True)
        self._status_lbl.setText("正在进行逐层性能分析，请稍候...")

        self._thread = create_profiler_thread(
            model_path=model_path,
            imgsz=imgsz,
            repeat=self._repeat_spin.value(),
            device_str=device,
            parent=self,
        )
        self._thread.finished.connect(self._on_done)
        self._thread.log_msg.connect(self._status_lbl.setText)
        self._thread.error.connect(self._on_error)
        self._thread.finished.connect(self._thread_cleanup)
        self._thread.start()
        ToastNotification.show_message("逐层性能分析已开始。", level="INFO")

    def _on_done(self, stats: list) -> None:
        self._table.setSortingEnabled(False)
        self._table.setRowCount(len(stats))
        total_ms = 0.0

        for row, stat in enumerate(stats):
            self._table.setItem(row, 0, QTableWidgetItem(stat.name))
            self._table.setItem(row, 1, QTableWidgetItem(stat.type_name))
            self._table.setItem(row, 2, QTableWidgetItem(f"{stat.params:,}"))
            ms_item = QTableWidgetItem()
            ms_item.setData(Qt.ItemDataRole.DisplayRole, round(stat.latency_ms, 3))
            self._table.setItem(row, 3, ms_item)
            self._table.setItem(row, 4, QTableWidgetItem(stat.output_shape))
            total_ms += stat.latency_ms

        self._table.setSortingEnabled(True)
        self._table.sortByColumn(3, Qt.SortOrder.DescendingOrder)

        self._total_lbl.setText(f"总层数: {len(stats)}")
        self._total_ms.setText(f"总延迟: {total_ms:.2f} ms")
        if stats:
            self._top_layer.setText(
                f"最慢层: {stats[0].name} ({stats[0].latency_ms:.3f} ms)"
            )
        ToastNotification.show_message(
            f"性能分析完成: 已分析 {len(stats)} 层。",
            level="OK",
        )

    def _on_error(self, msg: str) -> None:
        self._status_lbl.setText(f"[错误] {msg[:80]}")
        ToastNotification.show_message(
            f"性能分析失败: {msg[:40]}",
            level="ERROR",
        )
        self._thread_cleanup()

    def _thread_cleanup(self) -> None:
        self._btn.setEnabled(True)
        self._btn.setText("开始分析")
        self._progress.setVisible(False)

    def _on_export_csv(self) -> None:
        if self._table.rowCount() == 0:
            ToastNotification.show_message("暂无可导出的性能分析数据。", level="WARN")
            return

        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出 CSV",
            "profiler_report.csv",
            "CSV 文件 (*.csv)",
        )
        if not save_path:
            return

        try:
            export_profiler_csv(self._table, save_path)
            ToastNotification.show_message(
                f"已导出 {Path(save_path).name}",
                level="OK",
            )
        except Exception as exc:
            ToastNotification.show_message(
                f"导出失败: {str(exc)[:40]}",
                level="ERROR",
            )


install_profiler_page_sections(ProfilerPage)


__all__ = ["ProfilerPage"]
