#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""逐层推理性能分析页面。"""
from __future__ import annotations

import logging
import math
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
from yolov8.gui.widgets.gui_defaults import get_gui_default, get_gui_int_default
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


def _profiler_default_int(key: str) -> int:
    return get_gui_int_default(f"profiler.{key}")


def _profiler_preview(text: object, max_chars_key: str) -> str:
    value = str(text)
    try:
        max_chars = max(1, _profiler_default_int(max_chars_key))
    except (KeyError, TypeError, ValueError, OverflowError):
        return value
    return value if len(value) <= max_chars else f"{value[:max_chars]}..."


def _show_profiler_toast(message: str, level: str, duration_name: str) -> None:
    try:
        duration_ms = _profiler_default_int(f"toast_{duration_name}_duration_ms")
    except (KeyError, TypeError, ValueError, OverflowError):
        duration_ms = None
    try:
        ToastNotification.show_message(
            message,
            level=level,
            **({"duration_ms": duration_ms} if duration_ms is not None else {}),
        )
    except Exception as exc:
        logger.warning("性能分析通知显示失败: %s", exc)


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
            _show_profiler_toast(
                f"无法打开硬件压力分析器: "
                f"{_profiler_preview(exc, 'toast_error_message_max_chars')}",
                "ERROR",
                "error",
            )

    def _open_align(self) -> None:
        try:
            open_precision_align_dialog(self)
        except Exception as exc:
            _show_profiler_toast(
                f"无法打开精度对齐窗口: "
                f"{_profiler_preview(exc, 'toast_error_message_max_chars')}",
                "ERROR",
                "error",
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

            path = str(get_path_helper().resolve_model_path(self._config.get_model_path()))
            if not Path(path).is_file():
                raise FileNotFoundError(path)
            self._model_lbl.setText(Path(path).name)
            return path
        except Exception as exc:
            logger.warning("无法解析默认性能分析模型: %s", exc)
            _show_profiler_toast(
                "请先选择有效的模型权重文件。",
                "WARN",
                "warning",
            )
            return None

    def _on_run(self) -> None:
        if thread_is_running(self._thread):
            return

        model_path = self._model_path or self._resolve_default_model_path()
        if not model_path:
            return
        if not Path(model_path).is_file():
            _show_profiler_toast(
                f"模型文件不存在: {Path(model_path).name}",
                "WARN",
                "warning",
            )
            return

        imgsz = int(self._imgsz_combo.currentText())
        device = self._dev_combo.currentData() or self._dev_combo.currentText().lower()

        self._table.setRowCount(0)
        self._set_running_state(True)
        self._status_lbl.setText("正在进行逐层性能分析，请稍候...")

        self._thread = create_profiler_thread(
            model_path=model_path,
            imgsz=imgsz,
            warmup=_profiler_default_int("warmup_count"),
            repeat=self._repeat_spin.value(),
            device_str=device,
            parent=self,
        )
        self._thread.result_ready.connect(self._on_done)
        self._thread.log_msg.connect(self._status_lbl.setText)
        self._thread.error.connect(self._on_error)
        self._thread.cancelled.connect(self._on_cancelled)
        self._thread.finished.connect(self._thread_cleanup)
        self._thread.start()
        _show_profiler_toast("逐层性能分析已开始。", "INFO", "start")

    def _on_done(self, stats: list) -> None:
        try:
            if not isinstance(stats, list) or not stats:
                raise ValueError("后台未返回有效的逐层性能数据")
            rows = []
            for stat in stats:
                latency_ms = float(stat.latency_ms)
                if latency_ms < 0 or not math.isfinite(latency_ms):
                    raise ValueError(f"层 {stat.name} 返回了无效延迟")
                rows.append((stat, latency_ms))

            self._table.setSortingEnabled(False)
            self._table.setRowCount(len(rows))
            total_ms = 0.0
            for row, (stat, latency_ms) in enumerate(rows):
                self._table.setItem(row, 0, QTableWidgetItem(str(stat.name)))
                self._table.setItem(row, 1, QTableWidgetItem(str(stat.type_name)))
                self._table.setItem(row, 2, QTableWidgetItem(f"{int(stat.params):,}"))
                ms_item = QTableWidgetItem()
                ms_item.setData(Qt.ItemDataRole.DisplayRole, round(latency_ms, 3))
                self._table.setItem(row, 3, ms_item)
                self._table.setItem(row, 4, QTableWidgetItem(str(stat.output_shape)))
                total_ms += latency_ms

            self._table.setSortingEnabled(True)
            self._table.sortByColumn(3, Qt.SortOrder.DescendingOrder)
            slowest, slowest_ms = max(rows, key=lambda item: item[1])
            self._total_lbl.setText(f"总层数: {len(rows)}")
            self._total_ms.setText(f"逐层延迟合计: {total_ms:.2f} ms")
            self._top_layer.setText(
                f"最慢层: {slowest.name} ({slowest_ms:.3f} ms)"
            )
            self._status_lbl.setText(f"分析完成，共采集 {len(rows)} 个叶子层。")
            self._export_btn.setEnabled(True)
            _show_profiler_toast(
                f"性能分析完成: 已分析 {len(rows)} 层。",
                "OK",
                "success",
            )
        except Exception as exc:
            self._table.setSortingEnabled(True)
            self._table.setRowCount(0)
            self._export_btn.setEnabled(False)
            self._on_error(f"无法展示性能分析结果: {exc}")

    def _on_error(self, msg: str) -> None:
        self._status_lbl.setText(
            f"[错误] {_profiler_preview(msg, 'status_error_preview_max_chars')}"
        )
        _show_profiler_toast(
            f"性能分析失败: {_profiler_preview(msg, 'toast_error_message_max_chars')}",
            "ERROR",
            "error",
        )

    def _on_stop(self) -> None:
        if not thread_is_running(self._thread):
            return
        request_thread_stop(self._thread)
        self._stop_btn.setEnabled(False)
        self._status_lbl.setText("正在停止性能分析...")

    def _on_cancelled(self) -> None:
        self._status_lbl.setText("性能分析已取消。")
        _show_profiler_toast("性能分析已取消。", "INFO", "cancel")

    def _set_running_state(self, running: bool) -> None:
        self._btn.setEnabled(not running)
        self._btn.setText("分析中..." if running else "开始分析")
        self._stop_btn.setEnabled(running)
        self._progress.setVisible(running)
        for control in (
            self._model_btn,
            self._dev_combo,
            self._imgsz_combo,
            self._repeat_spin,
            self._hw_btn,
            self._align_btn,
        ):
            control.setEnabled(not running)
        self._export_btn.setEnabled(not running and self._table.rowCount() > 0)

    def _thread_cleanup(self) -> None:
        thread = self.sender()
        if thread is None or thread is self._thread:
            self._thread = None
        delete_thread_later(thread)
        self._set_running_state(False)

    def _on_export_csv(self) -> None:
        if self._table.rowCount() == 0:
            _show_profiler_toast("暂无可导出的性能分析数据。", "WARN", "warning")
            return

        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出 CSV",
            str(get_gui_default("profiler.default_export_filename")),
            "CSV 文件 (*.csv)",
        )
        if not save_path:
            return

        try:
            exported_path = export_profiler_csv(self._table, save_path)
            _show_profiler_toast(
                f"已导出 {exported_path.name}",
                "OK",
                "success",
            )
        except Exception as exc:
            _show_profiler_toast(
                f"导出失败: {_profiler_preview(exc, 'toast_error_message_max_chars')}",
                "ERROR",
                "error",
            )

    def shutdown_background_tasks(self, timeout_ms: int | None = None) -> bool:
        thread = self._thread
        if thread is None:
            return True
        if timeout_ms is None:
            try:
                timeout_ms = _profiler_default_int(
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
            _show_profiler_toast(
                "性能分析仍在停止，请稍后再次关闭。",
                "WARN",
                "warning",
            )
            event.ignore()
            return
        super().closeEvent(event)


install_profiler_page_sections(ProfilerPage)


__all__ = ["ProfilerPage"]
