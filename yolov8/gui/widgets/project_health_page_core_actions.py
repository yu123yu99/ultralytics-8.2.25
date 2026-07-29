#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Core refresh, summary, and report actions for ProjectHealthPage."""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path

from PySide6.QtGui import QColor
from PySide6.QtWidgets import QTableWidgetItem

from yolov8.gui.widgets.project_health_page_helpers import (
    HealthCheckResult,
    build_diagnostic_report,
    collect_project_health,
    export_diagnostic_report,
    find_missing_config_paths,
    status_to_color,
    status_to_text,
    summarize_results,
)
from yolov8.utils.yolo_support_report import export_yolo_support_report


logger = logging.getLogger(__name__)


def _project_health_facade():
    module = sys.modules.get("yolov8.gui.widgets.project_health_page")
    if module is None:
        from yolov8.gui.widgets import project_health_page as module
    return module


def _project_health_callable(name: str, fallback):
    return getattr(_project_health_facade(), name, fallback)


def _set_status_label(self, text: str, object_name: str = "MutedText") -> None:
        self._status_lbl.setText(text)
        self._status_lbl.setStyleSheet("")
        self._status_lbl.setObjectName(object_name)
        self._status_lbl.style().unpolish(self._status_lbl)
        self._status_lbl.style().polish(self._status_lbl)


def _set_report_error(self, message: str) -> None:
        _set_status_label(self, message, "StatusErrorLabel")
        self._detail_text.setPlainText(message)


def _set_health_loading_state(self) -> None:
        for label in (
            self._total_value_lbl,
            self._ok_value_lbl,
            self._warn_value_lbl,
            self._fail_value_lbl,
        ):
            label.setText("...")
        self._check_table.setRowCount(0)
        self._detail_text.setPlainText(
            "正在后台检查环境、配置、依赖和模型资产，请稍候。"
        )
        self._refresh_btn.setEnabled(False)
        self._refresh_btn.setText("检测中...")
        _set_status_label(self, "正在执行项目健康检查...")


def _apply_health_results(
    self,
    results,
    *,
    checked_at: datetime | None = None,
) -> None:
        self._results = list(results)
        self._missing_config_paths = _project_health_callable(
            "find_missing_config_paths", find_missing_config_paths
        )(self._project_root)
        self._last_checked_at = checked_at or datetime.now()
        self._populate_results()
        self._refresh_yolo_support_panel()
        self._refresh_ecosystem_capability_smoke_panel()


def _apply_health_failure(self, message: str) -> None:
        self._results = [
            HealthCheckResult(
                "健康检查",
                "fail",
                f"执行检查时发生异常: {message}",
                "请查看运行日志并反馈异常堆栈。",
            )
        ]
        self._missing_config_paths = []
        self._last_checked_at = datetime.now()
        self._populate_results()
        self._refresh_yolo_support_panel()
        self._refresh_ecosystem_capability_smoke_panel()


def _refresh_health(self, show_toast: bool = False) -> None:
        try:
            results = _project_health_callable(
                "collect_project_health", collect_project_health
            )(self._project_root)
            self._apply_health_results(results)
            if show_toast:
                _project_health_facade().ToastNotification.show_message(
                    "项目健康检查已完成", level="OK"
                )
        except Exception as exc:
            logger.exception("项目健康检查失败")
            self._apply_health_failure(str(exc))
            if show_toast:
                _project_health_facade().ToastNotification.show_message(
                    "项目健康检查失败", level="ERROR"
                )


def _refresh_health_on_activation(self) -> None:
        if self._skip_next_activation_refresh:
            self._skip_next_activation_refresh = False
            return
        if self._deferred_health_pending:
            return
        self._start_health_refresh(show_toast=False)


def _start_health_refresh(self, show_toast: bool = False) -> None:
        thread = self._health_refresh_thread
        try:
            is_running = thread is not None and thread.isRunning()
        except RuntimeError:
            is_running = False
        if is_running:
            if show_toast:
                _project_health_facade().ToastNotification.show_message(
                    "项目健康检查正在进行", level="WARN"
                )
            return

        self._set_health_loading_state()
        self._health_refresh_show_toast = bool(show_toast)
        thread = None
        try:
            thread_cls = _project_health_facade()._ProjectHealthRefreshThread
            thread = thread_cls(self._project_root, self)
            self._health_refresh_thread = thread
            thread.check_done.connect(self._on_health_refresh_done)
            thread.check_failed.connect(self._on_health_refresh_failed)
            thread.finished.connect(self._on_health_refresh_finished)
            thread.start()
        except Exception as exc:
            logger.exception("项目健康检查任务启动失败")
            self._health_refresh_thread = None
            self._health_refresh_show_toast = False
            self._refresh_btn.setEnabled(True)
            self._refresh_btn.setText("重新检测")
            self._apply_health_failure(str(exc))
            if show_toast:
                _project_health_facade().ToastNotification.show_message(
                    "项目健康检查启动失败", level="ERROR"
                )
            if thread is not None:
                thread.deleteLater()


def _on_health_refresh_done(self, results) -> None:
        try:
            self._apply_health_results(results)
        except Exception as exc:
            logger.exception("项目健康检查结果处理失败")
            self._apply_health_failure(str(exc))
            if self._health_refresh_show_toast:
                _project_health_facade().ToastNotification.show_message(
                    "项目健康检查失败", level="ERROR"
                )
            return
        if self._health_refresh_show_toast:
            _project_health_facade().ToastNotification.show_message(
                "项目健康检查已完成", level="OK"
            )


def _on_health_refresh_failed(self, message: str) -> None:
        logger.error("项目健康检查失败: %s", message)
        self._apply_health_failure(message)
        if self._health_refresh_show_toast:
            _project_health_facade().ToastNotification.show_message(
                "项目健康检查失败", level="ERROR"
            )


def _on_health_refresh_finished(self) -> None:
        thread = self._health_refresh_thread
        self._health_refresh_thread = None
        self._health_refresh_show_toast = False
        self._refresh_btn.setEnabled(True)
        self._refresh_btn.setText("重新检测")
        if thread is not None:
            thread.deleteLater()


def _populate_results(self) -> None:
        summary = _project_health_callable('summarize_results', summarize_results)(self._results)
        self._total_value_lbl.setText(str(summary["total"]))
        self._ok_value_lbl.setText(str(summary["ok"]))
        self._warn_value_lbl.setText(str(summary["warn"]))
        self._fail_value_lbl.setText(str(summary["fail"]))

        self._check_table.setRowCount(len(self._results))
        for row, result in enumerate(self._results):
            values = [
                result.name,
                status_to_text(result.status),
                result.detail,
                result.suggestion,
            ]
            for col, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col == 1:
                    item.setForeground(QColor(status_to_color(result.status)))
                self._check_table.setItem(row, col, item)

        self._detail_text.setPlainText(self._format_summary())
        self._refresh_repair_panel()
        checked_at = self._last_checked_at.strftime("%Y-%m-%d %H:%M:%S") if self._last_checked_at else "-"
        if summary["fail"]:
            _set_status_label(self, f"最近检测: {checked_at}，发现 {summary['fail']} 项异常")
        elif summary["warn"]:
            _set_status_label(self, f"最近检测: {checked_at}，有 {summary['warn']} 项需要关注")
        else:
            _set_status_label(self, f"最近检测: {checked_at}，项目基础状态正常")


def _format_summary(self) -> str:
        return build_diagnostic_report(
            self._results,
            checked_at=self._last_checked_at,
            project_root=self._project_root,
        )


def _copy_summary(self) -> None:
        summary = self._format_summary()
        _project_health_facade().QApplication.clipboard().setText(summary)
        self._detail_text.setPlainText(summary)
        _set_status_label(self, "诊断摘要已复制到剪贴板")
        _project_health_facade().ToastNotification.show_message("诊断摘要已复制到剪贴板", level="OK")


def _export_report(self) -> None:
        try:
            path = _project_health_callable('export_diagnostic_report', export_diagnostic_report)(
                self._results,
                project_root=self._project_root,
                checked_at=self._last_checked_at,
            )
        except Exception as exc:
            logger.exception("诊断报告导出失败")
            message = f"诊断报告导出失败: {exc}"
            _set_report_error(self, message)
            _project_health_facade().ToastNotification.show_message(message, level="ERROR")
            return
        text = self._read_markdown_report(path, "诊断报告")
        if text is None:
            return
        self._detail_text.setPlainText(text)
        _set_status_label(self, f"诊断报告已导出: {path}")
        _project_health_facade().ToastNotification.show_message(f"诊断报告已导出: {path.name}", level="OK")


def _export_yolo_support_report(self) -> None:
        try:
            path = _project_health_callable('export_yolo_support_report', export_yolo_support_report)(
                project_root=self._project_root,
                ecosystem_results=self._ecosystem_smoke_results,
                checked_at=self._last_checked_at,
            )
        except Exception as exc:
            logger.exception("YOLO 支持报告导出失败")
            message = f"YOLO 支持报告导出失败: {exc}"
            _set_report_error(self, message)
            _project_health_facade().ToastNotification.show_message(message, level="ERROR")
            return
        text = self._read_markdown_report(path, "YOLO 支持报告")
        if text is None:
            return
        self._detail_text.setPlainText(text)
        _set_status_label(self, f"YOLO 支持报告已导出: {path}")
        _project_health_facade().ToastNotification.show_message(f"YOLO 支持报告已导出: {path.name}", level="OK")


def _read_markdown_report(self, path_like, report_label: str) -> str | None:
        path = Path(path_like)
        try:
            return path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            logger.exception("%s 读取失败", report_label)
            message = f"{report_label}读取失败: {exc}"
            _set_report_error(self, message)
            _project_health_facade().ToastNotification.show_message(message, level="ERROR")
            return None


_CORE_METHODS = (
    "_set_health_loading_state",
    "_apply_health_results",
    "_apply_health_failure",
    "_refresh_health",
    "_refresh_health_on_activation",
    "_start_health_refresh",
    "_on_health_refresh_done",
    "_on_health_refresh_failed",
    "_on_health_refresh_finished",
    "_populate_results",
    "_format_summary",
    "_copy_summary",
    "_export_report",
    "_export_yolo_support_report",
    "_read_markdown_report",
)


def install_project_health_page_core_actions(page_cls) -> None:
    for name in _CORE_METHODS:
        setattr(page_cls, name, globals()[name])
