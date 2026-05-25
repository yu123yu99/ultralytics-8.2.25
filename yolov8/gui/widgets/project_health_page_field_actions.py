#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Field diagnostics actions for ProjectHealthPage."""

from __future__ import annotations

import logging
import sys
from datetime import datetime

from yolov8.gui.widgets.project_health_page_helpers import (
    HealthCheckResult,
    find_missing_config_paths,
    summarize_results,
)


logger = logging.getLogger(__name__)


def _project_health_facade():
    module = sys.modules.get("yolov8.gui.widgets.project_health_page")
    if module is None:
        from yolov8.gui.widgets import project_health_page as module
    return module


def _project_health_callable(name: str, fallback):
    return getattr(_project_health_facade(), name, fallback)


def _set_field_diagnostics_state(self, running: bool) -> None:
        if hasattr(self, "_field_check_btn"):
            self._field_check_btn.setEnabled(not running)
            self._field_check_btn.setText("自检中..." if running else "一键实机自检")


def _run_field_diagnostics(self) -> None:
        if self._field_diagnostics_thread and self._field_diagnostics_thread.isRunning():
            _project_health_facade().ToastNotification.show_message("一键实机自检正在运行，请稍候", level="INFO")
            return

        self._set_field_diagnostics_state(True)
        self._status_lbl.setText("正在执行一键实机自检，摄像头、CUDA、端口和权限检测会在后台完成...")
        self._field_diagnostics_thread = _project_health_facade()._FieldDiagnosticsThread(self._project_root, self)
        self._field_diagnostics_thread.diagnostics_done.connect(self._on_field_diagnostics_done)
        self._field_diagnostics_thread.diagnostics_failed.connect(self._on_field_diagnostics_failed)
        self._field_diagnostics_thread.finished.connect(self._on_field_diagnostics_finished)
        self._field_diagnostics_thread.start()


def _on_field_diagnostics_done(self, results: list[HealthCheckResult]) -> None:
        self._results = list(results)
        self._missing_config_paths = _project_health_callable('find_missing_config_paths', find_missing_config_paths)(self._project_root)
        self._last_checked_at = datetime.now()
        self._populate_results()
        summary = _project_health_callable('summarize_results', summarize_results)(self._results)
        if summary["fail"]:
            _project_health_facade().ToastNotification.show_message(
                f"一键实机自检完成，发现 {summary['fail']} 项异常",
                level="ERROR",
            )
        elif summary["warn"]:
            _project_health_facade().ToastNotification.show_message(
                f"一键实机自检完成，有 {summary['warn']} 项提醒",
                level="WARN",
            )
        else:
            _project_health_facade().ToastNotification.show_message("一键实机自检通过，当前设备状态正常", level="OK")


def _on_field_diagnostics_failed(self, message: str) -> None:
        self._results = [
            HealthCheckResult(
                "一键实机自检",
                "fail",
                f"执行实机自检时发生异常: {message}",
                "请查看运行日志并根据异常堆栈修复环境或配置。",
            )
        ]
        self._missing_config_paths = []
        self._last_checked_at = datetime.now()
        self._populate_results()
        _project_health_facade().ToastNotification.show_message("一键实机自检失败", level="ERROR")


def _on_field_diagnostics_finished(self) -> None:
        self._set_field_diagnostics_state(False)
        self._field_diagnostics_thread = None


_FIELD_METHODS = ('_set_field_diagnostics_state', '_run_field_diagnostics', '_on_field_diagnostics_done', '_on_field_diagnostics_failed', '_on_field_diagnostics_finished')


def install_project_health_page_field_actions(page_cls) -> None:
    for name in _FIELD_METHODS:
        setattr(page_cls, name, globals()[name])
