#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""项目健康中心的视觉常量与兼容导出。"""
from __future__ import annotations

from yolov8.gui.widgets.project_health_page_checks import (
    ConfigPathIssue,
    HealthCheckResult,
    STATUS_FAIL,
    STATUS_OK,
    STATUS_WARN,
    build_diagnostic_report,
    collect_field_diagnostics,
    collect_project_health,
    export_diagnostic_report,
    find_missing_config_paths,
    get_project_root,
    ignore_config_path_issue,
    repair_config_path,
    status_to_text,
    summarize_results,
)


_GREEN = "#10B981"
_YELLOW = "#F59E0B"
_RED = "#EF4444"
_MUTED = "#94A3B8"


def status_to_color(status: str) -> str:
    return {
        STATUS_OK: _GREEN,
        STATUS_WARN: _YELLOW,
        STATUS_FAIL: _RED,
    }.get(status, _MUTED)


__all__ = [
    "ConfigPathIssue",
    "HealthCheckResult",
    "STATUS_FAIL",
    "STATUS_OK",
    "STATUS_WARN",
    "build_diagnostic_report",
    "collect_field_diagnostics",
    "collect_project_health",
    "export_diagnostic_report",
    "find_missing_config_paths",
    "get_project_root",
    "ignore_config_path_issue",
    "repair_config_path",
    "status_to_color",
    "status_to_text",
    "summarize_results",
]
