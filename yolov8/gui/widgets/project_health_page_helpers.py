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


_BG = "#0A0E1A"
_CARD = "#101827"
_CARD_ALT = "#0F172A"
_BORDER = "#1E293B"
_CYAN = "#00E5FF"
_GREEN = "#10B981"
_YELLOW = "#F59E0B"
_RED = "#EF4444"
_TEXT = "#E5E7EB"
_MUTED = "#94A3B8"

PAGE_STYLE = f"""
QWidget {{
    background: {_BG};
    color: {_TEXT};
    font-family: "Microsoft YaHei";
}}
QFrame#Card {{
    background: {_CARD};
    border: 1px solid {_BORDER};
    border-radius: 10px;
}}
QLabel#PageTitle {{
    color: {_CYAN};
    font-size: 18px;
    font-weight: 800;
    letter-spacing: 1px;
}}
QLabel#SectionTitle {{
    color: {_TEXT};
    font-size: 12px;
    font-weight: 700;
}}
QLabel#MutedText {{
    color: {_MUTED};
    font-size: 11px;
}}
QPushButton {{
    min-height: 28px;
    padding: 4px 12px;
    border-radius: 7px;
    font-weight: 700;
}}
QPushButton#BtnPrimary {{
    color: #031018;
    background: {_CYAN};
    border: 1px solid {_CYAN};
}}
QPushButton#BtnSecondary {{
    color: {_CYAN};
    background: {_CARD_ALT};
    border: 1px solid {_BORDER};
}}
QPushButton#BtnSecondary::menu-indicator {{
    image: none;
    width: 0px;
}}
QPushButton:hover {{
    border-color: {_CYAN};
}}
QMenu {{
    background: {_CARD};
    color: {_TEXT};
    border: 1px solid {_BORDER};
    border-radius: 8px;
    padding: 6px;
}}
QMenu::item {{
    min-width: 170px;
    padding: 7px 18px;
    border-radius: 6px;
}}
QMenu::item:selected {{
    background: #123142;
    color: {_CYAN};
}}
QMenu::separator {{
    height: 1px;
    background: {_BORDER};
    margin: 5px 8px;
}}
QComboBox {{
    min-height: 28px;
    padding: 3px 8px;
    background: {_CARD_ALT};
    color: {_TEXT};
    border: 1px solid {_BORDER};
    border-radius: 7px;
}}
QComboBox:focus {{
    border-color: {_CYAN};
}}
QTableWidget {{
    background: #080B14;
    color: {_TEXT};
    gridline-color: {_BORDER};
    border: 1px solid {_BORDER};
    selection-background-color: #123142;
    selection-color: {_TEXT};
}}
QHeaderView::section {{
    background: {_CARD_ALT};
    color: {_CYAN};
    border: 1px solid {_BORDER};
    padding: 6px;
    font-weight: 700;
}}
QTabWidget#HealthTabs::pane {{
    border: 1px solid {_BORDER};
    border-radius: 10px;
    background: #0B1220;
    top: -1px;
}}
QTabBar::tab {{
    color: {_MUTED};
    background: {_CARD_ALT};
    border: 1px solid {_BORDER};
    border-bottom: none;
    padding: 7px 18px;
    margin-right: 3px;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
}}
QTabBar::tab:selected {{
    color: {_CYAN};
    background: {_CARD};
    border-color: {_CYAN};
}}
QScrollArea {{
    border: none;
    background: transparent;
}}
QScrollBar:vertical {{
    width: 8px;
    background: transparent;
}}
QScrollBar::handle:vertical {{
    background: #263449;
    border-radius: 4px;
}}
QTextEdit {{
    background: #080B14;
    color: {_MUTED};
    border: 1px solid {_BORDER};
    border-radius: 8px;
    font-family: Consolas, "Microsoft YaHei";
    font-size: 11px;
}}
"""


def status_to_color(status: str) -> str:
    return {
        STATUS_OK: _GREEN,
        STATUS_WARN: _YELLOW,
        STATUS_FAIL: _RED,
    }.get(status, _MUTED)


__all__ = [
    "ConfigPathIssue",
    "HealthCheckResult",
    "PAGE_STYLE",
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
