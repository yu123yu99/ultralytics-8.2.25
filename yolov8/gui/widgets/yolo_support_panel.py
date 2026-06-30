#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""YOLO 支持矩阵面板共享组件。"""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QBrush
from PySide6.QtWidgets import (
    QFrame,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from yolov8.gui.widgets.control_metrics import apply_action_button_metrics
from yolov8.utils.yolo_family_adapter import build_yolo_support_matrix

_CYAN = "#00E5FF"
_TEXT = "#D1D5DB"
_MUTED = "#9CA3AF"
_BORDER = "#30363D"
_SURFACE = "#161B22"
_CURRENT_ROW = "#11243A"

_CAPABILITY_NAMES = [
    "train",
    "validate",
    "predict",
    "track",
    "export",
    "report",
    "leaderboard",
    "ab_test",
    "release",
]


def create_yolo_support_panel(
    owner: Any,
    refresh_slot,
    *,
    title: str = "YOLO 支持矩阵",
    button_text: str = "刷新支持矩阵",
    summary_text: str = "正在统计当前家族与任务能力...",
) -> QFrame:
    """创建共享支持矩阵卡片，并把控件挂到 owner 上。"""
    panel = QFrame()
    panel.setObjectName("Card")
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(12, 12, 12, 12)
    layout.setSpacing(8)

    header_row = QHBoxLayout()
    header_row.setSpacing(8)
    title_lbl = QLabel(title)
    title_lbl.setObjectName("CardTitleAccent")
    header_row.addWidget(title_lbl)
    header_row.addStretch()

    refresh_btn = QPushButton(button_text)
    refresh_btn.setObjectName("BtnSecondary")
    apply_action_button_metrics(refresh_btn)
    refresh_btn.clicked.connect(refresh_slot)
    header_row.addWidget(refresh_btn, alignment=Qt.AlignmentFlag.AlignRight)
    layout.addLayout(header_row)

    summary_lbl = QLabel(summary_text)
    summary_lbl.setWordWrap(True)
    summary_lbl.setStyleSheet(f"color: {_MUTED}; font-size: 11px;")
    layout.addWidget(summary_lbl)

    table = QTableWidget(0, 12)
    table.setHorizontalHeaderLabels(
        ["家族", "任务", "训练", "验证", "推理", "跟踪", "导出", "报告", "排行", "A/B", "发布", "说明"]
    )
    table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
    table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
    for idx in range(2, 11):
        table.horizontalHeader().setSectionResizeMode(idx, QHeaderView.ResizeMode.ResizeToContents)
    table.horizontalHeader().setSectionResizeMode(11, QHeaderView.ResizeMode.Stretch)
    table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    table.setAlternatingRowColors(True)
    table.setStyleSheet(
        f"""
        QTableWidget {{
            background: {_SURFACE}; color: {_TEXT};
            gridline-color: {_BORDER}; font-size: 11px;
            border: 1px solid {_BORDER};
        }}
        QHeaderView::section {{
            background: #1C2128; color: {_CYAN};
            font-size: 11px; font-weight: 600;
            padding: 6px; border: 1px solid {_BORDER};
        }}
        """
    )
    layout.addWidget(table, 1)

    owner._support_panel = panel
    owner._support_refresh_btn = refresh_btn
    owner._support_summary_lbl = summary_lbl
    owner._support_table = table
    return panel


def populate_yolo_support_panel(
    table: QTableWidget | None,
    summary_label: QLabel | None,
    *,
    config=None,
    current_profile=None,
    summary_prefix: str = "当前已纳入",
) -> None:
    """刷新共享支持矩阵内容。"""
    if table is None:
        return

    profiles = build_yolo_support_matrix(config=config)
    current_family = str(getattr(current_profile, "family", "") or "").strip().lower()
    current_task = str(getattr(current_profile, "task_type", "") or "").strip().lower()
    table.setRowCount(len(profiles))
    for row, profile in enumerate(profiles):
        values = [profile.version, profile.task_label]
        values.extend("支持" if profile.capability_enabled(name) else "灰置" for name in _CAPABILITY_NAMES)
        primary_reason = ""
        for name in _CAPABILITY_NAMES:
            if not profile.capability_enabled(name):
                primary_reason = profile.capability_reason(name)
                if primary_reason:
                    break
        if not primary_reason and profile.notes:
            primary_reason = profile.notes[0]
        values.append(primary_reason)

        is_current = (
            str(profile.family).strip().lower() == current_family
            and str(profile.task_type).strip().lower() == current_task
        )
        for col, value in enumerate(values):
            item = QTableWidgetItem(str(value))
            if 2 <= col <= 10:
                enabled = values[col] == "支持"
                item.setForeground(QColor("#10B981" if enabled else "#F59E0B"))
            if is_current:
                item.setBackground(QBrush(QColor(_CURRENT_ROW)))
            table.setItem(row, col, item)

    if summary_label is not None:
        enabled_count = sum(
            1
            for profile in profiles
            for name in _CAPABILITY_NAMES
            if profile.capability_enabled(name)
        )
        total_count = len(profiles) * len(_CAPABILITY_NAMES)
        current_suffix = ""
        if current_profile is not None:
            current_suffix = f" 当前模型：{current_profile.version} / {current_profile.task_label}。"
        summary_label.setText(
            f"{summary_prefix} {len(profiles)} 个家族 / 任务条目，已开放能力 {enabled_count}/{total_count}。{current_suffix}".strip()
        )
