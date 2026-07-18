#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Helper classes extracted from AuditLogPage."""
from __future__ import annotations

from typing import List

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

class _QueryThread(QThread):
    finished = Signal(list)

    def __init__(self, query_fn, parent=None):
        super().__init__(parent)
        self._fn = query_fn

    def run(self):
        try:
            result = self._fn()
            self.finished.emit(result)
        except Exception as exc:
            self.finished.emit([])


# ── 统计摘要卡片 ──────────────────────────────────────────────────────────────

class _SummaryCard(QFrame):
    def __init__(self, title: str, value: str, metric_object_name: str, parent=None):
        super().__init__(parent)
        self.setObjectName("AuditLogSummaryCard")
        self.setFixedHeight(90)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 10, 16, 10)
        layout.setSpacing(4)

        self._val_lbl = QLabel(value)
        self._val_lbl.setObjectName(metric_object_name)

        title_lbl = QLabel(title)
        title_lbl.setObjectName("MetricLabel")

        layout.addWidget(self._val_lbl)
        layout.addWidget(title_lbl)

    def set_value(self, value: str):
        self._val_lbl.setText(value)


# ── 样式化表格 ────────────────────────────────────────────────────────────────

def _make_table(headers: List[str]) -> QTableWidget:
    tbl = QTableWidget(0, len(headers))
    tbl.setObjectName("AuditLogTable")
    tbl.setHorizontalHeaderLabels(headers)
    tbl.horizontalHeader().setStretchLastSection(True)
    tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
    tbl.verticalHeader().setVisible(False)
    tbl.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    tbl.setAlternatingRowColors(True)
    tbl.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    return tbl


# ── 主页面 ────────────────────────────────────────────────────────────────────

__all__ = ["_QueryThread", "_SummaryCard", "_make_table"]
