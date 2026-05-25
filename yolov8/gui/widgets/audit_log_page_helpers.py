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

_BG        = "#0D1117"
_SURFACE   = "#161B22"
_BORDER    = "#30363D"
_CYAN      = "#58A6FF"
_GREEN     = "#3FB950"
_YELLOW    = "#D29922"
_RED       = "#F85149"
_TEXT      = "#E6EDF3"
_TEXT_DIM  = "#8B949E"
_CARD_BG   = "#1C2128"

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
    def __init__(self, title: str, value: str, color: str, parent=None):
        super().__init__(parent)
        self.setFixedHeight(90)
        self.setStyleSheet(f"""
            QFrame {{
                background: {_CARD_BG};
                border: 1px solid {color}33;
                border-radius: 10px;
                border-left: 3px solid {color};
            }}
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 10, 16, 10)
        layout.setSpacing(4)

        self._val_lbl = QLabel(value)
        self._val_lbl.setStyleSheet(f"color: {color}; font-size: 26px; font-weight: 700; background: transparent; border: none;")

        title_lbl = QLabel(title)
        title_lbl.setStyleSheet(f"color: {_TEXT_DIM}; font-size: 11px; background: transparent; border: none;")

        layout.addWidget(self._val_lbl)
        layout.addWidget(title_lbl)

    def set_value(self, value: str):
        self._val_lbl.setText(value)


# ── 样式化表格 ────────────────────────────────────────────────────────────────

def _make_table(headers: List[str]) -> QTableWidget:
    tbl = QTableWidget(0, len(headers))
    tbl.setHorizontalHeaderLabels(headers)
    tbl.setStyleSheet(f"""
        QTableWidget {{
            background: {_SURFACE};
            color: {_TEXT};
            gridline-color: {_BORDER};
            font-size: 12px;
            border: 1px solid {_BORDER};
            selection-background-color: {_CYAN}33;
        }}
        QHeaderView::section {{
            background: {_CARD_BG};
            color: {_CYAN};
            font-size: 11px;
            font-weight: 600;
            padding: 6px;
            border: 1px solid {_BORDER};
        }}
        QTableWidget::item {{ padding: 4px 8px; border: none; }}
    """)
    tbl.horizontalHeader().setStretchLastSection(True)
    tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
    tbl.verticalHeader().setVisible(False)
    tbl.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    tbl.setAlternatingRowColors(True)
    tbl.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
    return tbl


# ── 主页面 ────────────────────────────────────────────────────────────────────

__all__ = ["_QueryThread", "_SummaryCard", "_make_table"]
