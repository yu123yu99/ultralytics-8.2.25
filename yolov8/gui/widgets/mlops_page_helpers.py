#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MLOpsPage 的辅助控件与共享样式。"""
from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

_BG_PRIMARY = "#0A0E1A"
_BG_CARD = "#0F1629"
_BG_SURFACE = "#131B2E"
_BORDER = "#1A2035"
_CYAN = "#00E5FF"
_TEXT_PRIMARY = "#E2E8F0"
_TEXT_MUTED = "#6B7280"
_SUCCESS = "#10B981"
_WARN = "#F59E0B"
_ERROR = "#EF4444"
_VIOLET = "#8B5CF6"

_PAGE_STYLE = f"""
QWidget {{
    background: {_BG_PRIMARY};
    color: {_TEXT_PRIMARY};
}}
QFrame#Card {{
    background: {_BG_SURFACE};
    border: 1px solid {_BORDER};
    border-radius: 10px;
}}
QGroupBox {{
    color: {_TEXT_MUTED};
    font-size: 10px;
    border: 1px solid {_BORDER};
    border-radius: 8px;
    margin-top: 8px;
    padding-top: 12px;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}}
QPushButton {{
    min-height: 32px;
    padding: 0 12px;
    border-radius: 8px;
    border: 1px solid {_BORDER};
    background: {_BG_CARD};
    color: {_TEXT_PRIMARY};
    font-size: 11px;
    font-weight: 600;
}}
QPushButton:hover {{
    border-color: {_CYAN};
}}
QPushButton#BtnPrimary {{
    background: {_CYAN};
    color: {_BG_PRIMARY};
    border-color: {_CYAN};
}}
QPushButton#BtnDanger {{
    background: {_ERROR};
    color: white;
    border-color: {_ERROR};
}}
QPushButton#BtnSecondary {{
    background: {_BG_CARD};
    color: {_TEXT_PRIMARY};
}}
QDoubleSpinBox, QSpinBox {{
    min-height: 30px;
    padding: 2px 8px;
    border-radius: 6px;
    border: 1px solid {_BORDER};
    background: {_BG_CARD};
    color: {_TEXT_PRIMARY};
}}
QTableWidget {{
    background: {_BG_CARD};
    color: {_TEXT_PRIMARY};
    border: 1px solid {_BORDER};
    font-size: 11px;
    gridline-color: {_BORDER};
}}
QHeaderView::section {{
    background: {_BG_SURFACE};
    color: {_TEXT_MUTED};
    border: 1px solid {_BORDER};
    padding: 4px;
}}
QTextEdit {{
    background: {_BG_CARD};
    color: {_TEXT_PRIMARY};
    border: 1px solid {_BORDER};
    border-radius: 8px;
    font-size: 10px;
    font-family: Consolas;
}}
"""


class _DriftGauge(QWidget):
    """实时置信度漂移图。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(200, 100)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._baseline: Optional[float] = None
        self._current: Optional[float] = None
        self._history: list[float] = []

    def update_stats(self, stats: dict) -> None:
        self._baseline = stats.get("baseline_conf")
        self._current = stats.get("current_conf")
        if self._current is not None:
            self._history.append(self._current)
            if len(self._history) > 60:
                self._history.pop(0)
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        width, height = self.width(), self.height()
        pad_l, pad_r, pad_t, pad_b = 48, 12, 18, 28
        painter.fillRect(0, 0, width, height, QColor(_BG_CARD))

        painter.setPen(QColor(_TEXT_MUTED))
        painter.setFont(QFont("Arial", 8, QFont.Weight.Bold))
        painter.drawText(pad_l, 14, "置信度趋势（当前值 vs 基线）")

        if not self._history:
            painter.setPen(QColor(_TEXT_MUTED))
            painter.drawText(
                0,
                0,
                width,
                height,
                Qt.AlignmentFlag.AlignCenter,
                "等待推理数据...",
            )
            painter.end()
            return

        plot_w = width - pad_l - pad_r
        plot_h = height - pad_t - pad_b

        for value in [0.25, 0.5, 0.75, 1.0]:
            y = pad_t + plot_h * (1 - value)
            painter.setPen(QPen(QColor(_BORDER), 1, Qt.PenStyle.DashLine))
            painter.drawLine(pad_l, int(y), pad_l + plot_w, int(y))
            painter.setPen(QColor(_TEXT_MUTED))
            painter.setFont(QFont("Arial", 7))
            painter.drawText(
                2,
                int(y) - 4,
                40,
                12,
                Qt.AlignmentFlag.AlignRight,
                f"{value:.0%}",
            )

        pen_cur = QPen(QColor(_CYAN), 2)
        painter.setPen(pen_cur)
        points = []
        n_points = len(self._history)
        for index, value in enumerate(self._history):
            x = pad_l + plot_w * index / max(n_points - 1, 1)
            y = pad_t + plot_h * (1 - value)
            points.append((int(x), int(y)))
        for index in range(len(points) - 1):
            painter.drawLine(
                points[index][0],
                points[index][1],
                points[index + 1][0],
                points[index + 1][1],
            )

        if self._baseline is not None:
            y_base = pad_t + plot_h * (1 - self._baseline)
            painter.setPen(QPen(QColor(_SUCCESS), 1, Qt.PenStyle.DashLine))
            painter.drawLine(pad_l, int(y_base), pad_l + plot_w, int(y_base))
            painter.setPen(QColor(_SUCCESS))
            painter.setFont(QFont("Arial", 7))
            painter.drawText(pad_l + 4, int(y_base) - 4, f"基线 {self._baseline:.3f}")

        if self._current is not None:
            delta_text = ""
            color = _CYAN
            if self._baseline:
                drop_pct = (self._baseline - self._current) / self._baseline * 100
                delta_text = f" ({drop_pct:+.1f}%)"
                color = _ERROR if drop_pct >= 10 else _WARN if drop_pct >= 5 else _SUCCESS
            painter.setPen(QColor(color))
            painter.setFont(QFont("Arial", 8, QFont.Weight.Bold))
            painter.drawText(
                width - 150,
                height - pad_b + 6,
                f"当前值: {self._current:.3f}{delta_text}",
            )

        painter.end()


__all__ = [
    "_BG_CARD",
    "_BG_PRIMARY",
    "_BG_SURFACE",
    "_BORDER",
    "_CYAN",
    "_DriftGauge",
    "_ERROR",
    "_PAGE_STYLE",
    "_SUCCESS",
    "_TEXT_MUTED",
    "_TEXT_PRIMARY",
    "_VIOLET",
    "_WARN",
]
