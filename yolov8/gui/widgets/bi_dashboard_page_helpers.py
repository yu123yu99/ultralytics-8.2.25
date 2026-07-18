#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BIDashboardPage 的辅助图表控件。"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

from PySide6.QtCore import Property, QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
)
from PySide6.QtWidgets import QSizePolicy, QWidget

_LINE_COLORS = [
    "#00E5FF",
    "#10B981",
    "#F59E0B",
    "#EF4444",
    "#8B5CF6",
    "#EC4899",
    "#14B8A6",
    "#F97316",
]


class _ThemeAwareChartWidget(QWidget):
    """Expose chart colors as QSS-settable properties for custom painting."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        palette = self.palette()
        self._chart_background = palette.color(QPalette.ColorRole.Window)
        self._chart_border = palette.color(QPalette.ColorRole.Mid)
        self._chart_text = palette.color(QPalette.ColorRole.Text)
        self._chart_muted_text = palette.color(QPalette.ColorRole.PlaceholderText)
        self._chart_track = palette.color(QPalette.ColorRole.AlternateBase)

    def _get_chart_background(self) -> QColor:
        return self._chart_background

    def _set_chart_background(self, color: QColor) -> None:
        self._chart_background = QColor(color)
        self.update()

    def _get_chart_border(self) -> QColor:
        return self._chart_border

    def _set_chart_border(self, color: QColor) -> None:
        self._chart_border = QColor(color)
        self.update()

    def _get_chart_text(self) -> QColor:
        return self._chart_text

    def _set_chart_text(self, color: QColor) -> None:
        self._chart_text = QColor(color)
        self.update()

    def _get_chart_muted_text(self) -> QColor:
        return self._chart_muted_text

    def _set_chart_muted_text(self, color: QColor) -> None:
        self._chart_muted_text = QColor(color)
        self.update()

    def _get_chart_track(self) -> QColor:
        return self._chart_track

    def _set_chart_track(self, color: QColor) -> None:
        self._chart_track = QColor(color)
        self.update()

    chartBackground = Property(QColor, _get_chart_background, _set_chart_background)
    chartBorder = Property(QColor, _get_chart_border, _set_chart_border)
    chartText = Property(QColor, _get_chart_text, _set_chart_text)
    chartMutedText = Property(QColor, _get_chart_muted_text, _set_chart_muted_text)
    chartTrack = Property(QColor, _get_chart_track, _set_chart_track)


class _LineChartWidget(_ThemeAwareChartWidget):
    """基于 QPainter 的多时间序列折线图。"""

    def __init__(self, title: str = "", parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(300, 180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._title = title
        self._series: Dict[str, List[float]] = {}
        self._labels: List[str] = []

    def set_data(self, series: Dict[str, List[float]], labels: List[str]) -> None:
        self._series = series
        self._labels = labels
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        width, height = self.width(), self.height()
        pad_l, pad_r, pad_t, pad_b = 48, 16, 28, 36
        painter.fillRect(0, 0, width, height, self._chart_background)

        if self._title:
            painter.setPen(self._chart_muted_text)
            painter.setFont(QFont("Arial", 9, QFont.Weight.Bold))
            painter.drawText(pad_l, 18, self._title)

        plot_w = width - pad_l - pad_r
        plot_h = height - pad_t - pad_b

        if not self._series or not any(len(values) > 1 for values in self._series.values()):
            painter.setPen(self._chart_muted_text)
            painter.setFont(QFont("Arial", 9))
            painter.drawText(
                QRectF(0, 0, width, height),
                Qt.AlignmentFlag.AlignCenter,
                "暂无数据",
            )
            painter.end()
            return

        all_vals = [value for series in self._series.values() for value in series]
        max_val = max(all_vals) if all_vals else 1
        if max_val == 0:
            max_val = 1

        grid_pen = QPen(self._chart_border)
        grid_pen.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(grid_pen)
        for i in range(5):
            y = pad_t + plot_h * i / 4
            painter.drawLine(int(pad_l), int(y), int(pad_l + plot_w), int(y))
            label = f"{max_val * (4 - i) / 4:.0f}"
            painter.setPen(self._chart_muted_text)
            painter.setFont(QFont("Arial", 7))
            painter.drawText(2, int(y) + 4, 40, 12, Qt.AlignmentFlag.AlignRight, label)
            painter.setPen(grid_pen)

        for idx, (series_name, values) in enumerate(self._series.items()):
            if len(values) < 2:
                continue
            color = QColor(_LINE_COLORS[idx % len(_LINE_COLORS)])
            pen = QPen(color, 2)
            painter.setPen(pen)

            points = []
            n = len(values)
            for i, value in enumerate(values):
                x = pad_l + plot_w * i / (n - 1)
                y = pad_t + plot_h * (1 - value / max_val)
                points.append(QPointF(x, y))

            path = QPainterPath()
            path.moveTo(points[0])
            for point in points[1:]:
                path.lineTo(point)
            path.lineTo(points[-1].x(), pad_t + plot_h)
            path.lineTo(points[0].x(), pad_t + plot_h)
            path.closeSubpath()

            grad = QLinearGradient(0, pad_t, 0, pad_t + plot_h)
            grad.setColorAt(0, QColor(color.red(), color.green(), color.blue(), 60))
            grad.setColorAt(1, QColor(color.red(), color.green(), color.blue(), 5))
            painter.fillPath(path, QBrush(grad))

            painter.setPen(pen)
            for i in range(len(points) - 1):
                painter.drawLine(points[i], points[i + 1])

            painter.setFont(QFont("Arial", 7))
            painter.drawText(int(pad_l + plot_w + 4), int(pad_t + idx * 14 + 8), series_name[:12])

        if self._labels:
            n_labels = len(self._labels)
            step = max(1, n_labels // 6)
            painter.setPen(self._chart_muted_text)
            painter.setFont(QFont("Arial", 7))
            for i in range(0, n_labels, step):
                x = pad_l + plot_w * i / max(n_labels - 1, 1)
                label = self._labels[i][-5:]
                painter.drawText(
                    int(x) - 15,
                    height - 4,
                    30,
                    12,
                    Qt.AlignmentFlag.AlignCenter,
                    label,
                )

        painter.end()


class _BarChartWidget(_ThemeAwareChartWidget):
    """用于类别频次排行的横向柱状图。"""

    def __init__(self, title: str = "", parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(200, 160)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._title = title
        self._data: Dict[str, int] = {}

    def set_data(self, data: Dict[str, int]) -> None:
        self._data = dict(list(data.items())[:10])
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        width, height = self.width(), self.height()
        pad_l, pad_r, pad_t, pad_b = 80, 50, 24, 8
        painter.fillRect(0, 0, width, height, self._chart_background)

        if self._title:
            painter.setPen(self._chart_muted_text)
            painter.setFont(QFont("Arial", 9, QFont.Weight.Bold))
            painter.drawText(pad_l, 16, self._title)

        if not self._data:
            painter.setPen(self._chart_muted_text)
            painter.drawText(
                QRectF(0, 0, width, height),
                Qt.AlignmentFlag.AlignCenter,
                "暂无数据",
            )
            painter.end()
            return

        items = list(self._data.items())
        max_val = max(v for _, v in items) or 1
        n = len(items)
        bar_h = max(6, (height - pad_t - pad_b) // n - 4)
        plot_w = width - pad_l - pad_r

        for i, (name, value) in enumerate(items):
            color = QColor(_LINE_COLORS[i % len(_LINE_COLORS)])
            y = pad_t + i * (bar_h + 4)
            bar_w = int(plot_w * value / max_val)

            painter.fillRect(pad_l, y, plot_w, bar_h, self._chart_track)
            painter.fillRect(pad_l, y, bar_w, bar_h, color)

            painter.setPen(self._chart_text)
            painter.setFont(QFont("Arial", 8))
            painter.drawText(
                0,
                y,
                pad_l - 4,
                bar_h,
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                name[:10],
            )
            painter.setPen(self._chart_muted_text)
            painter.drawText(
                pad_l + bar_w + 4,
                y,
                40,
                bar_h,
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                str(value),
            )

        painter.end()


class _HeatmapWidget(_ThemeAwareChartWidget):
    """24 小时告警热力图。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(300, 140)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._matrix: Dict[str, List[int]] = {}

    def set_data(self, rows: List[Dict]) -> None:
        matrix: Dict[str, List[int]] = defaultdict(lambda: [0] * 24)
        for row in rows:
            try:
                hour = int(row["bucket"].split(" ")[1].split(":")[0])
                matrix[row["rule_id"]][hour] += row["count"]
            except (IndexError, ValueError, KeyError):
                pass
        self._matrix = dict(matrix)
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        width, height = self.width(), self.height()
        pad_l, pad_r, pad_t, pad_b = 80, 8, 28, 24

        painter.fillRect(0, 0, width, height, self._chart_background)
        painter.setPen(self._chart_muted_text)
        painter.setFont(QFont("Arial", 9, QFont.Weight.Bold))
        painter.drawText(pad_l, 16, "24 小时告警热力图")

        if not self._matrix:
            painter.setPen(self._chart_muted_text)
            painter.drawText(
                QRectF(0, 0, width, height),
                Qt.AlignmentFlag.AlignCenter,
                "暂无数据",
            )
            painter.end()
            return

        rules = list(self._matrix.keys())[:8]
        n_rules = len(rules)
        cell_w = (width - pad_l - pad_r) / 24
        cell_h = (height - pad_t - pad_b) / max(n_rules, 1)

        max_count = max((v for rule in rules for v in self._matrix[rule]), default=1) or 1

        for row_i, rule_id in enumerate(rules):
            vals = self._matrix[rule_id]
            y = pad_t + row_i * cell_h
            painter.setPen(self._chart_muted_text)
            painter.setFont(QFont("Arial", 7))
            painter.drawText(
                0,
                int(y),
                pad_l - 2,
                int(cell_h),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                rule_id[:10],
            )
            for col_i, cnt in enumerate(vals):
                x = pad_l + col_i * cell_w
                intensity = cnt / max_count if max_count > 0 else 0
                r = int(0xEF * intensity + self._chart_track.red() * (1 - intensity))
                g = int(0x44 * intensity + self._chart_track.green() * (1 - intensity))
                b = int(0x44 * intensity + self._chart_track.blue() * (1 - intensity))
                painter.fillRect(
                    QRectF(x + 1, y + 1, cell_w - 2, cell_h - 2),
                    QColor(r, g, b),
                )
                if cnt > 0 and cell_w > 14:
                    painter.setPen(QColor(255, 255, 255, 200))
                    painter.setFont(QFont("Arial", 6))
                    painter.drawText(
                        QRectF(x, y, cell_w, cell_h),
                        Qt.AlignmentFlag.AlignCenter,
                        str(cnt),
                    )

        painter.setPen(self._chart_muted_text)
        painter.setFont(QFont("Arial", 6))
        for hour in range(0, 24, 4):
            x = pad_l + hour * cell_w
            painter.drawText(int(x), height - 4, 20, 12, Qt.AlignmentFlag.AlignCenter, f"{hour:02d}")

        painter.end()


__all__ = ["_BarChartWidget", "_HeatmapWidget", "_LineChartWidget"]
