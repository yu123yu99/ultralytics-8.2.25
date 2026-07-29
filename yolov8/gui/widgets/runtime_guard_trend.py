#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Runtime Guard resource trend normalization and lightweight chart widgets."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

from PySide6.QtCore import Property, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFontMetrics, QPainter, QPainterPath, QPalette, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


def coerce_optional_metric(value) -> float | None:
    """Return a finite non-negative metric, or ``None`` for legacy bad data."""
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number >= 0.0 else None


def coerce_record_flag(value) -> bool:
    """Normalize historical boolean values persisted as strings or numbers."""
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


@dataclass(frozen=True)
class RuntimeTrendPoint:
    sampled_at: str
    gpu_memory_pct: float | None
    gpu_temperature_c: float | None
    pressure_active: bool
    degraded: bool


def build_runtime_trend_points(
    samples: Iterable[object],
    *,
    limit: int | None = None,
) -> list[RuntimeTrendPoint]:
    """Normalize and chronologically order stability samples for charting."""
    points = [
        RuntimeTrendPoint(
            sampled_at=str(getattr(sample, "sampled_at", "") or ""),
            gpu_memory_pct=coerce_optional_metric(
                getattr(sample, "gpu_memory_pct", None)
            ),
            gpu_temperature_c=coerce_optional_metric(
                getattr(sample, "gpu_temperature_c", None)
            ),
            pressure_active=coerce_record_flag(
                getattr(sample, "inference_memory_alert_active", False)
            ),
            degraded=coerce_record_flag(
                getattr(sample, "inference_degraded", False)
            ),
        )
        for sample in samples
    ]
    points.sort(key=lambda point: point.sampled_at)
    normalized_limit = max(int(limit or 0), 0)
    return points[-normalized_limit:] if normalized_limit else points


def _qcolor_property(attribute_name: str) -> Property:
    def getter(widget):
        return getattr(widget, attribute_name)

    def setter(widget, color: QColor) -> None:
        setattr(widget, attribute_name, QColor(color))
        widget.update()

    return Property(QColor, getter, setter)


class RuntimeTrendCanvas(QWidget):
    """Compact dual-line chart with pressure and degradation event markers."""

    chartBackground = _qcolor_property("_chart_background")
    gridLine = _qcolor_property("_grid_line")
    axisText = _qcolor_property("_axis_text")
    gpuLine = _qcolor_property("_gpu_line")
    temperatureLine = _qcolor_property("_temperature_line")
    pressureMarker = _qcolor_property("_pressure_marker")
    degradedMarker = _qcolor_property("_degraded_marker")

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("RuntimeTrendCanvas")
        self.setMinimumSize(280, 150)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._points: list[RuntimeTrendPoint] = []
        self._chart_background = QColor()
        self._grid_line = QColor()
        self._axis_text = QColor()
        self._gpu_line = QColor()
        self._temperature_line = QColor()
        self._pressure_marker = QColor()
        self._degraded_marker = QColor()

    @property
    def points(self) -> tuple[RuntimeTrendPoint, ...]:
        return tuple(self._points)

    def set_points(self, points: Iterable[RuntimeTrendPoint]) -> None:
        self._points = list(points)
        self.update()

    def _color(self, value: QColor, fallback_role: QPalette.ColorRole) -> QColor:
        return QColor(value) if value.isValid() else self.palette().color(fallback_role)

    @staticmethod
    def _sample_label(value: str) -> str:
        text = str(value or "").strip()
        if " " in text:
            return text.rsplit(" ", 1)[-1]
        return text[-8:] if len(text) > 8 else text

    @staticmethod
    def _point_x(index: int, count: int, plot_rect: QRectF) -> float:
        if count <= 1:
            return plot_rect.center().x()
        return plot_rect.left() + index / (count - 1) * plot_rect.width()

    @staticmethod
    def _point_y(value: float, plot_rect: QRectF) -> float:
        normalized = min(max(float(value), 0.0), 100.0)
        return plot_rect.bottom() - normalized / 100.0 * plot_rect.height()

    def _draw_series(
        self,
        painter: QPainter,
        plot_rect: QRectF,
        values: list[float | None],
        color: QColor,
    ) -> None:
        path = QPainterPath()
        previous_valid = False
        latest_point: QPointF | None = None
        for index, value in enumerate(values):
            if value is None:
                previous_valid = False
                continue
            point = QPointF(
                self._point_x(index, len(values), plot_rect),
                self._point_y(value, plot_rect),
            )
            if previous_valid:
                path.lineTo(point)
            else:
                path.moveTo(point)
            previous_valid = True
            latest_point = point

        pen = QPen(color)
        pen.setWidthF(2.0)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)
        if latest_point is not None:
            painter.setBrush(color)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(latest_point, 3.0, 3.0)

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        background = self._color(self._chart_background, QPalette.ColorRole.Base)
        grid = self._color(self._grid_line, QPalette.ColorRole.Midlight)
        text = self._color(self._axis_text, QPalette.ColorRole.PlaceholderText)
        gpu = self._color(self._gpu_line, QPalette.ColorRole.Highlight)
        temperature = self._color(
            self._temperature_line,
            QPalette.ColorRole.LinkVisited,
        )
        pressure = self._color(self._pressure_marker, QPalette.ColorRole.Highlight)
        degraded = self._color(self._degraded_marker, QPalette.ColorRole.BrightText)

        painter.fillRect(self.rect(), background)
        plot_rect = QRectF(
            42.0,
            12.0,
            max(float(self.width()) - 56.0, 1.0),
            max(float(self.height()) - 42.0, 1.0),
        )

        if not self._points:
            painter.setPen(text)
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "暂无资源趋势数据",
            )
            painter.end()
            return

        painter.setFont(self.font())
        grid_pen = QPen(grid)
        grid_pen.setWidthF(1.0)
        painter.setPen(grid_pen)
        metrics = QFontMetrics(painter.font())
        for value in (0, 25, 50, 75, 100):
            y = self._point_y(float(value), plot_rect)
            painter.drawLine(QPointF(plot_rect.left(), y), QPointF(plot_rect.right(), y))
            painter.setPen(text)
            label = str(value)
            painter.drawText(
                QRectF(2.0, y - metrics.height() / 2, 34.0, metrics.height()),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                label,
            )
            painter.setPen(grid_pen)

        self._draw_series(
            painter,
            plot_rect,
            [point.gpu_memory_pct for point in self._points],
            gpu,
        )
        self._draw_series(
            painter,
            plot_rect,
            [point.gpu_temperature_c for point in self._points],
            temperature,
        )

        marker_top = plot_rect.bottom() + 5.0
        marker_width = max(min(plot_rect.width() / max(len(self._points), 1) * 0.6, 8.0), 3.0)
        for index, point in enumerate(self._points):
            marker_color = degraded if point.degraded else pressure
            if point.degraded or point.pressure_active:
                x = self._point_x(index, len(self._points), plot_rect)
                painter.fillRect(
                    QRectF(x - marker_width / 2, marker_top, marker_width, 6.0),
                    marker_color,
                )

        painter.setPen(text)
        left_label = self._sample_label(self._points[0].sampled_at)
        right_label = self._sample_label(self._points[-1].sampled_at)
        label_top = marker_top + 8.0
        painter.drawText(
            QRectF(plot_rect.left(), label_top, plot_rect.width() / 2, metrics.height()),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            left_label,
        )
        painter.drawText(
            QRectF(
                plot_rect.center().x(),
                label_top,
                plot_rect.width() / 2,
                metrics.height(),
            ),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            right_label,
        )
        painter.end()


class RuntimeGuardTrendPanel(QWidget):
    """Trend section combining a compact legend, summary, and chart canvas."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("RuntimeGuardTrendPanel")
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        header = QHBoxLayout()
        header.setSpacing(8)
        self._summary_label = QLabel("暂无采样")
        self._summary_label.setObjectName("RuntimeTrendSummary")
        self._summary_label.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Preferred,
        )
        header.addWidget(self._summary_label, 1)
        header.addLayout(self._legend("RuntimeTrendLegendGpu", "显存"))
        header.addLayout(self._legend("RuntimeTrendLegendTemperature", "温度"))
        header.addLayout(self._legend("RuntimeTrendLegendPressure", "保护"))
        header.addLayout(self._legend("RuntimeTrendLegendDegraded", "降级"))
        root.addLayout(header)

        self._canvas = RuntimeTrendCanvas(self)
        root.addWidget(self._canvas, 1)

    @staticmethod
    def _legend(object_name: str, text: str) -> QHBoxLayout:
        layout = QHBoxLayout()
        layout.setSpacing(4)
        swatch = QFrame()
        swatch.setObjectName(object_name)
        swatch.setFixedSize(8, 8)
        label = QLabel(text)
        label.setObjectName("MutedText")
        layout.addWidget(swatch)
        layout.addWidget(label)
        return layout

    @property
    def point_count(self) -> int:
        return len(self._canvas.points)

    @property
    def points(self) -> tuple[RuntimeTrendPoint, ...]:
        return self._canvas.points

    def set_samples(self, samples: Iterable[object], *, limit: int | None = None) -> None:
        points = build_runtime_trend_points(samples, limit=limit)
        self._canvas.set_points(points)
        if not points:
            self._summary_label.setText("暂无采样")
            self._summary_label.setToolTip("")
            return

        latest_gpu = next(
            (point.gpu_memory_pct for point in reversed(points) if point.gpu_memory_pct is not None),
            None,
        )
        latest_temperature = next(
            (
                point.gpu_temperature_c
                for point in reversed(points)
                if point.gpu_temperature_c is not None
            ),
            None,
        )
        pressure_count = sum(point.pressure_active for point in points)
        degraded_count = sum(point.degraded for point in points)
        gpu_text = "-" if latest_gpu is None else f"{latest_gpu:.1f}%"
        temperature_text = (
            "-" if latest_temperature is None else f"{latest_temperature:.1f}°C"
        )
        summary = (
            f"最近 {len(points)} 个样本 · 显存 {gpu_text} · 温度 {temperature_text} · "
            f"保护 {pressure_count} · 降级 {degraded_count}"
        )
        self._summary_label.setText(summary)
        self._summary_label.setToolTip(summary)


__all__ = [
    "RuntimeGuardTrendPanel",
    "RuntimeTrendCanvas",
    "RuntimeTrendPoint",
    "build_runtime_trend_points",
    "coerce_optional_metric",
    "coerce_record_flag",
]
