#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Runtime Guard per-channel notification latency and SLA trend widgets."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

from PySide6.QtCore import Property, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFontMetrics, QPainter, QPainterPath, QPalette, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

_CHANNEL_LABELS = {
    "wxwork": "企业微信",
    "dingtalk": "钉钉",
    "smtp": "邮件",
}


def _non_negative_number(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number >= 0.0 else None


@dataclass(frozen=True, slots=True)
class RuntimeGuardDeliveryTrendPoint:
    completed_at: str
    channel: str
    latency_ms: float
    sla_ms: float
    succeeded: bool
    status: str

    @property
    def sla_breached(self) -> bool:
        return self.latency_ms > self.sla_ms


def build_runtime_guard_delivery_trend_points(
    records: Iterable[object],
    *,
    channel: str = "",
    limit: int | None = None,
) -> list[RuntimeGuardDeliveryTrendPoint]:
    """Normalize persisted real channel timings into chronological chart points."""
    selected_channel = str(channel or "").strip().lower()
    points: list[RuntimeGuardDeliveryTrendPoint] = []
    for record in records:
        results = dict(getattr(record, "channel_results", {}) or {})
        latencies = dict(getattr(record, "channel_latency_ms", {}) or {})
        default_sla = _non_negative_number(getattr(record, "sla_ms", 0.0)) or 0.0
        for raw_channel, raw_latency in latencies.items():
            name = str(raw_channel or "").strip().lower()
            latency = _non_negative_number(raw_latency)
            if not name or latency is None or (selected_channel and name != selected_channel):
                continue
            points.append(
                RuntimeGuardDeliveryTrendPoint(
                    completed_at=str(getattr(record, "completed_at", "") or ""),
                    channel=name,
                    latency_ms=latency,
                    sla_ms=default_sla,
                    succeeded=results.get(name) is True,
                    status=str(getattr(record, "status", "") or ""),
                )
            )
    points.sort(key=lambda point: (point.completed_at, point.channel))
    normalized_limit = max(int(limit or 0), 0)
    return points[-normalized_limit:] if normalized_limit else points


def _qcolor_property(attribute_name: str) -> Property:
    def getter(widget):
        return getattr(widget, attribute_name)

    def setter(widget, color: QColor) -> None:
        setattr(widget, attribute_name, QColor(color))
        widget.update()

    return Property(QColor, getter, setter)


class RuntimeGuardDeliveryTrendCanvas(QWidget):
    """Per-channel latency chart with real result and SLA markers."""

    chartBackground = _qcolor_property("_chart_background")
    gridLine = _qcolor_property("_grid_line")
    axisText = _qcolor_property("_axis_text")
    wxworkLine = _qcolor_property("_wxwork_line")
    dingtalkLine = _qcolor_property("_dingtalk_line")
    smtpLine = _qcolor_property("_smtp_line")
    successMarker = _qcolor_property("_success_marker")
    failureMarker = _qcolor_property("_failure_marker")
    slaLine = _qcolor_property("_sla_line")

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("RuntimeGuardDeliveryTrendCanvas")
        self.setMinimumSize(280, 150)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._points: list[RuntimeGuardDeliveryTrendPoint] = []
        self._chart_background = QColor()
        self._grid_line = QColor()
        self._axis_text = QColor()
        self._wxwork_line = QColor()
        self._dingtalk_line = QColor()
        self._smtp_line = QColor()
        self._success_marker = QColor()
        self._failure_marker = QColor()
        self._sla_line = QColor()

    @property
    def points(self) -> tuple[RuntimeGuardDeliveryTrendPoint, ...]:
        return tuple(self._points)

    def set_points(self, points: Iterable[RuntimeGuardDeliveryTrendPoint]) -> None:
        self._points = list(points)
        self.update()

    def _color(self, value: QColor, fallback_role: QPalette.ColorRole) -> QColor:
        return QColor(value) if value.isValid() else self.palette().color(fallback_role)

    @staticmethod
    def _format_latency(value: float) -> str:
        return f"{value / 1000.0:.1f}s" if value >= 1000.0 else f"{value:.0f}ms"

    @staticmethod
    def _sample_label(value: str) -> str:
        text = str(value or "").strip()
        return text.rsplit(" ", 1)[-1] if " " in text else text[-8:]

    @staticmethod
    def _point_x(index: int, count: int, plot_rect: QRectF) -> float:
        if count <= 1:
            return plot_rect.center().x()
        return plot_rect.left() + index / (count - 1) * plot_rect.width()

    @staticmethod
    def _point_y(value: float, ceiling: float, plot_rect: QRectF) -> float:
        normalized = min(max(value / max(ceiling, 1.0), 0.0), 1.0)
        return plot_rect.bottom() - normalized * plot_rect.height()

    def _draw_channel(
        self,
        painter: QPainter,
        plot_rect: QRectF,
        ceiling: float,
        channel: str,
        color: QColor,
        success: QColor,
        failure: QColor,
    ) -> None:
        indexed = [
            (index, point)
            for index, point in enumerate(self._points)
            if point.channel == channel
        ]
        path = QPainterPath()
        for position, (index, point) in enumerate(indexed):
            location = QPointF(
                self._point_x(index, len(self._points), plot_rect),
                self._point_y(point.latency_ms, ceiling, plot_rect),
            )
            path.lineTo(location) if position else path.moveTo(location)
        pen = QPen(color)
        pen.setWidthF(2.0)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)
        for index, point in indexed:
            location = QPointF(
                self._point_x(index, len(self._points), plot_rect),
                self._point_y(point.latency_ms, ceiling, plot_rect),
            )
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(success if point.succeeded else failure)
            painter.drawEllipse(location, 3.5, 3.5)

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        background = self._color(self._chart_background, QPalette.ColorRole.Base)
        grid = self._color(self._grid_line, QPalette.ColorRole.Midlight)
        text = self._color(self._axis_text, QPalette.ColorRole.PlaceholderText)
        success = self._color(self._success_marker, QPalette.ColorRole.Highlight)
        failure = self._color(self._failure_marker, QPalette.ColorRole.BrightText)
        sla_color = self._color(self._sla_line, QPalette.ColorRole.LinkVisited)
        channel_colors = {
            "wxwork": self._color(self._wxwork_line, QPalette.ColorRole.Highlight),
            "dingtalk": self._color(self._dingtalk_line, QPalette.ColorRole.Link),
            "smtp": self._color(self._smtp_line, QPalette.ColorRole.LinkVisited),
        }
        painter.fillRect(self.rect(), background)
        plot_rect = QRectF(
            54.0,
            12.0,
            max(float(self.width()) - 68.0, 1.0),
            max(float(self.height()) - 42.0, 1.0),
        )
        if not self._points:
            painter.setPen(text)
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "暂无真实通道耗时数据",
            )
            painter.end()
            return

        maximum = max(
            [point.latency_ms for point in self._points]
            + [point.sla_ms for point in self._points]
            + [1.0]
        )
        ceiling = maximum * 1.12
        metrics = QFontMetrics(painter.font())
        grid_pen = QPen(grid)
        for value in (0.0, ceiling / 2.0, ceiling):
            y = self._point_y(value, ceiling, plot_rect)
            painter.setPen(grid_pen)
            painter.drawLine(QPointF(plot_rect.left(), y), QPointF(plot_rect.right(), y))
            painter.setPen(text)
            painter.drawText(
                QRectF(2.0, y - metrics.height() / 2, 46.0, metrics.height()),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                self._format_latency(value),
            )

        sla_path = QPainterPath()
        for index, point in enumerate(self._points):
            location = QPointF(
                self._point_x(index, len(self._points), plot_rect),
                self._point_y(point.sla_ms, ceiling, plot_rect),
            )
            sla_path.lineTo(location) if index else sla_path.moveTo(location)
        sla_pen = QPen(sla_color)
        sla_pen.setStyle(Qt.PenStyle.DashLine)
        sla_pen.setWidthF(1.2)
        painter.setPen(sla_pen)
        painter.drawPath(sla_path)

        channels = tuple(dict.fromkeys(point.channel for point in self._points))
        for channel in channels:
            self._draw_channel(
                painter,
                plot_rect,
                ceiling,
                channel,
                channel_colors.get(channel, text),
                success,
                failure,
            )

        painter.setPen(text)
        label_top = plot_rect.bottom() + 8.0
        painter.drawText(
            QRectF(plot_rect.left(), label_top, plot_rect.width() / 2, metrics.height()),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            self._sample_label(self._points[0].completed_at),
        )
        painter.drawText(
            QRectF(plot_rect.center().x(), label_top, plot_rect.width() / 2, metrics.height()),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            self._sample_label(self._points[-1].completed_at),
        )
        painter.end()


class RuntimeGuardDeliveryTrendPanel(QWidget):
    """Channel selector, delivery statistics, and measured latency chart."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("RuntimeGuardDeliveryTrendPanel")
        self._records: list[object] = []
        self._limit: int | None = None
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        header = QHBoxLayout()
        header.setSpacing(8)
        self._channel_combo = QComboBox(self)
        self._channel_combo.setObjectName("RuntimeGuardDeliveryChannel")
        self._channel_combo.setMaximumWidth(128)
        self._channel_combo.setToolTip("筛选通知通道")
        self._channel_combo.currentIndexChanged.connect(self._apply_filter)
        header.addWidget(self._channel_combo)
        self._summary_label = QLabel("暂无真实通道耗时")
        self._summary_label.setObjectName("RuntimeDeliveryTrendSummary")
        self._summary_label.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Preferred,
        )
        header.addWidget(self._summary_label, 1)
        header.addLayout(self._legend("RuntimeDeliveryLegendSuccess", "成功"))
        header.addLayout(self._legend("RuntimeDeliveryLegendFailure", "失败"))
        header.addLayout(self._legend("RuntimeDeliveryLegendSla", "SLA"))
        root.addLayout(header)

        self._canvas = RuntimeGuardDeliveryTrendCanvas(self)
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
    def points(self) -> tuple[RuntimeGuardDeliveryTrendPoint, ...]:
        return self._canvas.points

    def set_deliveries(
        self,
        records: Iterable[object],
        *,
        limit: int | None = None,
    ) -> None:
        self._records = list(records)
        self._limit = limit
        selected = str(self._channel_combo.currentData() or "")
        all_points = build_runtime_guard_delivery_trend_points(self._records)
        channels = tuple(sorted({point.channel for point in all_points}))
        self._channel_combo.blockSignals(True)
        self._channel_combo.clear()
        self._channel_combo.addItem("全部通道", userData="")
        for channel in channels:
            self._channel_combo.addItem(_CHANNEL_LABELS.get(channel, channel), userData=channel)
        index = self._channel_combo.findData(selected)
        self._channel_combo.setCurrentIndex(max(index, 0))
        self._channel_combo.blockSignals(False)
        self._apply_filter()

    def _apply_filter(self, _index: int = -1) -> None:
        selected = str(self._channel_combo.currentData() or "")
        points = build_runtime_guard_delivery_trend_points(
            self._records,
            channel=selected,
            limit=self._limit,
        )
        self._canvas.set_points(points)
        if not points:
            self._summary_label.setText("暂无真实通道耗时")
            self._summary_label.setToolTip("")
            return
        latencies = sorted(point.latency_ms for point in points)
        p95_index = max(math.ceil(len(latencies) * 0.95) - 1, 0)
        failures = sum(not point.succeeded for point in points)
        breaches = sum(point.sla_breached for point in points)
        summary = (
            f"最近 {len(points)} 次 · 平均 {sum(latencies) / len(latencies):.1f} ms · "
            f"P95 {latencies[p95_index]:.1f} ms · 超时 {breaches} · 失败 {failures}"
        )
        self._summary_label.setText(summary)
        self._summary_label.setToolTip(summary)


__all__ = [
    "RuntimeGuardDeliveryTrendCanvas",
    "RuntimeGuardDeliveryTrendPanel",
    "RuntimeGuardDeliveryTrendPoint",
    "build_runtime_guard_delivery_trend_points",
]
