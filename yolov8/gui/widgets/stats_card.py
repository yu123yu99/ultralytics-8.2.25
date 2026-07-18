#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实时统计指标卡 (StatsCard)

FPS 区域使用 QPainter 绘制的流式面积图（历史长度由配置控制），
目标数和类别分布保持原有进度条设计。
"""
from __future__ import annotations

from collections import deque

from PySide6.QtCore    import Property, Qt
from PySide6.QtGui     import (
    QPainter, QPen, QColor, QLinearGradient, QPolygonF, QBrush, QFont, QPalette
)
from PySide6.QtWidgets import (
    QFrame, QVBoxLayout, QHBoxLayout, QLabel,
    QProgressBar, QScrollArea, QWidget, QSizePolicy
)
from yolov8.gui.utils.font_manager import make_mono_font, make_ui_font
from yolov8.gui.widgets.gui_defaults import get_gui_int_default


def _qcolor_property(attribute_name: str) -> Property:
    def getter(widget):
        return getattr(widget, attribute_name)

    def setter(widget, color: QColor) -> None:
        setattr(widget, attribute_name, QColor(color))
        widget.update()

    return Property(QColor, getter, setter)


class _FpsAreaChart(QWidget):
    """
    FPS 实时流式面积图。
    用 QPainter 绘制配置长度的面积填充折线，左上角显示当前 FPS 数值。
    """

    chartBackground = _qcolor_property("_chart_background")
    chartLine = _qcolor_property("_chart_line")
    chartFill = _qcolor_property("_chart_fill")
    chartValueText = _qcolor_property("_chart_value_text")
    chartLabelText = _qcolor_property("_chart_label_text")

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("StatsFpsChart")
        self.setMinimumSize(80, 64)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(64)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._chart_background = QColor()
        self._chart_line = QColor()
        self._chart_fill = QColor()
        self._chart_value_text = QColor()
        self._chart_label_text = QColor()
        history_size = max(2, get_gui_int_default("stats_card.fps_history_size"))
        self._data: deque[float] = deque(maxlen=history_size)
        self._current: float = 0.0

    def push(self, fps: float) -> None:
        self._current = max(fps, 0.0)
        self._data.append(self._current)
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w, h = self.width(), self.height()
        top_pad  = 4
        bot_pad  = 18   # 底部留给 "FPS" 标签

        palette = self.palette()
        background = (
            self._chart_background
            if self._chart_background.isValid()
            else palette.color(QPalette.ColorRole.Window)
        )
        line_color = (
            self._chart_line
            if self._chart_line.isValid()
            else palette.color(QPalette.ColorRole.Highlight)
        )
        fill_color = QColor(self._chart_fill if self._chart_fill.isValid() else line_color)
        if not self._chart_fill.isValid():
            fill_color.setAlpha(90)
        value_color = (
            self._chart_value_text
            if self._chart_value_text.isValid()
            else palette.color(QPalette.ColorRole.Highlight)
        )
        label_color = (
            self._chart_label_text
            if self._chart_label_text.isValid()
            else palette.color(QPalette.ColorRole.PlaceholderText)
        )

        painter.fillRect(0, 0, w, h, background)

        data = list(self._data)
        chart_h = h - top_pad - bot_pad

        if len(data) >= 2:
            peak = max(data) or 1.0
            n    = len(data)

            def _pt(i: int, v: float):
                x = i / (n - 1) * w
                y = top_pad + (1 - v / peak) * chart_h
                return x, y

            pts = [_pt(i, v) for i, v in enumerate(data)]

            # 面积填充（渐变青绿 → 透明）
            poly = QPolygonF()
            from PySide6.QtCore import QPointF
            poly.append(QPointF(0, h - bot_pad))
            for x, y in pts:
                poly.append(QPointF(x, y))
            poly.append(QPointF(w, h - bot_pad))

            grad = QLinearGradient(0, top_pad, 0, h - bot_pad)
            grad.setColorAt(0, fill_color)
            transparent_fill = QColor(fill_color)
            transparent_fill.setAlpha(0)
            grad.setColorAt(1, transparent_fill)
            painter.setBrush(QBrush(grad))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawPolygon(poly)

            # 折线
            pen = QPen(line_color)
            pen.setWidthF(1.5)
            painter.setPen(pen)
            for i in range(len(pts) - 1):
                from PySide6.QtCore import QPointF as Pt
                painter.drawLine(
                    Pt(pts[i][0], pts[i][1]),
                    Pt(pts[i + 1][0], pts[i + 1][1])
                )

        # ── 当前 FPS 大数字
        font = make_mono_font(16, QFont.Weight.Bold)
        painter.setFont(font)
        painter.setPen(value_color)
        painter.drawText(4, top_pad + 18, f"{self._current:.1f}")

        # ── 小标签
        font2 = make_ui_font(8)
        painter.setFont(font2)
        painter.setPen(label_color)
        painter.drawText(4, h - 4, "FPS")

        painter.end()


class StatsCard(QFrame):
    """实时推理统计指标卡片（FPS 面积图 + 目标数 + 类别分布）。"""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self.setMinimumWidth(200)
        self._class_rows: dict[str, tuple[QWidget, QLabel, QProgressBar, QLabel]] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 12)
        root.setSpacing(8)

        # 卡片标题
        title = QLabel("推理统计")
        title.setObjectName("CardTitle")
        root.addWidget(title)

        # ── 大指标行（FPS 面积图 + 目标数）
        metrics_row = QHBoxLayout()
        metrics_row.setSpacing(12)

        # FPS 面积图
        fps_col = QVBoxLayout()
        fps_col.setSpacing(0)
        self._fps_chart = _FpsAreaChart()
        fps_col.addWidget(self._fps_chart)
        metrics_row.addLayout(fps_col, 3)

        # 目标数（保留数字大牌显示）
        self._cnt_box = self._make_metric("目标数", "0", "MetricValueGreen")
        metrics_row.addLayout(self._cnt_box, 2)

        root.addLayout(metrics_row)

        # 分隔线
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setObjectName("SeparatorLine")
        root.addWidget(sep)

        # 类别列表（可滚动）
        self._class_label = QLabel("类别分布")
        self._class_label.setObjectName("CardTitle")
        root.addWidget(self._class_label)

        scroll = QScrollArea()
        scroll.setObjectName("StatsScrollArea")
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self._class_container = QWidget()
        self._class_container.setObjectName("StatsClassContainer")
        self._class_layout = QVBoxLayout(self._class_container)
        self._class_layout.setContentsMargins(0, 0, 0, 0)
        self._class_layout.setSpacing(4)

        self._class_empty = QFrame()
        self._class_empty.setObjectName("StatsClassEmpty")
        empty_layout = QVBoxLayout(self._class_empty)
        empty_layout.setContentsMargins(10, 12, 10, 12)
        empty_layout.setSpacing(4)

        self._class_empty_title = QLabel("等待检测结果")
        self._class_empty_title.setObjectName("StatsClassEmptyTitle")
        self._class_empty_title.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._class_empty_hint = QLabel("开始推理后将在这里显示类别分布")
        self._class_empty_hint.setObjectName("StatsClassEmptyHint")
        self._class_empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._class_empty_hint.setWordWrap(True)

        empty_layout.addWidget(self._class_empty_title)
        empty_layout.addWidget(self._class_empty_hint)
        self._class_layout.addWidget(self._class_empty)
        self._class_layout.addStretch()

        scroll.setWidget(self._class_container)
        root.addWidget(scroll, 1)

    @staticmethod
    def _make_metric(label_text: str, value_text: str, value_style: str) -> QVBoxLayout:
        col = QVBoxLayout()
        col.setSpacing(2)
        val = QLabel(value_text)
        val.setObjectName(value_style)
        val.setAlignment(Qt.AlignmentFlag.AlignLeft)
        lbl = QLabel(label_text)
        lbl.setObjectName("MetricLabel")
        col.addWidget(val)
        col.addWidget(lbl)
        col._value_label = val  # type: ignore[attr-defined]
        return col

    # ------------------------------------------------------------------
    # 公有更新 API
    # ------------------------------------------------------------------

    def update_stats(self, stats: dict) -> None:
        """消费 VideoThread.stats_updated 信号发来的字典。"""
        fps   = stats.get("fps",   0.0)
        count = stats.get("count", 0)
        class_counts: dict[str, int] = stats.get("class_counts", {})

        self._fps_chart.push(fps)
        self._cnt_box._value_label.setText(str(count))  # type: ignore[attr-defined]

        self._sync_class_rows(class_counts, count)

    def _sync_class_rows(self, class_counts: dict[str, int], total: int) -> None:
        """增量同步类别行，避免频繁销毁/重建控件。"""
        for name in list(self._class_rows.keys()):
            if name not in class_counts:
                row_widget, _, _, _ = self._class_rows.pop(name)
                self._class_layout.removeWidget(row_widget)
                row_widget.hide()
                row_widget.deleteLater()

        self._class_empty.setVisible(not bool(class_counts))
        if not class_counts:
            return

        max_count = max(class_counts.values())

        for cls_name, cnt in class_counts.items():
            if cls_name not in self._class_rows:
                row_widget = QWidget()
                row_widget.setObjectName("StatsClassRowWidget")
                row_layout = QHBoxLayout(row_widget)
                row_layout.setContentsMargins(0, 0, 0, 0)
                row_layout.setSpacing(6)

                name_lbl = QLabel(cls_name)
                name_lbl.setObjectName("StatsClassRowName")
                name_lbl.setFixedWidth(80)

                bar = QProgressBar()
                bar.setObjectName("ProgressCyan")
                bar.setRange(0, 100)
                bar.setFixedHeight(6)
                bar.setTextVisible(False)

                cnt_lbl = QLabel(str(cnt))
                cnt_lbl.setObjectName("StatsClassRowCount")
                cnt_lbl.setFixedWidth(26)
                cnt_lbl.setAlignment(Qt.AlignmentFlag.AlignRight)

                row_layout.addWidget(name_lbl)
                row_layout.addWidget(bar, 1)
                row_layout.addWidget(cnt_lbl)

                self._class_layout.insertWidget(self._class_layout.count() - 1, row_widget)
                self._class_rows[cls_name] = (row_widget, name_lbl, bar, cnt_lbl)
            else:
                _, name_lbl, bar, cnt_lbl = self._class_rows[cls_name]

            pct = int(cnt / max_count * 100) if max_count > 0 else 0
            bar.setValue(pct)
            cnt_lbl.setText(str(cnt))
