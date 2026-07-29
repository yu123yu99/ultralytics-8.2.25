#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Helper widgets/worker extracted from FlywheelPage."""
from __future__ import annotations

from threading import Event
from typing import ClassVar

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPalette, QPen
from PySide6.QtWidgets import QFrame, QLabel, QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget


class _FlowDiagram(QWidget):
    """绘制飞轮四步骤流程图。"""

    STEPS: ClassVar[list[tuple[str, str]]] = [
        ("挖掘难样本", "ActiveSampler", "#00E5FF"),
        ("智能伪标注", "PseudoLabeler + VLM", "#10B981"),
        ("质量门验证", "DatasetPurityValidator", "#F59E0B"),
        ("触发重训", "TrainingScheduler", "#8B5CF6"),
    ]

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._active_step = -1
        self.setMinimumHeight(110)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_active_step(self, step: int) -> None:
        self._active_step = step
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        width, height = self.width(), self.height()
        step_width = width / len(self.STEPS)
        palette = self.palette()
        text_color = palette.color(QPalette.ColorRole.Text)
        muted_color = palette.color(QPalette.ColorRole.PlaceholderText)
        line_neutral = palette.color(QPalette.ColorRole.Mid)

        for index, (title, subtitle, color) in enumerate(self.STEPS):
            center_x = step_width * index + step_width / 2
            center_y = height / 2
            radius = 28

            is_active = index == self._active_step
            is_done = index < self._active_step
            node_color = QColor(color)
            alpha = 255 if (is_active or is_done) else 80

            if index > 0:
                prev_x = step_width * (index - 1) + step_width / 2
                line_color = QColor(color) if is_done else line_neutral
                painter.setPen(QPen(line_color, 2, Qt.PenStyle.DotLine))
                painter.drawLine(
                    int(prev_x + radius),
                    int(center_y),
                    int(center_x - radius),
                    int(center_y),
                )

            if is_active:
                glow = QColor(node_color)
                glow.setAlpha(40)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QBrush(glow))
                painter.drawEllipse(
                    int(center_x - radius - 6),
                    int(center_y - radius - 6),
                    (radius + 6) * 2,
                    (radius + 6) * 2,
                )

            node_color.setAlpha(alpha)
            bg_color = QColor(color)
            bg_color.setAlpha(40 if is_active else 20)
            painter.setPen(QPen(node_color, 2))
            painter.setBrush(QBrush(bg_color))
            painter.drawEllipse(
                int(center_x - radius),
                int(center_y - radius),
                radius * 2,
                radius * 2,
            )

            num_color = QColor(color)
            num_color.setAlpha(alpha)
            painter.setPen(num_color)
            painter.setFont(QFont("Arial", 13, QFont.Weight.Bold))
            painter.drawText(
                int(center_x - radius),
                int(center_y - radius),
                radius * 2,
                radius * 2,
                Qt.AlignmentFlag.AlignCenter,
                "✓" if is_done else str(index + 1),
            )

            painter.setPen(text_color if (is_active or is_done) else muted_color)
            painter.setFont(
                QFont(
                    "Arial",
                    10,
                    QFont.Weight.Bold if is_active else QFont.Weight.Normal,
                )
            )
            painter.drawText(
                int(center_x - step_width / 2 + 4),
                int(center_y + radius + 4),
                int(step_width - 8),
                16,
                Qt.AlignmentFlag.AlignHCenter,
                title,
            )

            painter.setPen(text_color if is_active else muted_color)
            painter.setFont(QFont("Arial", 8))
            painter.drawText(
                int(center_x - step_width / 2 + 4),
                int(center_y + radius + 20),
                int(step_width - 8),
                14,
                Qt.AlignmentFlag.AlignHCenter,
                subtitle,
            )

        painter.end()


class _StatCard(QFrame):
    """小型数字统计卡。"""

    def __init__(
        self,
        title: str,
        value: str = "—",
        unit: str = "",
        tone: str = "primary",
    ) -> None:
        super().__init__()
        self.setObjectName("AIStatCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(4)

        title_lbl = QLabel(title)
        title_lbl.setObjectName("AISecondaryText")
        layout.addWidget(title_lbl)

        value_row = QHBoxLayout()
        self._val_lbl = QLabel(value)
        self._val_lbl.setObjectName("AIMetricValue")
        self._val_lbl.setProperty("tone", tone)
        value_row.addWidget(self._val_lbl)
        if unit:
            unit_lbl = QLabel(unit)
            unit_lbl.setObjectName("AISecondaryText")
            value_row.addWidget(unit_lbl)
        value_row.addStretch()
        layout.addLayout(value_row)

    def set_value(self, value: str) -> None:
        self._val_lbl.setText(value)


class _FlywheelWorker(QObject):
    _STEP_MESSAGES: ClassVar[tuple[str, ...]] = (
        "主动采样难样本...",
        "伪标注 + VLM 二次验证...",
        "质量门校验并入库...",
        "判断是否触发重训...",
    )

    step_changed = Signal(int)
    log_message = Signal(str)
    completed = Signal(dict)
    cancelled = Signal()
    error_occurred = Signal(str)
    finished = Signal()

    def __init__(self, candidate_dir: str, output_dir: str, strategy: str, cfg) -> None:
        super().__init__()
        self._candidate = candidate_dir
        self._output = output_dir
        self._strategy = strategy
        self._cfg = cfg
        self._stop_event = Event()

    def request_stop(self) -> None:
        self._stop_event.set()

    def _emit_step(self, step: int) -> None:
        self.step_changed.emit(step)
        self.log_message.emit(
            f"[步骤 {step + 1}] {self._STEP_MESSAGES[step]}"
        )

    def run(self) -> None:
        try:
            from yolov8.data.data_flywheel import (
                DataFlywheel,
                FlywheelCancelledError,
            )

            flywheel = DataFlywheel(cfg=self._cfg)
            report = flywheel.run_cycle(
                candidate_images_dir=self._candidate,
                output_dataset_dir=self._output,
                strategy=self._strategy,
                should_cancel=self._stop_event.is_set,
                on_step=self._emit_step,
            )
            if self._stop_event.is_set():
                raise FlywheelCancelledError("数据飞轮已取消")
            self.completed.emit(report.to_dict())
        except FlywheelCancelledError:
            self.cancelled.emit()
        except Exception as exc:
            self.error_occurred.emit(str(exc))
        finally:
            self.finished.emit()


__all__ = ["_FlowDiagram", "_FlywheelWorker", "_StatCard"]
