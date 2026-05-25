#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Helper widgets/worker extracted from FlywheelPage."""
from __future__ import annotations

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QFrame, QLabel, QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget

_BG_SURFACE = "#131B2E"
_BORDER = "#1A2035"
_TEXT_PRIMARY = "#E2E8F0"
_TEXT_MUTED = "#6B7280"
_TEXT_DIM = "#374151"
_CYAN = "#00E5FF"


class _FlowDiagram(QWidget):
    """绘制飞轮四步骤流程图。"""

    STEPS = [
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
                line_color = QColor(color) if is_done else QColor(_BORDER)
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

            painter.setPen(QColor(_TEXT_PRIMARY if (is_active or is_done) else _TEXT_DIM))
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

            painter.setPen(QColor(_TEXT_MUTED if is_active else _TEXT_DIM))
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

    def __init__(self, title: str, value: str = "—", unit: str = "", color: str = _CYAN) -> None:
        super().__init__()
        self.setObjectName("StatCard")
        self.setStyleSheet(
            f"""
            QFrame#StatCard {{
                background: {_BG_SURFACE};
                border: 1px solid {_BORDER};
                border-radius: 10px;
            }}
        """
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(4)

        title_lbl = QLabel(title)
        title_lbl.setStyleSheet(f"color: {_TEXT_MUTED}; font-size: 10px; font-weight: bold;")
        layout.addWidget(title_lbl)

        value_row = QHBoxLayout()
        self._val_lbl = QLabel(value)
        self._val_lbl.setStyleSheet(f"color: {color}; font-size: 24px; font-weight: 700;")
        value_row.addWidget(self._val_lbl)
        if unit:
            unit_lbl = QLabel(unit)
            unit_lbl.setStyleSheet(f"color: {_TEXT_MUTED}; font-size: 11px; padding-top: 8px;")
            value_row.addWidget(unit_lbl)
        value_row.addStretch()
        layout.addLayout(value_row)

    def set_value(self, value: str) -> None:
        self._val_lbl.setText(value)


class _FlywheelWorker(QObject):
    step_changed = Signal(int)
    log_message = Signal(str)
    completed = Signal(dict)
    error_occurred = Signal(str)
    finished = Signal()

    def __init__(self, candidate_dir: str, output_dir: str, strategy: str, cfg) -> None:
        super().__init__()
        self._candidate = candidate_dir
        self._output = output_dir
        self._strategy = strategy
        self._cfg = cfg

    def run(self) -> None:
        try:
            from yolov8.data.data_flywheel import DataFlywheel

            flywheel = DataFlywheel(cfg=self._cfg)
            original_mine = flywheel._step1_mine
            original_label = flywheel._step2_label_and_verify
            original_validate = flywheel._step3_validate_and_commit
            original_finetune = flywheel._step4_trigger_finetune

            def wrap(fn, step, msg):
                def wrapper(*args, **kwargs):
                    self.step_changed.emit(step)
                    self.log_message.emit(f"[步骤 {step + 1}] {msg}")
                    return fn(*args, **kwargs)

                return wrapper

            flywheel._step1_mine = wrap(original_mine, 0, "主动采样难样本…")
            flywheel._step2_label_and_verify = wrap(
                original_label, 1, "伪标注 + VLM 二次验证…"
            )
            flywheel._step3_validate_and_commit = wrap(
                original_validate, 2, "质量门校验并入库…"
            )
            flywheel._step4_trigger_finetune = wrap(
                original_finetune, 3, "判断是否触发重训…"
            )

            report = flywheel.run_cycle(
                candidate_images_dir=self._candidate,
                output_dataset_dir=self._output,
                strategy=self._strategy,
            )
            self.completed.emit(report.to_dict())
        except Exception as exc:
            self.error_occurred.emit(str(exc))
        finally:
            self.finished.emit()


__all__ = ["_FlowDiagram", "_FlywheelWorker", "_StatCard"]
