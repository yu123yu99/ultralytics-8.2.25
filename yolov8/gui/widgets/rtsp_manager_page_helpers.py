#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RTSPManagerPage 的辅助控件。"""
from __future__ import annotations

import cv2
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
)

_BG_PRIMARY = "#0A0E1A"
_BG_SURFACE = "#131B2E"
_BORDER = "#1A2035"
_CYAN = "#00E5FF"
_TEXT_PRIMARY = "#E2E8F0"
_TEXT_MUTED = "#6B7280"
_TEXT_DIM = "#374151"
_SUCCESS = "#10B981"
_WARN = "#F59E0B"
_ERROR = "#EF4444"
_INDIGO = "#6366F1"


def _button_style(color: str) -> str:
    return f"""
        QPushButton {{
            background: {color}22;
            border: 1px solid {color}55;
            border-radius: 6px;
            color: {color};
            font-size: 11px; font-weight: 600;
            padding: 3px 10px;
        }}
        QPushButton:hover {{
            background: {color}33;
            border: 1px solid {color};
        }}
    """


class _AddChannelDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("添加流通道")
        self.setMinimumWidth(430)
        self.setStyleSheet(
            f"""
            QDialog {{ background: {_BG_SURFACE}; color: {_TEXT_PRIMARY}; }}
            QLabel {{ color: {_TEXT_MUTED}; font-size: 11px; }}
            QLineEdit, QDoubleSpinBox {{
                background: {_BG_PRIMARY};
                border: 1px solid {_BORDER};
                border-radius: 5px;
                color: {_TEXT_PRIMARY};
                font-size: 12px;
                padding: 3px 6px;
            }}
        """
        )
        layout = QVBoxLayout(self)
        form = QFormLayout()

        self._id_edit = QLineEdit()
        self._id_edit.setPlaceholderText("cam0")
        self._label_edit = QLineEdit()
        self._label_edit.setPlaceholderText("工厂大门摄像头")
        self._src_edit = QLineEdit()
        self._src_edit.setPlaceholderText(
            "0 / rtsp://admin:pass@192.168.1.100/stream / 文件路径"
        )
        self._fps_spin = QDoubleSpinBox()
        self._fps_spin.setRange(1, 60)
        self._fps_spin.setValue(15)
        self._gpu_cb = QCheckBox("可用时启用 GPU 解码")

        form.addRow("通道 ID:", self._id_edit)
        form.addRow("名称:", self._label_edit)
        form.addRow("来源:", self._src_edit)
        form.addRow("FPS 限制:", self._fps_spin)
        form.addRow("", self._gpu_cb)
        layout.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("确定")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def get_params(self) -> dict:
        return {
            "channel_id": self._id_edit.text().strip() or "ch_new",
            "source": self._src_edit.text().strip() or "0",
            "label": self._label_edit.text().strip(),
            "fps_target": self._fps_spin.value(),
            "gpu_decode": self._gpu_cb.isChecked(),
        }


class _StreamView(QFrame):
    """用于预览单路视频流画面的画布。"""

    def __init__(self, channel_id: str, label: str = "", parent=None):
        super().__init__(parent)
        self.channel_id = channel_id
        self.setObjectName("StreamView")
        self.setMinimumSize(240, 160)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet(
            f"""
            QFrame#StreamView {{
                background: {_BG_PRIMARY};
                border: 1px solid {_BORDER};
                border-radius: 8px;
            }}
        """
        )
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self._canvas = QLabel()
        self._canvas.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._canvas.setStyleSheet(
            f"color: {_TEXT_DIM}; font-size: 11px; background: transparent;"
        )
        self._canvas.setText(f"{label or channel_id}\n等待视频...")
        root.addWidget(self._canvas, 1)

        self._status_bar = QLabel(f" {label or channel_id} - 离线")
        self._status_bar.setFixedHeight(20)
        self._status_bar.setStyleSheet(
            f"background: {_BG_SURFACE}; color: {_TEXT_MUTED}; "
            f"font-size: 10px; border-top: 1px solid {_BORDER}; padding: 0 6px;"
        )
        root.addWidget(self._status_bar)

    def update_frame(self, frame, fps: float = 0) -> None:
        if frame is None:
            return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape
        image = QImage(rgb.data, width, height, channels * width, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(image)
        scaled = pixmap.scaled(
            self._canvas.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._canvas.setPixmap(scaled)
        self._status_bar.setText(f" {self.channel_id}  {fps:.1f} FPS")
        self._status_bar.setStyleSheet(
            f"background: {_BG_SURFACE}; color: {_SUCCESS}; "
            f"font-size: 10px; border-top: 1px solid {_BORDER}; padding: 0 6px;"
        )

    def set_reconnecting(self, attempt: int, wait_sec: float) -> None:
        self._canvas.setPixmap(QPixmap())
        self._canvas.setText(
            f"{self.channel_id}\n正在重连 ({attempt})\n下次尝试: {wait_sec:.0f}s"
        )
        self._canvas.setStyleSheet(
            f"color: {_WARN}; font-size: 11px; background: transparent;"
        )
        self._status_bar.setText(f" {self.channel_id}  重连中 ({wait_sec:.0f}s)")
        self._status_bar.setStyleSheet(
            f"background: {_BG_SURFACE}; color: {_WARN}; "
            f"font-size: 10px; border-top: 1px solid {_BORDER}; padding: 0 6px;"
        )

    def set_offline(self) -> None:
        self._canvas.setText(f"{self.channel_id}\n离线")
        self._canvas.setPixmap(QPixmap())
        self._canvas.setStyleSheet(
            f"color: {_TEXT_DIM}; font-size: 11px; background: transparent;"
        )
        self._status_bar.setText(f" {self.channel_id}  离线")
        self._status_bar.setStyleSheet(
            f"background: {_BG_SURFACE}; color: {_ERROR}; "
            f"font-size: 10px; border-top: 1px solid {_BORDER}; padding: 0 6px;"
        )


__all__ = ["_AddChannelDialog", "_StreamView", "_button_style"]
