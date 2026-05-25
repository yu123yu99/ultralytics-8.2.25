#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MapFusionPage 的辅助控件。"""
from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QBrush, QFont, QPainter, QPen, QPixmap, QRadialGradient
from PySide6.QtWidgets import QLabel, QSizePolicy

_BG_PRIMARY = "#0A0E1A"
_BG_CARD = "#0F1629"
_BORDER = "#1A2035"
_CYAN = "#00E5FF"
_TEXT_PRIMARY = "#E2E8F0"
_TEXT_MUTED = "#6B7280"
_SUCCESS = "#10B981"
_WARN = "#F59E0B"
_ERROR = "#EF4444"

_CAM_COLORS = [
    "#00E5FF",
    "#10B981",
    "#F59E0B",
    "#EF4444",
    "#8B5CF6",
    "#EC4899",
    "#14B8A6",
    "#F97316",
]

_CLS_COLORS = {
    "person": "#EF4444",
    "car": "#F59E0B",
    "truck": "#F97316",
    "bicycle": "#10B981",
    "default": "#8B5CF6",
}


class _MapCanvas(QLabel):
    """支持背景图导入、摄像头布点和目标渲染的地图画布。"""

    camera_placed = Signal(float, float)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(400, 300)
        self.setStyleSheet(f"background: {_BG_PRIMARY}; border-radius:8px;")
        self.setCursor(Qt.CursorShape.CrossCursor)

        self._bg_pixmap: Optional[QPixmap] = None
        self._cameras: list = []
        self._targets: list = []
        self._place_mode = False

    def load_map(self, path: str) -> bool:
        pixmap = QPixmap(path)
        if pixmap.isNull():
            return False
        self._bg_pixmap = pixmap
        self.update()
        return True

    def set_cameras(self, cameras: list) -> None:
        self._cameras = cameras
        self.update()

    def set_targets(self, targets: list) -> None:
        self._targets = targets
        self.update()

    def set_place_mode(self, enabled: bool) -> None:
        self._place_mode = enabled
        self.setCursor(
            Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor
        )

    def mousePressEvent(self, event) -> None:
        if not self._place_mode:
            return
        nx, ny = self._norm_pos(event.position())
        if nx is not None:
            self.camera_placed.emit(nx, ny)

    def _norm_pos(self, pos: QPointF):
        if not self._bg_pixmap:
            return None, None
        canvas_width, canvas_height = self.width(), self.height()
        pixmap = self._bg_pixmap.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        offset_x = (canvas_width - pixmap.width()) // 2
        offset_y = (canvas_height - pixmap.height()) // 2
        nx = (pos.x() - offset_x) / pixmap.width()
        ny = (pos.y() - offset_y) / pixmap.height()
        if 0 <= nx <= 1 and 0 <= ny <= 1:
            return nx, ny
        return None, None

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        canvas_width, canvas_height = self.width(), self.height()

        if self._bg_pixmap and not self._bg_pixmap.isNull():
            pixmap = self._bg_pixmap.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            offset_x = (canvas_width - pixmap.width()) // 2
            offset_y = (canvas_height - pixmap.height()) // 2
            painter.drawPixmap(offset_x, offset_y, pixmap)
            draw_width, draw_height = pixmap.width(), pixmap.height()
        else:
            painter.fillRect(0, 0, canvas_width, canvas_height, QColor(_BG_PRIMARY))
            painter.setPen(QColor(_TEXT_MUTED))
            painter.setFont(QFont("Arial", 12))
            painter.drawText(
                QRectF(0, 0, canvas_width, canvas_height),
                Qt.AlignmentFlag.AlignCenter,
                "请先导入楼层地图图片，\n再启用布点模式添加摄像头。",
            )
            painter.end()
            return

        for camera in self._cameras:
            px = int(offset_x + camera.map_x * draw_width)
            py = int(offset_y + camera.map_y * draw_height)
            color = QColor(_CAM_COLORS[camera.cam_id % len(_CAM_COLORS)])
            radius = int(camera.range_radius * min(draw_width, draw_height))

            pen = QPen(color, 1)
            pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(pen)
            brush_color = QColor(color)
            brush_color.setAlpha(25)
            painter.setBrush(QBrush(brush_color))
            start_angle = int((90 - camera.heading - camera.fov_h / 2) * 16)
            span_angle = int(camera.fov_h * 16)
            painter.drawPie(px - radius, py - radius, radius * 2, radius * 2, start_angle, span_angle)

            painter.setBrush(QBrush(color))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(px - 7, py - 7, 14, 14)

            painter.setPen(QColor(255, 255, 255))
            painter.setFont(QFont("Arial", 7, QFont.Weight.Bold))
            label = f"C{camera.cam_id}" + (f"\n{camera.label[:4]}" if camera.label else "")
            painter.drawText(px + 10, py - 4, label)

        for target in self._targets:
            px = int(offset_x + target.map_x * draw_width)
            py = int(offset_y + target.map_y * draw_height)
            cls_color = QColor(_CLS_COLORS.get(target.class_name, _CLS_COLORS["default"]))

            gradient = QRadialGradient(px, py, 12)
            fade = QColor(cls_color)
            fade.setAlpha(120)
            gradient.setColorAt(0, fade)
            fade_outer = QColor(cls_color)
            fade_outer.setAlpha(0)
            gradient.setColorAt(1, fade_outer)
            painter.setBrush(QBrush(gradient))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(px - 12, py - 12, 24, 24)

            painter.setBrush(QBrush(cls_color))
            painter.drawEllipse(px - 4, py - 4, 8, 8)

            painter.setPen(cls_color)
            painter.setFont(QFont("Arial", 7))
            painter.drawText(px + 6, py - 2, target.class_name[:8])

        painter.end()


__all__ = [
    "_BG_CARD",
    "_BG_PRIMARY",
    "_BORDER",
    "_CAM_COLORS",
    "_CLS_COLORS",
    "_CYAN",
    "_ERROR",
    "_MapCanvas",
    "_SUCCESS",
    "_TEXT_MUTED",
    "_TEXT_PRIMARY",
    "_WARN",
]
