#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ManualAnnotationTab 的辅助控件。"""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QBrush, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QLabel


class AnnotationCanvas(QLabel):
    """轻量框标注画布控件。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.setMouseTracking(True)

        self.img_pixmap = None
        self.boxes = []  # (class_id, class_name, QRectF)
        self.drawing = False
        self.start_pt = None
        self.current_rect = None

        self.current_class_id = 0
        self.current_class_name = "目标"

        self.colors = [
            QColor(255, 56, 56),
            QColor(255, 157, 151),
            QColor(255, 112, 31),
            QColor(255, 178, 29),
            QColor(207, 210, 49),
            QColor(72, 249, 10),
            QColor(146, 204, 23),
            QColor(61, 219, 134),
            QColor(26, 147, 52),
            QColor(0, 212, 187),
            QColor(44, 153, 168),
            QColor(0, 194, 255),
            QColor(52, 69, 147),
            QColor(100, 115, 255),
            QColor(0, 24, 236),
            QColor(132, 56, 255),
            QColor(82, 0, 133),
            QColor(203, 56, 255),
            QColor(255, 149, 200),
            QColor(255, 55, 199),
        ]

    def load_image(self, path: str):
        self.img_pixmap = QPixmap(path)
        self.setPixmap(self.img_pixmap)
        self.resize(self.img_pixmap.width(), self.img_pixmap.height())
        self.boxes = []
        self.current_rect = None
        self.update()

    def get_color(self, class_id: int) -> QColor:
        return self.colors[class_id % len(self.colors)]

    def mousePressEvent(self, event):
        if not self.img_pixmap:
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self.drawing = True
            pos = event.position()
            x = max(0, min(pos.x(), self.img_pixmap.width()))
            y = max(0, min(pos.y(), self.img_pixmap.height()))
            self.start_pt = QPointF(x, y)
            self.current_rect = QRectF(self.start_pt, self.start_pt)
        elif event.button() == Qt.MouseButton.RightButton:
            pos = event.position()
            for idx in reversed(range(len(self.boxes))):
                if self.boxes[idx][2].contains(pos):
                    self.boxes.pop(idx)
                    self.update()
                    break

    def mouseMoveEvent(self, event):
        if self.drawing and self.img_pixmap:
            pos = event.position()
            x = max(0, min(pos.x(), self.img_pixmap.width()))
            y = max(0, min(pos.y(), self.img_pixmap.height()))
            self.current_rect = QRectF(self.start_pt, QPointF(x, y)).normalized()
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.drawing:
            self.drawing = False
            if (
                self.current_rect
                and self.current_rect.width() > 5
                and self.current_rect.height() > 5
            ):
                self.boxes.append(
                    (self.current_class_id, self.current_class_name, self.current_rect)
                )
            self.current_rect = None
            self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self.img_pixmap:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        for class_id, class_name, rect in self.boxes:
            color = self.get_color(class_id)
            painter.setPen(QPen(color, 2))
            painter.drawRect(rect)

            bg_color = QColor(color)
            bg_color.setAlpha(180)
            painter.setBrush(QBrush(bg_color))
            painter.setPen(Qt.PenStyle.NoPen)

            font_metrics = painter.fontMetrics()
            text_width = font_metrics.horizontalAdvance(class_name) + 4
            text_height = font_metrics.height() + 2

            label_y = max(0.0, rect.y() - text_height)
            label_rect = QRectF(rect.x(), label_y, text_width, text_height)
            painter.drawRect(label_rect)

            painter.setPen(QPen(Qt.GlobalColor.white))
            painter.drawText(label_rect, Qt.AlignmentFlag.AlignCenter, class_name)

        if self.drawing and self.current_rect:
            color = self.get_color(self.current_class_id)
            painter.setPen(QPen(color, 2, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(self.current_rect)


__all__ = ["AnnotationCanvas"]
