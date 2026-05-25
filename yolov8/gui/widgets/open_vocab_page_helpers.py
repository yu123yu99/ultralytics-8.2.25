#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OpenVocabPage 的辅助对象与绘制工具。"""
from __future__ import annotations

from typing import Iterable, List

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QColor, QBrush, QFont, QFontMetrics, QPainter, QPen, QPixmap

_BG_PRIMARY = "#0A0E1A"
_BG_SURFACE = "#131B2E"
_BORDER = "#1A2035"
_CYAN = "#00E5FF"
_CYAN_DIM = "rgba(0,229,255,0.15)"
_TEXT_PRIMARY = "#E2E8F0"
_TEXT_MUTED = "#6B7280"
_TEXT_DIM = "#374151"
_SUCCESS = "#10B981"
_WARN = "#F59E0B"
_ERROR = "#EF4444"
_PURPLE = "#8B5CF6"

_BOX_COLORS = [
    QColor("#00E5FF"),
    QColor("#10B981"),
    QColor("#F59E0B"),
    QColor("#EF4444"),
    QColor("#8B5CF6"),
    QColor("#EC4899"),
    QColor("#14B8A6"),
    QColor("#F97316"),
]


class _DetectWorker(QObject):
    """在工作线程中执行开放词汇检测。"""

    result_ready = Signal(list, str)
    error_occurred = Signal(str)
    finished = Signal()

    def __init__(self, image_path: str, texts: List[str], conf: float, detector) -> None:
        super().__init__()
        self._image_path = image_path
        self._texts = texts
        self._conf = conf
        self._detector = detector

    def run(self) -> None:
        try:
            results = self._detector.detect(self._image_path, self._texts, self._conf)
            mode = self._detector.get_mode()
            self.result_ready.emit([result.to_dict() for result in results], mode)
        except Exception as exc:
            self.error_occurred.emit(str(exc))
        finally:
            self.finished.emit()


def describe_mode(mode: str) -> tuple[str, str]:
    mapping = {
        "yolo_world": ("YOLO-World", _SUCCESS),
        "filter": ("YOLOv8 过滤模式", _WARN),
        "vlm": ("VLM 语义模式", _PURPLE),
    }
    return mapping.get(mode, (mode, _TEXT_MUTED))


def format_detection_lines(detections: Iterable[dict]) -> str:
    lines = []
    for index, detection in enumerate(detections, start=1):
        bbox = detection.get("bbox_xyxy", [])
        bbox_text = (
            " ".join(f"{value:.0f}" for value in bbox)
            if bbox
            else "语义结果"
        )
        lines.append(
            f"[{index}] {detection.get('class_name', 'unknown')} "
            f"置信度={detection.get('conf', 0):.2%} 检测框=[{bbox_text}]"
        )
    return "\n".join(lines) if lines else "未检测到目标。"


def draw_detection_overlay(pixmap: QPixmap, detections: list[dict]) -> QPixmap:
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)

    font = QFont("Arial", 10, QFont.Weight.Bold)
    painter.setFont(font)
    metrics = QFontMetrics(font)

    for index, detection in enumerate(detections):
        bbox = detection.get("bbox_xyxy", [])
        if len(bbox) < 4:
            continue

        x1, y1, x2, y2 = [int(value) for value in bbox]
        color = _BOX_COLORS[index % len(_BOX_COLORS)]

        painter.setPen(QPen(color, 2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(x1, y1, x2 - x1, y2 - y1)

        label = f"{detection.get('class_name', 'unknown')} {detection.get('conf', 0):.0%}"
        label_width = metrics.horizontalAdvance(label) + 8
        label_height = metrics.height() + 4
        top = max(0, y1 - label_height)

        painter.setBrush(QBrush(color))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRect(x1, top, label_width, label_height)

        painter.setPen(QPen(QColor(_BG_PRIMARY), 1))
        painter.drawText(x1 + 4, top + label_height - 4, label)

    painter.end()
    return pixmap


__all__ = [
    "_BG_PRIMARY",
    "_BG_SURFACE",
    "_BORDER",
    "_CYAN",
    "_CYAN_DIM",
    "_DetectWorker",
    "_ERROR",
    "_PURPLE",
    "_SUCCESS",
    "_TEXT_DIM",
    "_TEXT_MUTED",
    "_TEXT_PRIMARY",
    "_WARN",
    "describe_mode",
    "draw_detection_overlay",
    "format_detection_lines",
]
