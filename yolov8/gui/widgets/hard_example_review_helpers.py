#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Helper classes extracted from HardExampleReviewPage."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import ClassVar, Optional

from PySide6.QtCore import Qt, Signal, QObject, QSize
from PySide6.QtGui import QColor, QPainter, QPen, QBrush, QFont, QPixmap
from PySide6.QtWidgets import QLabel, QSizePolicy

logger = logging.getLogger(__name__)

_CANVAS_BACKGROUND = "#0A0E1A"


class _ScanWorker(QObject):
    finished = Signal(list)  # List[HardSample]
    error = Signal(str)

    def __init__(self, scan_dir: str) -> None:
        super().__init__()
        self._dir = scan_dir

    def run(self) -> None:
        try:
            from yolov8.core.hard_example_reviewer import HardExampleReviewer

            reviewer = HardExampleReviewer(self._dir)
            self.finished.emit(reviewer.get_samples())
        except Exception as exc:
            self.error.emit(str(exc))


class _CommitWorker(QObject):
    finished = Signal(int, bool)  # (count, trained_ok)
    error = Signal(str)

    def __init__(
        self,
        reviewer,
        target_dir: str,
        trigger_train: bool,
        *,
        allowed_filenames: set[str] | None = None,
    ) -> None:
        super().__init__()
        self._reviewer = reviewer
        self._target_dir = target_dir
        self._trigger_train = trigger_train
        self._allowed_filenames = allowed_filenames

    def run(self) -> None:
        try:
            count = self._reviewer.commit_to_dataset(
                self._target_dir,
                allowed_filenames=self._allowed_filenames,
            )
            trained = False
            if self._trigger_train:
                trained = self._reviewer.trigger_incremental(self._target_dir)
            self.finished.emit(count, trained)
        except Exception as exc:
            self.error.emit(str(exc))


# ── 标注框叠加渲染控件 ────────────────────────────────────────────────────────


class _AnnotatedImageView(QLabel):
    """在 QLabel 基础上叠加绘制 YOLO 标注框，支持鼠标拖拽与缩放细粒度操作。"""

    # 类别颜色池
    _COLORS: ClassVar[list[str]] = [
        "#EF4444",
        "#10B981",
        "#F59E0B",
        "#6366F1",
        "#EC4899",
        "#14B8A6",
        "#F97316",
        "#8B5CF6",
    ]

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("AICanvas")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self._boxes = []
        self._class_names: dict = {}
        self._raw_px: Optional[QPixmap] = None

        # 拖拽相关状态
        self._dragging_box_idx = -1
        self._drag_mode = ""  # "center", "tl", "tr", "bl", "br"
        self._last_mouse_pos: Optional[tuple[float, float]] = None

    def set_sample(
        self, pixmap: Optional[QPixmap], boxes: list, class_names: dict = None
    ) -> None:
        if pixmap is None or pixmap.isNull():
            self.clear()
            self.setText("无图像")
            self._raw_px = None
            return
        self._raw_px = pixmap
        # 深拷贝以允许本地修改
        import copy

        self._boxes = copy.deepcopy(boxes)
        self._class_names = class_names or {}
        self._refresh()

    def get_boxes(self) -> list:
        return self._boxes

    def _refresh(self) -> None:
        if not self._raw_px:
            return
        # 缩放到展示尺寸
        scaled = self._raw_px.scaled(
            self.size().expandedTo(QSize(400, 300)),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        canvas = QPixmap(scaled.size())
        canvas.fill(QColor(_CANVAS_BACKGROUND))
        painter = QPainter(canvas)
        painter.drawPixmap(0, 0, scaled)

        w, h = scaled.width(), scaled.height()
        for i, box in enumerate(self._boxes):
            color = QColor(self._COLORS[box.class_id % len(self._COLORS)])
            x1 = int((box.cx - box.w / 2) * w)
            y1 = int((box.cy - box.h / 2) * h)
            bw = int(box.w * w)
            bh = int(box.h * h)

            # 选中框高亮
            pen_width = 3 if i == self._dragging_box_idx else 2
            painter.setPen(QPen(color, pen_width))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(x1, y1, bw, bh)

            # 绘制控制点 (四个角落)
            handle_r = 4
            painter.setBrush(QBrush(color))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRect(x1 - handle_r, y1 - handle_r, handle_r * 2, handle_r * 2)
            painter.drawRect(
                x1 + bw - handle_r, y1 - handle_r, handle_r * 2, handle_r * 2
            )
            painter.drawRect(
                x1 - handle_r, y1 + bh - handle_r, handle_r * 2, handle_r * 2
            )
            painter.drawRect(
                x1 + bw - handle_r, y1 + bh - handle_r, handle_r * 2, handle_r * 2
            )

            # 标签背景
            label = self._class_names.get(box.class_id, f"cls{box.class_id}")
            font = QFont("Arial", 9, QFont.Weight.Bold)
            painter.setFont(font)
            fm_h = 14
            bg = QColor(color)
            bg.setAlpha(180)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.fillRect(x1, y1 - fm_h, len(label) * 7 + 6, fm_h + 2, bg)
            painter.setPen(QColor(255, 255, 255))
            painter.drawText(x1 + 3, y1 - 2, label)

        painter.end()
        self.setPixmap(canvas)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._refresh()

    # ------------------------------------------------------------------
    # 鼠标交互：拖拽微调框
    # ------------------------------------------------------------------

    def _get_norm_pos(self, pos) -> Optional[tuple[float, float]]:
        if not self._raw_px:
            return None
        scaled = self._raw_px.scaled(
            self.size().expandedTo(QSize(400, 300)),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        sw, sh = scaled.width(), scaled.height()
        ox = (self.width() - sw) // 2
        oy = (self.height() - sh) // 2

        nx = (pos.x() - ox) / sw
        ny = (pos.y() - oy) / sh
        if 0 <= nx <= 1 and 0 <= ny <= 1:
            return nx, ny
        return None

    def mousePressEvent(self, event) -> None:
        pos = self._get_norm_pos(event.position())
        if not pos or not self._boxes:
            return
        nx, ny = pos
        hit_r = 0.02  # 热区半径

        # 倒序遍历（优先点上面绘制的框）
        for i, box in reversed(list(enumerate(self._boxes))):
            x1, y1 = box.cx - box.w / 2, box.cy - box.h / 2
            x2, y2 = box.cx + box.w / 2, box.cy + box.h / 2

            def dist(ax, ay):
                return ((nx - ax) ** 2 + (ny - ay) ** 2) ** 0.5

            if dist(nx, ny, x1, y1) < hit_r:
                self._dragging_box_idx = i
                self._drag_mode = "tl"
                break
            if dist(nx, ny, x2, y1) < hit_r:
                self._dragging_box_idx = i
                self._drag_mode = "tr"
                break
            if dist(nx, ny, x1, y2) < hit_r:
                self._dragging_box_idx = i
                self._drag_mode = "bl"
                break
            if dist(nx, ny, x2, y2) < hit_r:
                self._dragging_box_idx = i
                self._drag_mode = "br"
                break
            if x1 < nx < x2 and y1 < ny < y2:
                self._dragging_box_idx = i
                self._drag_mode = "center"
                break

        if self._dragging_box_idx != -1:
            self._last_mouse_pos = (nx, ny)
            self._refresh()

    def mouseMoveEvent(self, event) -> None:
        if self._dragging_box_idx == -1 or not self._last_mouse_pos:
            return
        pos = self._get_norm_pos(event.position())
        if not pos:
            return
        nx, ny = pos
        dx = nx - self._last_mouse_pos[0]
        dy = ny - self._last_mouse_pos[1]

        box = self._boxes[self._dragging_box_idx]
        x1, y1 = box.cx - box.w / 2, box.cy - box.h / 2
        x2, y2 = box.cx + box.w / 2, box.cy + box.h / 2

        if self._drag_mode == "center":
            x1 += dx
            x2 += dx
            y1 += dy
            y2 += dy
        elif self._drag_mode == "tl":
            x1 = min(x2 - 0.01, x1 + dx)
            y1 = min(y2 - 0.01, y1 + dy)
        elif self._drag_mode == "tr":
            x2 = max(x1 + 0.01, x2 + dx)
            y1 = min(y2 - 0.01, y1 + dy)
        elif self._drag_mode == "bl":
            x1 = min(x2 - 0.01, x1 + dx)
            y2 = max(y1 + 0.01, y2 + dy)
        elif self._drag_mode == "br":
            x2 = max(x1 + 0.01, x2 + dx)
            y2 = max(y1 + 0.01, y2 + dy)

        # 钳制边界
        x1 = max(0.0, min(1.0, x1))
        x2 = max(0.0, min(1.0, x2))
        y1 = max(0.0, min(1.0, y1))
        y2 = max(0.0, min(1.0, y2))

        box.cx = (x1 + x2) / 2
        box.cy = (y1 + y2) / 2
        box.w = x2 - x1
        box.h = y2 - y1

        self._last_mouse_pos = (nx, ny)
        self._refresh()

    def mouseReleaseEvent(self, event) -> None:
        self._dragging_box_idx = -1
        self._drag_mode = ""
        self._last_mouse_pos = None
        self._refresh()


# ══════════════════════════════════════════════════════════════════════════════
# 气象滤镜后台 Worker
# ══════════════════════════════════════════════════════════════════════════════


class _WeatherAugWorker(QObject):
    """
    气象滤镜增强后台 Worker。
    调用 SyntheticAugmentor 对选中目录的图像施加极端气象效果。
    """

    progress = Signal(int, int)  # (current, total)
    log_line = Signal(str)
    finished = Signal(str, int)  # (output_dir, generated_count)
    error = Signal(str)

    def __init__(
        self,
        source_dir: str,
        output_dir: str,
        strategy: str,
        copies: int,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._src = source_dir
        self._dst = output_dir
        self._strategy = strategy
        self._copies = copies

    def run(self) -> None:
        try:
            from yolov8.core.synthetic_augmentor import SyntheticAugmentor

            aug = SyntheticAugmentor()

            def _cb(cur, total):
                self.progress.emit(cur, total)
                if cur % max(1, total // 20) == 0 or cur == total:
                    self.log_line.emit(f"  [{cur}/{total}] 样本已增强")

            aug.on_progress(_cb)
            self.log_line.emit(
                f"▶ 开始气象增强: 策略={self._strategy}  倍率=×{self._copies}  目录={Path(self._src).name}"
            )
            result = aug.augment_mined_samples(
                source_dir=self._src,
                output_dir=self._dst,
                copies_per_image=self._copies,
                strategy=self._strategy,
            )
            self.log_line.emit(
                f"✅ 气象增强完成: 原图={result.source_count}  生成={result.generated}  "
                f"失败={result.failed}  耗时={result.elapsed_sec:.1f}s"
            )
            self.finished.emit(self._dst, result.generated)
        except Exception as exc:
            self.error.emit(str(exc))


# ── 主页面 ───────────────────────────────────────────────────────────────────

__all__ = ["_ScanWorker", "_CommitWorker", "_AnnotatedImageView", "_WeatherAugWorker"]
