#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8/gui/widgets/roi_canvas.py — ROI 可视化绘画控件

功能：
  - 接收一帧 QPixmap 作为背景底图（来自摄像头截图）
  - 三种绘制模式：polygon（围栏）/ tripwire（绊线）/ mask（屏蔽区）
  - 鼠标左键：添加锚点；双击：闭合当前图形；右键：取消当前操作
  - 已绘图形颜色区分：围栏红色、绊线黄色、屏蔽区灰色半透明
  - 支持删除已选 ROI（点击 Del 键）
  - 输出格式：归一化坐标 [[x,y],...] 列表

信号：
  roi_updated(dict)  — 每次修改发出，包含 polygon/tripwire/mask_zones 三个键
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

from PySide6.QtCore import Qt, Signal, QPointF
from PySide6.QtGui import (
    QPainter,
    QPen,
    QBrush,
    QColor,
    QPolygonF,
    QPixmap,
    QFont,
)
from PySide6.QtWidgets import QWidget, QSizePolicy

logger = logging.getLogger(__name__)

# ── 颜色常量 ─────────────────────────────────────────────────────────────────
_C_POLYGON = QColor(255, 60, 60, 200)  # 红：围栏
_C_TRIPWIRE = QColor(255, 200, 0, 220)  # 黄：绊线
_C_MASK = QColor(120, 120, 120, 130)  # 灰半透明：屏蔽区
_C_ANCHOR = QColor(255, 255, 255, 220)  # 锚点白色
_C_PREVIEW = QColor(100, 200, 255, 160)  # 预览线淡蓝

DrawMode = str  # "polygon" | "tripwire" | "mask" | "select"

Point2f = Tuple[float, float]  # 归一化坐标 (x, y) ∈ [0,1]


class _Shape:
    """内部图形对象。"""

    def __init__(self, mode: DrawMode, points: List[Point2f]) -> None:
        self.mode = mode
        self.points = points  # 归一化坐标列表


class ROICanvas(QWidget):
    """
    ROI 可视化绘画控件。

    用法示例::

        canvas = ROICanvas()
        canvas.set_background(pixmap)
        canvas.set_mode("polygon")

        # 获取当前所有 ROI 数据（可直接存入 AlertCondition）
        data = canvas.get_roi_data()
        # data = {
        #   "roi_polygon":  [[x,y],...] or None,
        #   "tripwire":     [[x1,y1],[x2,y2]] or None,
        #   "mask_zones":   [[[x,y],...], ...] or None,
        # }
    """

    roi_updated = Signal(dict)  # 每次修改时发出

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(400, 300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._bg: Optional[QPixmap] = None
        self._mode: DrawMode = "polygon"
        self._shapes: List[_Shape] = []
        self._cur_points: List[QPointF] = []  # 当前正在绘制的点序列（像素）
        self._mouse_pos: Optional[QPointF] = None
        self._selected: Optional[int] = None  # 选中图形的索引

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def set_background(self, pixmap: QPixmap) -> None:
        """设置背景底图（来自实时帧截图）。"""
        self._bg = pixmap
        self.update()

    def set_mode(self, mode: DrawMode) -> None:
        """切换绘制模式：polygon / tripwire / mask / select。"""
        self._mode = mode
        self._cur_points.clear()
        cursor = (
            Qt.CursorShape.CrossCursor
            if mode != "select"
            else Qt.CursorShape.ArrowCursor
        )
        self.setCursor(cursor)
        self.update()

    def clear_all(self) -> None:
        """清空所有 ROI。"""
        self._shapes.clear()
        self._cur_points.clear()
        self._selected = None
        self.update()
        self._emit()

    def load_roi_data(self, data: dict) -> None:
        """从 AlertCondition 格式字典恢复已有 ROI 数据。"""
        self._shapes.clear()
        poly = data.get("roi_polygon")
        if poly:
            pts = poly if isinstance(poly[0], list) else [poly]
            for p in pts:
                self._shapes.append(_Shape("polygon", [tuple(pt) for pt in p]))

        wire = data.get("tripwire")
        if wire and len(wire) >= 2:
            self._shapes.append(_Shape("tripwire", [tuple(pt) for pt in wire]))

        masks = data.get("mask_zones") or []
        for mz in masks:
            self._shapes.append(_Shape("mask", [tuple(pt) for pt in mz]))

        self.update()

    def get_roi_data(self) -> dict:
        """返回 AlertCondition 格式字典。"""
        polys: list = []
        wire: list = []
        masks: list = []

        for s in self._shapes:
            if s.mode == "polygon":
                polys.append([[p[0], p[1]] for p in s.points])
            elif s.mode == "tripwire":
                wire = [[p[0], p[1]] for p in s.points[:2]]
            elif s.mode == "mask":
                masks.append([[p[0], p[1]] for p in s.points])

        return {
            "roi_polygon": polys[0] if len(polys) == 1 else (polys or None),
            "tripwire": wire or None,
            "mask_zones": masks or None,
        }

    # ------------------------------------------------------------------
    # 鼠标事件
    # ------------------------------------------------------------------

    def mousePressEvent(self, event) -> None:
        if self._mode == "select":
            self._try_select(event.position())
            return

        if event.button() == Qt.MouseButton.LeftButton:
            self._cur_points.append(event.position())
            # 绊线只需 2 个点：第二次点击即完成
            if self._mode == "tripwire" and len(self._cur_points) == 2:
                self._finish_shape()

        elif event.button() == Qt.MouseButton.RightButton:
            # 右键取消当前绘制
            self._cur_points.clear()
            self.update()

    def mouseDoubleClickEvent(self, event) -> None:
        if self._mode in ("polygon", "mask") and len(self._cur_points) >= 3:
            # 双击完成多边形（去掉最后一个重复点）
            self._cur_points.pop()
            self._finish_shape()

    def mouseMoveEvent(self, event) -> None:
        self._mouse_pos = event.position()
        self.update()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Delete and self._selected is not None:
            if 0 <= self._selected < len(self._shapes):
                self._shapes.pop(self._selected)
                self._selected = None
                self.update()
                self._emit()
        elif event.key() == Qt.Key.Key_Escape:
            self._cur_points.clear()
            self.update()

    # ------------------------------------------------------------------
    # 绘制
    # ------------------------------------------------------------------

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # ── 背景 ──────────────────────────────────────────────
        if self._bg:
            scaled = self._bg.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            # 居中绘制
            ox = (self.width() - scaled.width()) // 2
            oy = (self.height() - scaled.height()) // 2
            painter.drawPixmap(ox, oy, scaled)
            self._img_rect = (ox, oy, scaled.width(), scaled.height())
        else:
            painter.fillRect(self.rect(), QColor(20, 25, 40))
            painter.setPen(QColor(60, 80, 100))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "\u2190 \u70b9\u51fb '\u6293\u53d6\u5f53\u524d\u5e27' \u83b7\u53d6\u80cc\u666f\u56fe\u50cf",
            )
            self._img_rect = (0, 0, self.width(), self.height())

        # ── 已完成图形 ────────────────────────────────────────
        for idx, shape in enumerate(self._shapes):
            selected = idx == self._selected
            self._draw_shape(painter, shape, selected)

        # ── 当前正在绘制 ──────────────────────────────────────
        if self._cur_points:
            self._draw_preview(painter)

        # ── 模式标签 ──────────────────────────────────────────
        labels = {
            "polygon": "📍 多边形围栏  [双击完成 / 右键取消]",
            "tripwire": "📏 绊线  [点第二点完成 / 右键取消]",
            "mask": "🚫 盲区  [双击完成 / 右键取消]",
            "select": "🖱 选择  [Del 删除选中]",
        }
        lbl = labels.get(self._mode, "")
        painter.setPen(QColor(200, 200, 200, 200))
        painter.setFont(QFont("Arial", 10))
        painter.drawText(8, 20, lbl)
        painter.end()

    def _draw_shape(self, painter: QPainter, shape: _Shape, selected: bool) -> None:
        color = self._shape_color(shape.mode)
        pts_px = [self._n2px(p) for p in shape.points]

        if shape.mode in ("polygon", "mask"):
            if len(pts_px) < 2:
                return
            poly = QPolygonF(pts_px)
            fill = QColor(color)
            fill.setAlpha(60 if shape.mode == "mask" else 40)
            painter.setBrush(QBrush(fill))
            pen = QPen(
                color,
                2 if not selected else 3,
                Qt.PenStyle.SolidLine if not selected else Qt.PenStyle.DashLine,
            )
            painter.setPen(pen)
            painter.drawPolygon(poly)
        elif shape.mode == "tripwire" and len(pts_px) >= 2:
            painter.setPen(QPen(color, 3 if not selected else 4))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawLine(pts_px[0], pts_px[1])
            # 绊线两端箭头标记
            for p in pts_px[:2]:
                painter.setBrush(QBrush(color))
                painter.drawEllipse(p, 5, 5)

        # 锚点
        painter.setPen(QPen(_C_ANCHOR, 1))
        painter.setBrush(QBrush(_C_ANCHOR))
        for p in pts_px:
            painter.drawEllipse(p, 3, 3)

    def _draw_preview(self, painter: QPainter) -> None:
        """绘制尚未完成的图形预览。"""
        pts_px = list(self._cur_points)
        if self._mouse_pos:
            pts_px.append(self._mouse_pos)

        color = self._shape_color(self._mode)
        painter.setPen(QPen(color, 1, Qt.PenStyle.DashLine))
        painter.setBrush(Qt.BrushStyle.NoBrush)

        for i in range(len(pts_px) - 1):
            painter.drawLine(pts_px[i], pts_px[i + 1])

        # 锚点
        painter.setPen(QPen(_C_ANCHOR, 1))
        painter.setBrush(QBrush(_C_ANCHOR))
        for p in self._cur_points:
            painter.drawEllipse(p, 4, 4)

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------

    def _finish_shape(self) -> None:
        """将当前绘制点序列转换为 Shape 并存储。"""
        if not self._cur_points:
            return
        norm_pts = [self._px2n(p) for p in self._cur_points]
        self._shapes.append(_Shape(self._mode, norm_pts))
        self._cur_points.clear()
        self.update()
        self._emit()

    def _try_select(self, pos: QPointF) -> None:
        """在 select 模式下，点击选中最近的图形。"""
        from yolov8.core.roi_geometry import point_in_polygon

        norm = self._px2n(pos)
        nx, ny = norm

        self._selected = None
        for i, shape in enumerate(self._shapes):
            if shape.mode in ("polygon", "mask") and len(shape.points) >= 3:
                if point_in_polygon(nx, ny, shape.points):
                    self._selected = i
                    break
            elif shape.mode == "tripwire" and len(shape.points) >= 2:
                # 点击距离绊线 < 0.015 即选中
                p1, p2 = shape.points[0], shape.points[1]
                dist = _point_to_segment_dist((nx, ny), p1, p2)
                if dist < 0.015:
                    self._selected = i
                    break
        self.update()

    def _n2px(self, norm: Point2f) -> QPointF:
        """归一化坐标 → 画布像素坐标。"""
        ox, oy, w, h = self._img_rect
        return QPointF(ox + norm[0] * w, oy + norm[1] * h)

    def _px2n(self, px: QPointF) -> Point2f:
        """画布像素坐标 → 归一化坐标（夹紧到 [0,1]）。"""
        ox, oy, w, h = getattr(self, "_img_rect", (0, 0, self.width(), self.height()))
        nx = max(0.0, min(1.0, (px.x() - ox) / max(w, 1)))
        ny = max(0.0, min(1.0, (px.y() - oy) / max(h, 1)))
        return (round(nx, 4), round(ny, 4))

    @staticmethod
    def _shape_color(mode: DrawMode) -> QColor:
        return {
            "polygon": _C_POLYGON,
            "tripwire": _C_TRIPWIRE,
            "mask": _C_MASK,
        }.get(mode, _C_POLYGON)

    def _emit(self) -> None:
        self.roi_updated.emit(self.get_roi_data())


# ── 工具函数 ─────────────────────────────────────────────────────────────────


def _point_to_segment_dist(
    p: Tuple[float, float],
    a: Tuple[float, float],
    b: Tuple[float, float],
) -> float:
    """点到线段的最短距离（归一化空间）。"""
    ax, ay = a
    bx, by = b
    px, py = p
    dx, dy = bx - ax, by - ay
    if dx == 0 and dy == 0:
        return ((px - ax) ** 2 + (py - ay) ** 2) ** 0.5
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    cx, cy = ax + t * dx, ay + t * dy
    return ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5


__all__ = ["ROICanvas"]
