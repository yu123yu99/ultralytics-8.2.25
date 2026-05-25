#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8/core/roi_geometry.py — ROI 空间约束几何计算库

纯 Python 实现，零外部依赖，无 Qt / CV2 引用。
供 AlertRuleEngine._match() 调用，完成：
  - 多边形电子围栏（polygon fencing）
  - 虚拟绊线（tripwire crossing）
  - 盲区屏蔽（mask zone filtering）

所有坐标均采用归一化格式 [0.0, 1.0]。
上游 bbox 格式: [x1, y1, x2, y2]（归一化或像素，函数接受任意单位但需一致）
"""
from __future__ import annotations

from typing import List, Tuple

__all__ = [
    "point_in_polygon",
    "bbox_center",
    "center_in_any_polygon",
    "segment_intersects",
    "tripwire_crossed",
    "filter_in_mask_zones",
    "filter_outside_roi",
]

# ── 类型别名 ─────────────────────────────────────────────────────────────────
Point   = Tuple[float, float]          # (x, y)
Polygon = List[Point]                  # 至少 3 个点组成的闭合多边形
Segment = Tuple[Point, Point]          # 线段：两个端点


# ── 基础几何 ─────────────────────────────────────────────────────────────────

def bbox_center(bbox: List[float]) -> Point:
    """计算 bbox 中心点。
    bbox: [x1, y1, x2, y2]，任意单位。
    """
    x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def point_in_polygon(px: float, py: float, polygon: Polygon) -> bool:
    """
    射线投射法判断点(px,py)是否在多边形内。
    polygon: [(x0,y0), (x1,y1), ...] 至少 3 个顶点（无需重复首点闭合）。
    边界上的点视为在内部（保守策略，工业安全优先）。
    """
    n = len(polygon)
    if n < 3:
        return False

    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]

        # 射线与边相交条件（向右水平射线）
        if ((yi > py) != (yj > py)) and (
            px < (xj - xi) * (py - yi) / (yj - yi + 1e-12) + xi
        ):
            inside = not inside
        j = i

    return inside


def center_in_any_polygon(
    bbox: List[float], polygons: List[Polygon]
) -> bool:
    """判断 bbox 中心点是否落在任意一个多边形内。"""
    cx, cy = bbox_center(bbox)
    return any(point_in_polygon(cx, cy, poly) for poly in polygons)


# ── 绊线 ─────────────────────────────────────────────────────────────────────

def _cross_product(o: Point, a: Point, b: Point) -> float:
    """向量叉积：(a-o) × (b-o)"""
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def segment_intersects(
    p1: Point, p2: Point, p3: Point, p4: Point
) -> bool:
    """
    判断线段 p1-p2 与线段 p3-p4 是否相交（含端点接触）。
    采用跨立实验（cross product straddle test）。
    """
    d1 = _cross_product(p3, p4, p1)
    d2 = _cross_product(p3, p4, p2)
    d3 = _cross_product(p1, p2, p3)
    d4 = _cross_product(p1, p2, p4)

    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)
    ):
        return True

    # 共线端点接触
    if abs(d1) < 1e-10 and _on_segment(p3, p4, p1):
        return True
    if abs(d2) < 1e-10 and _on_segment(p3, p4, p2):
        return True
    if abs(d3) < 1e-10 and _on_segment(p1, p2, p3):
        return True
    if abs(d4) < 1e-10 and _on_segment(p1, p2, p4):
        return True

    return False


def _on_segment(p: Point, q: Point, r: Point) -> bool:
    """判断点 r 是否在线段 p-q 上（已知三点共线）。"""
    return (
        min(p[0], q[0]) <= r[0] <= max(p[0], q[0])
        and min(p[1], q[1]) <= r[1] <= max(p[1], q[1])
    )


def tripwire_crossed(
    prev_center: Point,
    cur_center: Point,
    wire_p1: Point,
    wire_p2: Point,
) -> bool:
    """
    判断目标中心点从 prev_center 运动到 cur_center 的过程中是否穿越了绊线。
    prev_center / cur_center: (x, y) 归一化坐标
    wire_p1 / wire_p2: 绊线两端点
    """
    if prev_center is None:
        return False
    return segment_intersects(prev_center, cur_center, wire_p1, wire_p2)


# ── 盲区屏蔽 ─────────────────────────────────────────────────────────────────

def filter_in_mask_zones(
    detections: List[dict], mask_zones: List[Polygon]
) -> List[dict]:
    """
    过滤掉中心点落在盲区(mask_zones)内的检测结果。
    保留不在盲区内的检测。
    """
    if not mask_zones:
        return detections

    kept = []
    for d in detections:
        bbox = d.get("bbox") or d.get("box")
        if bbox is None:
            kept.append(d)
            continue
        cx, cy = bbox_center(bbox)
        if not any(point_in_polygon(cx, cy, zone) for zone in mask_zones):
            kept.append(d)
    return kept


def filter_outside_roi(
    detections: List[dict], roi_polygons: List[Polygon]
) -> List[dict]:
    """
    过滤掉中心点不在任何 ROI 多边形内的检测结果。
    若 roi_polygons 为空，则不过滤（全局匹配）。
    """
    if not roi_polygons:
        return detections

    kept = []
    for d in detections:
        bbox = d.get("bbox") or d.get("box")
        if bbox is None:
            # 没有坐标信息，保守地保留（不能误杀）
            kept.append(d)
            continue
        cx, cy = bbox_center(bbox)
        if any(point_in_polygon(cx, cy, poly) for poly in roi_polygons):
            kept.append(d)
    return kept
