#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pure-Python fallback for PaddleDetection rotated-box operators."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
try:
    from _runtime_bootstrap import prime_torch_runtime
except ImportError:
    from yolov8.utils.common.runtime_bootstrap import prime_torch_runtime

prime_torch_runtime()

import paddle  # noqa: E402
from shapely.geometry import Polygon  # noqa: E402


def _load_binary_module():
    module_path = Path(__file__).resolve().parent / "ppdet" / "ext_op" / "ext_op.pyd"
    if not module_path.exists():
        return None
    spec = importlib.util.spec_from_file_location("_ppyoloe_ext_op_binary", module_path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _to_numpy_rboxes(tensor: paddle.Tensor) -> np.ndarray:
    return np.asarray(tensor.numpy(), dtype=np.float64)


def _rbox_to_polygon(rbox: np.ndarray) -> np.ndarray:
    scaled = np.asarray(rbox, dtype=np.float64).copy()
    scaled[:4] *= 1024.0
    x_ctr, y_ctr, width, height, angle = scaled[:5]
    rect = np.array(
        [[-width / 2, width / 2, width / 2, -width / 2], [-height / 2, -height / 2, height / 2, height / 2]]
    )
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    polygon = rotation.dot(rect)
    x0, x1, x2, x3 = polygon[0, :4] + x_ctr
    y0, y1, y2, y3 = polygon[1, :4] + y_ctr
    return np.array([x0, y0, x1, y1, x2, y2, x3, y3], dtype=np.float64)


def _polygon_iou(poly_a: np.ndarray, poly_b: np.ndarray) -> float:
    points_a = poly_a[:8].reshape((4, 2))
    points_b = poly_b[:8].reshape((4, 2))
    inter_x1 = np.maximum(np.min(points_a[:, 0]), np.min(points_b[:, 0]))
    inter_x2 = np.minimum(np.max(points_a[:, 0]), np.max(points_b[:, 0]))
    inter_y1 = np.maximum(np.min(points_a[:, 1]), np.min(points_b[:, 1]))
    inter_y2 = np.minimum(np.max(points_a[:, 1]), np.max(points_b[:, 1]))
    if inter_x1 >= inter_x2 or inter_y1 >= inter_y2:
        return 0.0
    outer_x1 = np.minimum(np.min(points_a[:, 0]), np.min(points_b[:, 0]))
    outer_x2 = np.maximum(np.max(points_a[:, 0]), np.max(points_b[:, 0]))
    outer_y1 = np.minimum(np.min(points_a[:, 1]), np.min(points_b[:, 1]))
    outer_y2 = np.maximum(np.max(points_a[:, 1]), np.max(points_b[:, 1]))
    if outer_x1 >= outer_x2 or outer_y1 >= outer_y2:
        return 0.0
    if (outer_x2 - outer_x1) < 2 or (outer_y2 - outer_y1) < 2:
        return 0.0
    polygon_a = Polygon(points_a)
    polygon_b = Polygon(points_b)
    if not polygon_a.is_valid or not polygon_b.is_valid:
        return 0.0
    intersection = polygon_a.intersection(polygon_b).area
    union = polygon_a.area + polygon_b.area - intersection
    return float(intersection / union) if union > 0 else 0.0


def _as_tensor(values: np.ndarray, reference: paddle.Tensor) -> paddle.Tensor:
    return paddle.to_tensor(values, dtype=reference.dtype, place=reference.place)


def matched_rbox_iou(rbox1: paddle.Tensor, rbox2: paddle.Tensor) -> paddle.Tensor:
    boxes1 = _to_numpy_rboxes(rbox1)
    boxes2 = _to_numpy_rboxes(rbox2)
    if boxes1.shape[0] != boxes2.shape[0]:
        raise ValueError("matched_rbox_iou expects the same number of boxes")
    values = np.zeros((boxes1.shape[0],), dtype=np.float64)
    for index, (box1, box2) in enumerate(zip(boxes1, boxes2, strict=True)):
        values[index] = _polygon_iou(_rbox_to_polygon(box1), _rbox_to_polygon(box2))
    return _as_tensor(values, rbox1)


def rbox_iou(rbox1: paddle.Tensor, rbox2: paddle.Tensor) -> paddle.Tensor:
    polygons1 = [_rbox_to_polygon(box) for box in _to_numpy_rboxes(rbox1)]
    polygons2 = [_rbox_to_polygon(box) for box in _to_numpy_rboxes(rbox2)]
    values = np.zeros((len(polygons1), len(polygons2)), dtype=np.float64)
    for row_index, polygon1 in enumerate(polygons1):
        for col_index, polygon2 in enumerate(polygons2):
            values[row_index, col_index] = _polygon_iou(polygon1, polygon2)
    return _as_tensor(values, rbox1)


_BINARY_MODULE = _load_binary_module()
if _BINARY_MODULE is not None:
    rbox_iou = _BINARY_MODULE.rbox_iou
    matched_rbox_iou = _BINARY_MODULE.matched_rbox_iou


__all__ = ["matched_rbox_iou", "rbox_iou"]
