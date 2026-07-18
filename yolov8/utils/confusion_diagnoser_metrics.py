"""Detection coercion and class-aware one-to-one matching utilities."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class DetectionSet:
    boxes: np.ndarray
    classes: np.ndarray
    scores: np.ndarray

    def __len__(self) -> int:
        return int(self.boxes.shape[0])

    @classmethod
    def empty(cls) -> "DetectionSet":
        return cls(
            boxes=np.empty((0, 4), dtype=np.float64),
            classes=np.empty((0,), dtype=np.int64),
            scores=np.empty((0,), dtype=np.float64),
        )


@dataclass(frozen=True)
class DetectionMatches:
    pairs: tuple[tuple[int, int, float], ...]
    unmatched_predictions: tuple[int, ...]
    unmatched_targets: tuple[int, ...]


def _to_numpy(value: Any) -> np.ndarray:
    for method_name in ("detach", "cpu"):
        method = getattr(value, method_name, None)
        if callable(method):
            value = method()
    numpy_method = getattr(value, "numpy", None)
    if callable(numpy_method):
        value = numpy_method()
    return np.asarray(value)


def _mapping_value(mapping: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping:
            return mapping[key]
    return None


def _from_mapping(value: Mapping[str, Any], default_score: float) -> tuple[Any, Any, Any]:
    boxes = _mapping_value(value, "boxes", "xyxy", "bbox")
    classes = _mapping_value(value, "classes", "class_ids", "cls", "class_id")
    scores = _mapping_value(value, "scores", "confidences", "conf", "confidence")
    if boxes is None:
        raise ValueError("detection mapping must define boxes/xyxy/bbox")
    boxes_array = _to_numpy(boxes)
    item_count = 1 if boxes_array.ndim == 1 else len(boxes_array)
    if classes is None:
        raise ValueError("detection mapping must define classes/cls/class_id")
    if scores is None:
        scores = np.full(item_count, default_score, dtype=np.float64)
    return boxes_array, classes, scores


def _from_mapping_sequence(
    values: Sequence[Mapping[str, Any]],
    default_score: float,
) -> tuple[Any, Any, Any]:
    boxes: list[Any] = []
    classes: list[Any] = []
    scores: list[Any] = []
    for item in values:
        box = _mapping_value(item, "bbox", "xyxy", "box")
        class_id = _mapping_value(item, "class_id", "class", "cls")
        score = _mapping_value(item, "confidence", "conf", "score")
        if box is None or class_id is None:
            raise ValueError("each detection must define bbox/xyxy and class_id/class/cls")
        boxes.append(box)
        classes.append(class_id)
        scores.append(default_score if score is None else score)
    return boxes, classes, scores


def _raw_detection_arrays(value: Any, default_score: float) -> tuple[Any, Any, Any]:
    if isinstance(value, DetectionSet):
        return value.boxes, value.classes, value.scores
    if value is None:
        return [], [], []

    result_boxes = getattr(value, "boxes", None)
    if result_boxes is not None and hasattr(result_boxes, "xyxy"):
        return result_boxes.xyxy, result_boxes.cls, result_boxes.conf
    if isinstance(value, Mapping):
        return _from_mapping(value, default_score)
    if isinstance(value, np.ndarray):
        array = value
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if not value:
            return [], [], []
        if all(isinstance(item, Mapping) for item in value):
            return _from_mapping_sequence(value, default_score)
        array = _to_numpy(value)
    else:
        raise TypeError("detections must be a result, mapping, array, or sequence")

    if array.ndim != 2 or array.shape[1] not in {5, 6}:
        raise ValueError("detection arrays must have shape (N, 5) or (N, 6)")
    boxes = array[:, :4]
    if array.shape[1] == 6:
        return boxes, array[:, 5], array[:, 4]
    return boxes, array[:, 4], np.full(len(array), default_score, dtype=np.float64)


def coerce_detection_set(
    value: Any,
    *,
    default_score: float = 1.0,
    min_score: float = 0.0,
) -> DetectionSet:
    """Normalize supported detection contracts into finite xyxy/class/score arrays."""
    if isinstance(min_score, bool):
        raise ValueError("min_score must be in [0, 1]")
    try:
        score_threshold = float(min_score)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("min_score must be in [0, 1]") from exc
    if not math.isfinite(score_threshold) or not 0 <= score_threshold <= 1:
        raise ValueError("min_score must be in [0, 1]")

    boxes_raw, classes_raw, scores_raw = _raw_detection_arrays(value, default_score)
    boxes = _to_numpy(boxes_raw).astype(np.float64, copy=False)
    classes_float = _to_numpy(classes_raw).astype(np.float64, copy=False).reshape(-1)
    scores = _to_numpy(scores_raw).astype(np.float64, copy=False).reshape(-1)
    if boxes.size == 0:
        return DetectionSet.empty()
    if boxes.ndim == 1:
        boxes = boxes.reshape(1, -1)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError("boxes must have shape (N, 4)")
    if len(boxes) != len(classes_float) or len(boxes) != len(scores):
        raise ValueError("boxes, classes, and scores must have equal lengths")
    if not np.isfinite(boxes).all() or not np.isfinite(classes_float).all() or not np.isfinite(scores).all():
        raise ValueError("detection values must be finite")
    if np.any(boxes[:, 2] <= boxes[:, 0]) or np.any(boxes[:, 3] <= boxes[:, 1]):
        raise ValueError("boxes must have positive area")
    if np.any(classes_float < 0) or np.any(classes_float != np.floor(classes_float)):
        raise ValueError("classes must be non-negative integers")
    if np.any(scores < 0) or np.any(scores > 1):
        raise ValueError("scores must be in [0, 1]")
    keep = scores >= score_threshold
    return DetectionSet(
        boxes=boxes[keep].copy(),
        classes=classes_float[keep].astype(np.int64, copy=True),
        scores=scores[keep].copy(),
    )


def pairwise_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    top_left = np.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    bottom_right = np.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    intersections = np.clip(bottom_right - top_left, 0.0, None)
    intersection_area = intersections[..., 0] * intersections[..., 1]
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])
    return intersection_area / np.clip(area_a[:, None] + area_b[None, :] - intersection_area, 1e-12, None)


def match_detection_sets(
    predictions: DetectionSet,
    targets: DetectionSet,
    *,
    iou_threshold: float,
    class_aware: bool,
) -> DetectionMatches:
    if isinstance(iou_threshold, bool) or not 0 < float(iou_threshold) <= 1:
        raise ValueError("iou_threshold must be in (0, 1]")
    ious = pairwise_iou(predictions.boxes, targets.boxes)
    candidates: list[tuple[float, float, int, int]] = []
    for pred_index in range(len(predictions)):
        for target_index in range(len(targets)):
            iou = float(ious[pred_index, target_index])
            if iou < iou_threshold:
                continue
            if class_aware and predictions.classes[pred_index] != targets.classes[target_index]:
                continue
            candidates.append((-iou, -float(predictions.scores[pred_index]), pred_index, target_index))
    candidates.sort()

    used_predictions: set[int] = set()
    used_targets: set[int] = set()
    pairs: list[tuple[int, int, float]] = []
    for negative_iou, _negative_score, pred_index, target_index in candidates:
        if pred_index in used_predictions or target_index in used_targets:
            continue
        used_predictions.add(pred_index)
        used_targets.add(target_index)
        pairs.append((pred_index, target_index, -negative_iou))
    return DetectionMatches(
        pairs=tuple(pairs),
        unmatched_predictions=tuple(index for index in range(len(predictions)) if index not in used_predictions),
        unmatched_targets=tuple(index for index in range(len(targets)) if index not in used_targets),
    )


def precision_recall_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


__all__ = [
    "DetectionMatches",
    "DetectionSet",
    "coerce_detection_set",
    "match_detection_sets",
    "pairwise_iou",
    "precision_recall_f1",
]
