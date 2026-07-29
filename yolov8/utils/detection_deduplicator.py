#!/usr/bin/env python3
"""Detection result deduplication utilities."""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _validate_unit_interval(name: str, value: float) -> float:
    """Validate and normalize a finite threshold in the inclusive unit interval."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a real number")
    normalized = float(value)
    if not np.isfinite(normalized) or not 0.0 <= normalized <= 1.0:
        raise ValueError(f"{name} must be finite and within [0, 1]")
    return normalized


def _as_box_array(box: Any) -> Optional[np.ndarray]:
    """Convert a tensor-like box to a flat finite NumPy array."""
    try:
        if hasattr(box, "detach"):
            box = box.detach()
        if hasattr(box, "cpu"):
            box = box.cpu()
        if hasattr(box, "numpy"):
            box = box.numpy()
        normalized = np.asarray(box, dtype=float).reshape(-1)
    except (AttributeError, TypeError, ValueError):
        return None
    if normalized.size < 4 or not np.isfinite(normalized[:4]).all():
        return None
    return normalized


def _calculate_iou(box1: Any, box2: Any) -> float:
    """Calculate IoU, returning zero for malformed or degenerate boxes."""
    normalized_box1 = _as_box_array(box1)
    normalized_box2 = _as_box_array(box2)
    if normalized_box1 is None or normalized_box2 is None:
        return 0.0

    x1_min, y1_min, x1_max, y1_max = normalized_box1[:4]
    x2_min, y2_min, x2_max, y2_max = normalized_box2[:4]
    if x1_max <= x1_min or y1_max <= y1_min or x2_max <= x2_min or y2_max <= y2_min:
        return 0.0

    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)
    if inter_x_max <= inter_x_min or inter_y_max <= inter_y_min:
        return 0.0

    inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
    area1 = (x1_max - x1_min) * (y1_max - y1_min)
    area2 = (x2_max - x2_min) * (y2_max - y2_min)
    union_area = area1 + area2 - inter_area
    return float(inter_area / union_area) if union_area > 0 else 0.0


@dataclass
class Detection:
    """Normalized detection used by the base deduplicator."""

    box: np.ndarray
    confidence: float
    class_id: int
    class_name: str
    source_index: int = -1


@dataclass
class DeduplicationResult:
    """Summary of one deduplication operation."""

    original_count: int
    deduplicated_count: int
    removed_count: int
    removed_detections: List[Detection]


class DetectionDeduplicator:
    """Remove overlapping detections using class-aware NMS."""

    def __init__(
        self,
        iou_threshold: float = 0.5,
        conf_threshold: float = 0.25,
        class_aware: bool = True,
        keep_highest_conf: bool = True,
        logger: Optional[logging.Logger] = None,
    ):
        self.logger = logger or logging.getLogger(__name__)
        self.iou_threshold = _validate_unit_interval("iou_threshold", iou_threshold)
        self.conf_threshold = _validate_unit_interval("conf_threshold", conf_threshold)
        self.class_aware = bool(class_aware)
        self.keep_highest_conf = bool(keep_highest_conf)
        self._total_deduplications = 0
        self._total_removed = 0

    def deduplicate(self, detections: List[Detection]) -> DeduplicationResult:
        """Deduplicate normalized detections and report every removed item."""
        if not detections:
            return DeduplicationResult(0, 0, 0, [])

        original_count = len(detections)
        filtered = [detection for detection in detections if detection.confidence >= self.conf_threshold]
        removed_detections = [
            detection for detection in detections if detection.confidence < self.conf_threshold
        ]

        if not filtered:
            self._record_statistics(original_count)
            return DeduplicationResult(original_count, 0, original_count, removed_detections)

        if self.class_aware:
            grouped: Dict[int, List[Detection]] = defaultdict(list)
            for detection in filtered:
                grouped[detection.class_id].append(detection)
        else:
            grouped = {0: filtered}

        kept_detections: List[Detection] = []
        for class_detections in grouped.values():
            ordered_detections = (
                sorted(class_detections, key=lambda detection: detection.confidence, reverse=True)
                if self.keep_highest_conf
                else class_detections
            )
            kept, removed = self._nms_deduplicate(ordered_detections)
            kept_detections.extend(kept)
            removed_detections.extend(removed)

        kept_detections.sort(key=lambda detection: detection.confidence, reverse=True)
        deduplicated_count = len(kept_detections)
        removed_count = original_count - deduplicated_count
        self._record_statistics(removed_count)
        self.logger.debug(
            "Detection deduplication complete: original=%d, kept=%d, removed=%d",
            original_count,
            deduplicated_count,
            removed_count,
        )
        return DeduplicationResult(
            original_count=original_count,
            deduplicated_count=deduplicated_count,
            removed_count=removed_count,
            removed_detections=removed_detections,
        )

    def _record_statistics(self, removed_count: int) -> None:
        self._total_deduplications += 1
        self._total_removed += removed_count

    def _nms_deduplicate(self, detections: List[Detection]) -> Tuple[List[Detection], List[Detection]]:
        if not detections:
            return [], []

        kept: List[Detection] = []
        removed: List[Detection] = []
        used = [False] * len(detections)
        for index, current in enumerate(detections):
            if used[index]:
                continue
            kept.append(current)
            used[index] = True
            for candidate_index in range(index + 1, len(detections)):
                if used[candidate_index]:
                    continue
                candidate = detections[candidate_index]
                if self._calculate_iou(current.box, candidate.box) > self.iou_threshold:
                    removed.append(candidate)
                    used[candidate_index] = True
        return kept, removed

    @staticmethod
    def _calculate_iou(box1: Any, box2: Any) -> float:
        return _calculate_iou(box1, box2)

    def deduplicate_yolo_results(self, results: Any) -> Any:
        """Return an Ultralytics Results object containing only retained boxes."""
        try:
            boxes = getattr(results, "boxes", None)
            if boxes is None:
                return results

            detections: List[Detection] = []
            names = getattr(results, "names", None)
            for index in range(len(boxes)):
                box = boxes[index]
                normalized_box = _as_box_array(box.xyxy[0])
                if normalized_box is None:
                    self.logger.warning("Skipping deduplication because YOLO box %d is malformed", index)
                    return results
                confidence = float(box.conf[0].item())
                class_id = int(box.cls[0].item())
                if isinstance(names, dict):
                    class_name = str(names.get(class_id, class_id))
                elif names is not None and 0 <= class_id < len(names):
                    class_name = str(names[class_id])
                else:
                    class_name = str(class_id)
                detections.append(
                    Detection(
                        box=normalized_box[:4],
                        confidence=confidence,
                        class_id=class_id,
                        class_name=class_name,
                        source_index=index,
                    )
                )

            deduplication = self.deduplicate(detections)
            self.logger.debug(
                "YOLO result deduplication: %d -> %d",
                deduplication.original_count,
                deduplication.deduplicated_count,
            )
            if deduplication.removed_count == 0:
                return results

            removed_indices = {
                detection.source_index
                for detection in deduplication.removed_detections
                if detection.source_index >= 0
            }
            kept_indices = [index for index in range(len(boxes)) if index not in removed_indices]
            return results[kept_indices]
        except Exception as exc:
            self.logger.warning("YOLO result deduplication failed: %s", exc)
            return results

    def get_statistics(self) -> Dict[str, Any]:
        return {
            "total_deduplications": self._total_deduplications,
            "total_removed": self._total_removed,
            "average_removed_per_dedup": (
                self._total_removed / self._total_deduplications if self._total_deduplications else 0.0
            ),
        }


def create_detection_deduplicator(
    iou_threshold: float = 0.5,
    conf_threshold: float = 0.25,
    class_aware: bool = True,
    keep_highest_conf: bool = True,
    logger: Optional[logging.Logger] = None,
) -> DetectionDeduplicator:
    """Create a base detection deduplicator."""
    return DetectionDeduplicator(iou_threshold, conf_threshold, class_aware, keep_highest_conf, logger)


@dataclass
class DeduplicationConfig:
    """Configuration for time-aware dictionary detection deduplication."""

    iou_threshold: float = 0.5
    confidence_threshold: float = 0.3
    time_window: float = 1.0
    class_specific: bool = True
    keep_highest_confidence: bool = True

    def __post_init__(self) -> None:
        self.iou_threshold = _validate_unit_interval("iou_threshold", self.iou_threshold)
        self.confidence_threshold = _validate_unit_interval(
            "confidence_threshold", self.confidence_threshold
        )
        if isinstance(self.time_window, (bool, np.bool_)) or not isinstance(
            self.time_window, (int, float, np.number)
        ):
            raise TypeError("time_window must be a real number")
        self.time_window = float(self.time_window)
        if not np.isfinite(self.time_window) or self.time_window < 0.0:
            raise ValueError("time_window must be finite and non-negative")


@dataclass
class DetectionBox:
    """Normalized box used by the time-aware deduplicator."""

    bbox: List[float]
    confidence: float
    class_id: int
    class_name: str
    timestamp: float = field(default_factory=time.time)


class SmartDetectionDeduplicator:
    """Deduplicate dictionary detections using overlap, confidence, time, and class."""

    def __init__(
        self,
        config: Optional[DeduplicationConfig] = None,
        logger: Optional[logging.Logger] = None,
    ):
        self.logger = logger or logging.getLogger(__name__)
        self.config = config or DeduplicationConfig()
        self._total_detections = 0
        self._deduplicated_count = 0

    @staticmethod
    def calculate_iou(box1: List[float], box2: List[float]) -> float:
        return _calculate_iou(box1, box2)

    def deduplicate(
        self,
        detections: List[Dict[str, Any]],
        timestamp: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Deduplicate dictionary detections while preserving malformed entries."""
        if not detections:
            return []

        operation_timestamp = time.time() if timestamp is None else float(timestamp)
        if not np.isfinite(operation_timestamp):
            raise ValueError("timestamp must be finite")
        self._total_detections += len(detections)

        boxes: List[Tuple[int, DetectionBox]] = []
        passthrough_indices = set()
        for index, detection in enumerate(detections):
            bbox = next(
                (
                    detection[key]
                    for key in ("bbox", "box", "xyxy")
                    if key in detection and detection[key] is not None
                ),
                None,
            )
            normalized_box = _as_box_array(bbox)
            try:
                confidence = float(detection.get("confidence", 0.0))
                class_id = int(detection.get("class_id", 0))
                raw_timestamp = detection.get("timestamp", operation_timestamp)
                box_timestamp = operation_timestamp if raw_timestamp is None else float(raw_timestamp)
            except (TypeError, ValueError):
                passthrough_indices.add(index)
                continue
            if (
                normalized_box is None
                or not np.isfinite(confidence)
                or not np.isfinite(box_timestamp)
            ):
                passthrough_indices.add(index)
                continue
            boxes.append(
                (
                    index,
                    DetectionBox(
                        bbox=normalized_box[:4].tolist(),
                        confidence=confidence,
                        class_id=class_id,
                        class_name=str(detection.get("class_name", "unknown")),
                        timestamp=box_timestamp,
                    ),
                )
            )

        if self.config.class_specific:
            grouped: Dict[int, List[Tuple[int, DetectionBox]]] = defaultdict(list)
            for index, box in boxes:
                grouped[box.class_id].append((index, box))
            kept_indices = set(passthrough_indices)
            for group in grouped.values():
                kept_indices.update(self._deduplicate_group(group))
        else:
            kept_indices = set(self._deduplicate_group(boxes))
            kept_indices.update(passthrough_indices)

        result = [detections[index] for index in sorted(kept_indices)]
        self._deduplicated_count += len(detections) - len(result)
        return result

    def _deduplicate_group(self, group: List[Tuple[int, DetectionBox]]) -> List[int]:
        if not group:
            return []
        if self.config.keep_highest_confidence:
            group = sorted(group, key=lambda item: item[1].confidence, reverse=True)

        kept: List[Tuple[int, DetectionBox]] = []
        kept_indices: List[int] = []
        for index, box in group:
            redundant = False
            for _, kept_box in kept:
                if (
                    self.calculate_iou(box.bbox, kept_box.bbox) > self.config.iou_threshold
                    and abs(box.confidence - kept_box.confidence)
                    <= self.config.confidence_threshold
                    and abs(box.timestamp - kept_box.timestamp) <= self.config.time_window
                ):
                    redundant = True
                    break
            if not redundant:
                kept.append((index, box))
                kept_indices.append(index)
        return kept_indices

    def get_statistics(self) -> Dict[str, Any]:
        rate = self._deduplicated_count / self._total_detections if self._total_detections else 0.0
        return {
            "total_detections": self._total_detections,
            "deduplicated_count": self._deduplicated_count,
            "deduplication_rate": rate,
        }


def create_smart_detection_deduplicator(
    config: Optional[DeduplicationConfig] = None,
    logger: Optional[logging.Logger] = None,
) -> SmartDetectionDeduplicator:
    """Create a smart detection deduplicator."""
    return SmartDetectionDeduplicator(config=config, logger=logger)
