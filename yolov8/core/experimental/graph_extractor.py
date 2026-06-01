#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Scene graph extraction helpers.

Maps visual detections to semantic triplets while tolerating partial or noisy
detector payloads from experimental pipelines.
"""

from typing import Any, Dict, List, Tuple

import numpy as np


def _coerce_box(box: Any) -> Tuple[float, float, float, float] | None:
    try:
        values = [float(v) for v in box]
    except (OverflowError, TypeError, ValueError):
        return None
    if len(values) != 4 or not all(np.isfinite(values)):
        return None
    x1, x2 = sorted((values[0], values[2]))
    y1, y2 = sorted((values[1], values[3]))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _coerce_frame_size(frame_size: Any) -> Tuple[float, float] | None:
    try:
        height, width = [float(v) for v in frame_size]
    except (OverflowError, TypeError, ValueError):
        return None
    if not np.isfinite(height) or not np.isfinite(width):
        return None
    if height <= 0.0 or width <= 0.0:
        return None
    return height, width


def _coerce_name(value: Any) -> str:
    text = str(value).strip() if value is not None else ""
    return text or "unknown"


def _coerce_attributes(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, (list, tuple, set, frozenset)):
        values = list(value)
    else:
        values = [value]
    return [str(item).strip() for item in values if str(item).strip()]


def _iter_detection_dicts(detections: Any) -> List[Dict[str, Any]]:
    if not isinstance(detections, (list, tuple)):
        return []
    return [item for item in detections if isinstance(item, dict)]


def _coerce_track_id(value: Any, fallback: int) -> int:
    try:
        number = int(float(value))
    except (OverflowError, TypeError, ValueError):
        return fallback
    return number


class SceneGraphExtractor:
    """Visual entity to semantic relation extractor."""

    def __init__(self):
        self.active_entities: Dict[int, Dict[str, Any]] = {}

    def extract_triplets(
        self,
        detections: List[Dict[str, Any]],
        frame_size: Tuple[int, int],
    ) -> List[Tuple[str, str, str]]:
        """Extract (subject, predicate, object) triplets from detections."""
        frame = _coerce_frame_size(frame_size)
        if frame is None:
            return []

        triplets = []
        _height, width = frame
        valid_entities = []

        for detection in _iter_detection_dicts(detections):
            name = _coerce_name(detection.get("name", "unknown"))
            box = _coerce_box(detection.get("box", [0, 0, 0, 0]))
            for attr in _coerce_attributes(detection.get("attributes")):
                triplets.append((name, "has_status", attr))
            if box is not None:
                valid_entities.append((name, box))

        for i, (name1, box1) in enumerate(valid_entities):
            for j, (name2, box2) in enumerate(valid_entities):
                if i == j:
                    continue

                c1 = ((box1[0] + box1[2]) / 2, (box1[1] + box1[3]) / 2)
                c2 = ((box2[0] + box2[2]) / 2, (box2[1] + box2[3]) / 2)
                dist = np.sqrt((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2)

                if dist < (width * 0.1):
                    triplets.append((name1, "is_near", name2))

                if box1[3] < box2[1]:
                    triplets.append((name1, "is_above", name2))

        return sorted(set(triplets))

    def update_entity_tracking(self, detections: List[Dict[str, Any]]):
        """Update the current lightweight tracked-entity snapshot."""
        entities: Dict[int, Dict[str, Any]] = {}
        for index, detection in enumerate(_iter_detection_dicts(detections)):
            box = _coerce_box(detection.get("box"))
            if box is None:
                continue
            track_id = _coerce_track_id(
                detection.get("track_id", detection.get("id")),
                index,
            )
            entities[track_id] = {
                "name": _coerce_name(detection.get("name")),
                "box": box,
                "attributes": _coerce_attributes(detection.get("attributes")),
            }
        self.active_entities = entities
        return self.active_entities
