"""Input normalization and reusable statistics for detection analytics."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from numbers import Integral, Real
from statistics import fmean, median, pstdev
from typing import Any


@dataclass(frozen=True, slots=True)
class DetectionRecord:
    source_index: int
    class_label: str | int | float | None
    confidence: float | None
    bbox: tuple[float, float, float, float] | None
    timestamp: float | None

    @property
    def bbox_area(self) -> float | None:
        if self.bbox is None:
            return None
        x1, y1, x2, y2 = self.bbox
        return (x2 - x1) * (y2 - y1)

    @property
    def bbox_center(self) -> tuple[float, float] | None:
        if self.bbox is None:
            return None
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def _native_scalar(value: Any) -> Any:
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return item()
        except (TypeError, ValueError):
            return value
    return value


def _finite_number(value: Any, field: str, index: int) -> float:
    value = _native_scalar(value)
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"results[{index}].{field} must be a finite number")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise ValueError(f"results[{index}].{field} must be finite")
    return normalized


def _class_label(value: Any, index: int) -> str | int | float:
    value = _native_scalar(value)
    if isinstance(value, bool) or not isinstance(value, (str, Integral, Real)):
        raise TypeError(
            f"results[{index}].class must be a string or finite number"
        )
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f"results[{index}].class must not be empty")
        return value
    if isinstance(value, Integral):
        return int(value)
    normalized = float(value)
    if not math.isfinite(normalized):
        raise ValueError(f"results[{index}].class must be finite")
    return normalized


def _bbox(value: Any, index: int) -> tuple[float, float, float, float]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"results[{index}].bbox must be a four-value sequence")
    if len(value) != 4:
        raise ValueError(f"results[{index}].bbox must contain four values")
    normalized = tuple(
        _finite_number(item, f"bbox[{position}]", index)
        for position, item in enumerate(value)
    )
    x1, y1, x2, y2 = normalized
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"results[{index}].bbox must have positive width and height")
    return normalized


def _timestamp(value: Any, index: int) -> float:
    value = _native_scalar(value)
    if isinstance(value, datetime):
        normalized = value.timestamp()
        if not math.isfinite(normalized):
            raise ValueError(f"results[{index}].timestamp must be finite")
        return normalized
    return _finite_number(value, "timestamp", index)


def normalize_detection_results(results: Any) -> list[DetectionRecord]:
    if isinstance(results, (str, bytes)) or not isinstance(results, Sequence):
        raise TypeError("results must be a sequence of mappings")

    records: list[DetectionRecord] = []
    for index, item in enumerate(results):
        if not isinstance(item, Mapping):
            raise TypeError(f"results[{index}] must be a mapping")

        confidence = None
        if "confidence" in item:
            confidence = _finite_number(item["confidence"], "confidence", index)
            if not 0.0 <= confidence <= 1.0:
                raise ValueError(
                    f"results[{index}].confidence must be between 0 and 1"
                )

        records.append(
            DetectionRecord(
                source_index=index,
                class_label=(
                    _class_label(item["class"], index) if "class" in item else None
                ),
                confidence=confidence,
                bbox=_bbox(item["bbox"], index) if "bbox" in item else None,
                timestamp=(
                    _timestamp(item["timestamp"], index)
                    if "timestamp" in item
                    else None
                ),
            )
        )
    return records


def describe(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "median": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": float(fmean(values)),
        "median": float(median(values)),
        "std": float(pstdev(values)),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def histogram(values: Sequence[float], edges: Sequence[float]) -> list[int]:
    counts = [0] * (len(edges) - 1)
    for value in values:
        for index, (left, right) in enumerate(zip(edges, edges[1:])):
            if left <= value < right or index == len(counts) - 1 and value == right:
                counts[index] += 1
                break
    return counts


__all__ = [
    "DetectionRecord",
    "describe",
    "histogram",
    "normalize_detection_results",
]
