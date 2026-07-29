"""Public data contracts for detection analytics."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass(frozen=True)
class DetectionStats:
    """Aggregate detection statistics for a selected time range."""

    total_detections: int
    unique_classes: list[str]
    class_counts: dict[str, int]
    confidence_distribution: dict[str, int]
    time_range: tuple[datetime, datetime]
    average_confidence: float
    detection_rate: float


@dataclass(frozen=True)
class DetectionTrend:
    """Aligned time-series metrics and robust anomaly timestamps."""

    time_period: str
    total_detections: int
    class_trends: dict[str, list[int]]
    confidence_trend: list[float]
    anomaly_points: list[datetime]
    period_labels: list[str] = field(default_factory=list)


__all__ = ["DetectionStats", "DetectionTrend"]
