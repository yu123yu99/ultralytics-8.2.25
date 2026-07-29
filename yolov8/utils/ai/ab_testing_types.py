"""Public data contracts for model A/B testing."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class TestStatus(Enum):
    """Lifecycle state of an A/B test."""

    RUNNING = "running"
    COMPLETING = "completing"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class ModelVariant:
    """One model participating in an A/B test."""

    model_id: str
    model_path: str
    weight: float = 0.5
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TestMetrics:
    """Runtime metrics collected for one model variant."""

    model_id: str
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    avg_inference_time: float = 0.0
    avg_confidence: float = 0.0
    total_detections: int = 0
    error_rate: float = 0.0
    p50_inference_time: float = 0.0
    p95_inference_time: float = 0.0
    p99_inference_time: float = 0.0
    inference_times: deque[float] = field(default_factory=deque, repr=False)
    confidences: deque[float] = field(default_factory=deque, repr=False)
    timestamps: deque[float] = field(default_factory=deque, repr=False)

    def as_dict(self) -> dict[str, int | float]:
        return {
            "total_requests": self.total_requests,
            "successful_requests": self.successful_requests,
            "failed_requests": self.failed_requests,
            "avg_inference_time": self.avg_inference_time,
            "avg_confidence": self.avg_confidence,
            "total_detections": self.total_detections,
            "error_rate": self.error_rate,
            "p50_inference_time": self.p50_inference_time,
            "p95_inference_time": self.p95_inference_time,
            "p99_inference_time": self.p99_inference_time,
        }


@dataclass
class ABTestConfig:
    """Validated runtime configuration for one A/B test."""

    test_id: str
    model_variants: list[ModelVariant]
    duration: float | None = None
    min_requests: int = 100
    success_metric: str = "avg_inference_time"
    success_threshold: float = 0.1
    auto_switch: bool = True


@dataclass
class ABTestResult:
    """Result returned by the offline two-model compatibility API."""

    winner: str
    confidence: float
    test_id: str
    metrics: dict[str, Any] = field(default_factory=dict)
    evaluation_criteria: str = "speed"


__all__ = [
    "ABTestConfig",
    "ABTestResult",
    "ModelVariant",
    "TestMetrics",
    "TestStatus",
]
