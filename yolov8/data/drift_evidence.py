"""Serializable evidence models for image distribution drift analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

import numpy as np

from yolov8.data.drift_metrics import CalibrationResult


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class DistributionEvidence:
    directory: str
    distribution: np.ndarray
    total_images: int
    sampled_images: int
    successful_images: int
    sampled_paths: tuple[str, ...]
    failures: tuple[dict[str, str], ...]
    feature_signature: str
    feature_vectors: tuple[np.ndarray, ...] = field(repr=False)
    created_at: str = field(default_factory=_utc_now)

    @property
    def failed_images(self) -> int:
        return self.sampled_images - self.successful_images

    @property
    def coverage(self) -> float:
        if self.sampled_images <= 0:
            return 0.0
        return self.successful_images / self.sampled_images

    def to_dict(self, *, include_distribution: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "directory": self.directory,
            "total_images": self.total_images,
            "sampled_images": self.sampled_images,
            "successful_images": self.successful_images,
            "failed_images": self.failed_images,
            "coverage": self.coverage,
            "sampled_paths": list(self.sampled_paths),
            "failures": [dict(item) for item in self.failures],
            "feature_signature": self.feature_signature,
            "created_at": self.created_at,
        }
        if include_distribution:
            payload["distribution"] = self.distribution.tolist()
        return payload


@dataclass
class DriftComparison:
    source: DistributionEvidence
    target: DistributionEvidence
    metrics: dict[str, float]
    primary_metric: str
    calibration: CalibrationResult
    status: str
    level: str
    assessment: str
    comparison_id: str = field(default_factory=lambda: f"drift_{uuid4().hex}")
    created_at: str = field(default_factory=_utc_now)
    report_path: str = ""
    alert: dict[str, Any] = field(default_factory=dict)
    retrain: dict[str, Any] = field(default_factory=dict)

    @property
    def primary_value(self) -> float:
        return float(self.metrics[self.primary_metric])

    @property
    def drift_detected(self) -> bool:
        return self.status == "ok" and self.level in {"moderate", "severe"}

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 2,
            "comparison_id": self.comparison_id,
            "created_at": self.created_at,
            "status": self.status,
            "level": self.level,
            "drift_detected": self.drift_detected,
            "drift_assessment": self.assessment,
            "source": self.source.directory,
            "target": self.target.directory,
            "source_evidence": self.source.to_dict(),
            "target_evidence": self.target.to_dict(),
            "metrics": dict(self.metrics),
            "primary_metric": self.primary_metric,
            "primary_value": self.primary_value,
            "jensen_shannon_distance": self.metrics["jensen_shannon_distance"],
            "kl_divergence": self.metrics["kl_divergence"],
            "warning_threshold": self.calibration.warning_threshold,
            "severe_threshold": self.calibration.severe_threshold,
            "threshold_source": self.calibration.source,
            "calibration": self.calibration.to_dict(),
            "report_path": self.report_path,
            "alert": dict(self.alert),
            "retrain": dict(self.retrain),
        }


__all__ = ["DistributionEvidence", "DriftComparison"]
