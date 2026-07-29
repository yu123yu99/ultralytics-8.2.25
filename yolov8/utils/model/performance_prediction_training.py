"""Training-time estimation from configured baselines and completed runs."""

from __future__ import annotations

import math
import time
from typing import Any, Callable

from .performance_prediction_config import PerformancePredictionSettings
from .performance_prediction_history import (
    PerformanceHistoryStore,
    TrainingRunRecord,
)


class TrainingTimeEstimator:
    """Estimate training duration and disclose calibration evidence."""

    def __init__(
        self,
        settings: PerformancePredictionSettings,
        history: PerformanceHistoryStore,
        clock: Callable[[], float],
    ) -> None:
        self.settings = settings
        self.history = history
        self.clock = clock

    def _baseline_seconds_per_batch(
        self,
        request: dict[str, Any],
    ) -> float:
        profile = self.settings.model_profiles[request["model_size"]]
        batch_scale = (
            request["batch_size"] / self.settings.reference_batch_size
        ) ** self.settings.batch_efficiency_exponent
        input_scale = (
            request["input_size"] / self.settings.reference_input_size
        ) ** 2
        return (
            profile.training_seconds_per_batch[request["device"]]
            * batch_scale
            * input_scale
        )

    def _history_distance(
        self,
        record: TrainingRunRecord,
        request: dict[str, Any],
    ) -> float:
        weights = self.settings.history_distance_weights
        return (
            abs(math.log(record.dataset_size / request["dataset_size"]))
            * weights["dataset_size"]
            + abs(math.log(record.batch_size / request["batch_size"]))
            * weights["batch_size"]
            + abs(math.log(record.input_size / request["input_size"]))
            * weights["input_size"]
            + (
                0.0
                if record.model_size == request["model_size"]
                else weights["model_mismatch"]
            )
            + (
                0.0
                if record.device == request["device"]
                else weights["device_mismatch"]
            )
        )

    def _adjusted_history_seconds_per_batch(
        self,
        record: TrainingRunRecord,
        request: dict[str, Any],
    ) -> float:
        record_batches = math.ceil(record.dataset_size / record.batch_size)
        observed = record.total_seconds / (record.epochs * record_batches)
        record_profile = self.settings.model_profiles[record.model_size]
        target_profile = self.settings.model_profiles[request["model_size"]]
        profile_scale = (
            target_profile.training_seconds_per_batch[request["device"]]
            / record_profile.training_seconds_per_batch[record.device]
        )
        batch_scale = (
            request["batch_size"] / record.batch_size
        ) ** self.settings.batch_efficiency_exponent
        input_scale = (request["input_size"] / record.input_size) ** 2
        return observed * profile_scale * batch_scale * input_scale

    def _history_estimate(
        self,
        request: dict[str, Any],
    ) -> tuple[float | None, int, float | None]:
        candidates = [
            record
            for record in self.history.records
            if record.model_size in self.settings.model_profiles
            and record.device in self.settings.supported_devices
        ]
        candidates.sort(key=lambda record: self._history_distance(record, request))
        selected = candidates[: self.settings.history_nearest_neighbors]
        if not selected:
            return None, 0, None

        estimates = [
            self._adjusted_history_seconds_per_batch(record, request)
            for record in selected
        ]
        weights = [
            1.0
            / (
                self._history_distance(record, request)
                + self.settings.history_distance_floor
            )
            for record in selected
        ]
        total_weight = sum(weights)
        estimate = sum(
            value * weight for value, weight in zip(estimates, weights)
        ) / total_weight
        variance = sum(
            weight * (value - estimate) ** 2
            for value, weight in zip(estimates, weights)
        ) / total_weight
        relative_uncertainty = math.sqrt(variance) / estimate if estimate > 0 else None
        return estimate, len(selected), relative_uncertainty

    def predict(self, request: dict[str, Any]) -> dict[str, Any]:
        baseline = self._baseline_seconds_per_batch(request)
        history_estimate, history_samples, uncertainty = self._history_estimate(
            request
        )
        if history_estimate is None:
            seconds_per_batch = baseline
            history_weight = 0.0
            source = "configured_baseline"
        else:
            history_weight = min(
                self.settings.maximum_history_weight,
                self.settings.maximum_history_weight
                * history_samples
                / self.settings.high_confidence_samples,
            )
            seconds_per_batch = (
                baseline * (1.0 - history_weight)
                + history_estimate * history_weight
            )
            source = "history_blend"

        if history_samples >= self.settings.high_confidence_samples:
            confidence = "high"
        elif history_samples >= self.settings.medium_confidence_samples:
            confidence = "medium"
        else:
            confidence = "low"

        batches_per_epoch = math.ceil(
            request["dataset_size"] / request["batch_size"]
        )
        time_per_epoch = seconds_per_batch * batches_per_epoch
        total_seconds = time_per_epoch * request["epochs"]
        return {
            "total_seconds": total_seconds,
            "total_hours": total_seconds / 3600.0,
            "total_minutes": total_seconds / 60.0,
            "time_per_epoch": time_per_epoch,
            "seconds_per_batch": seconds_per_batch,
            "batches_per_epoch": batches_per_epoch,
            "estimated_completion": time.strftime(
                "%Y-%m-%d %H:%M:%S",
                time.localtime(self.clock() + total_seconds),
            ),
            "confidence": confidence,
            "source": source,
            "history_samples_used": history_samples,
            "history_weight": history_weight,
            "relative_uncertainty": uncertainty,
            "baseline_seconds_per_batch": baseline,
            **request,
        }


__all__ = ["TrainingTimeEstimator"]
