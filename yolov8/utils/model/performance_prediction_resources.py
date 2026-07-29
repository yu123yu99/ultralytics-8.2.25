"""Model artifact, inference, memory, disk, and cost estimates."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .performance_prediction_config import PerformancePredictionSettings


class ResourceEstimator:
    """Calculate resource estimates without conflating their units."""

    def __init__(self, settings: PerformancePredictionSettings) -> None:
        self.settings = settings

    def predict_model_size(
        self,
        profile_name: str,
        input_size: int,
        artifact: Path | None,
    ) -> dict[str, Any]:
        profile = self.settings.model_profiles[profile_name]
        if artifact is not None and artifact.is_file():
            size_mb = artifact.stat().st_size / (1024.0**2)
            source = "model_artifact"
        else:
            size_mb = profile.weights_size_mb
            source = "configured_profile"
        return {
            "size_mb": size_mb,
            "size_gb": size_mb / 1024.0,
            "base_size": profile.weights_size_mb,
            "model_size": profile_name,
            "input_size": input_size,
            "source": source,
            "input_size_affects_weights": False,
        }

    def predict_inference_speed(
        self,
        profile_name: str,
        device: str,
        input_size: int,
        batch_size: int,
    ) -> dict[str, Any]:
        profile = self.settings.model_profiles[profile_name]
        input_scale = (
            input_size / self.settings.reference_input_size
        ) ** 2
        batch_scale = batch_size**self.settings.batch_efficiency_exponent
        batch_latency = (
            profile.inference_batch_latency_ms[device]
            * input_scale
            * batch_scale
        )
        throughput = batch_size * 1000.0 / batch_latency
        return {
            "fps": throughput,
            "latency_ms": batch_latency / batch_size,
            "batch_latency_ms": batch_latency,
            "throughput_images_per_second": throughput,
            "device": device,
            "model_size": profile_name,
            "input_size": input_size,
            "batch_size": batch_size,
            "source": "configured_profile",
        }

    def estimate_cost(
        self,
        training_prediction: dict[str, Any],
    ) -> dict[str, Any]:
        device = training_prediction["device"]
        hours = training_prediction["total_hours"]
        hourly_rate = self.settings.hourly_cost_usd[device]
        return {
            "estimated_hours": hours,
            "hourly_rate": hourly_rate,
            "estimated_cost_usd": hours * hourly_rate,
            "currency": self.settings.cost_currency,
            "source": training_prediction["source"],
        }

    def recommend_gpu(self, memory_gb: float, device: str) -> str:
        if device != "cuda":
            return self.settings.gpu_not_required_label
        for tier in self.settings.gpu_tiers:
            if memory_gb <= tier.capacity_gb:
                return tier.label
        return self.settings.gpu_overflow_label

    def predict_requirements(
        self,
        request: dict[str, Any],
        model_size_result: dict[str, Any],
        training_prediction: dict[str, Any],
    ) -> dict[str, Any]:
        profile = self.settings.model_profiles[request["model_size"]]
        variable_fraction = 1.0 - self.settings.memory_fixed_fraction
        batch_ratio = request["batch_size"] / self.settings.reference_batch_size
        input_ratio = (
            request["input_size"] / self.settings.reference_input_size
        ) ** 2
        working_memory = profile.gpu_memory_gb_at_reference_batch * (
            self.settings.memory_fixed_fraction
            + variable_fraction * batch_ratio * input_ratio
        )
        gpu_memory = working_memory if request["device"] == "cuda" else 0.0
        cpu_memory = working_memory * self.settings.cpu_memory_multiplier

        periodic_checkpoints = (
            request["epochs"] // self.settings.checkpoint_interval_epochs
        )
        checkpoint_count = (
            periodic_checkpoints + self.settings.extra_checkpoint_count
        )
        disk_space = (
            model_size_result["size_mb"] * checkpoint_count / 1024.0
            + self.settings.log_space_gb
        )
        return {
            "gpu_memory_gb": gpu_memory,
            "cpu_memory_gb": cpu_memory,
            "disk_space_gb": disk_space,
            "checkpoint_count": checkpoint_count,
            "recommended_gpu": self.recommend_gpu(
                gpu_memory,
                request["device"],
            ),
            "estimated_cost": self.estimate_cost(training_prediction),
            "source": "configured_profile",
        }


__all__ = ["ResourceEstimator"]
