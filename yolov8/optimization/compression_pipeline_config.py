"""Global configuration loader for the model-compression pipeline."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from yolov8.optimization.compression_types import (
    CompressionMethod,
    CompressionPipelineConfig,
)


_MISSING = object()


def _required(config: Any, key: str) -> Any:
    try:
        value = config.get(key, _MISSING)
    except TypeError:
        value = config.get(key, default=_MISSING)
    if value is _MISSING:
        raise KeyError(f"Missing required configuration value: {key}")
    return value


def load_compression_pipeline_config(
    config: Any = None,
) -> CompressionPipelineConfig:
    if config is None:
        from yolov8.utils.common.env_config import get_config_manager

        config = get_config_manager()

    prefix = "compression_pipeline"
    section = _required(config, prefix)
    if not isinstance(section, Mapping):
        raise ValueError("compression_pipeline must be a mapping")
    raw_methods = _required(section, "methods")
    if not isinstance(raw_methods, list):
        raise ValueError("compression_pipeline.methods must be a list")
    quantization = _required(section, "quantization")
    pruning = _required(section, "pruning")
    distillation = _required(section, "distillation")
    evaluation = _required(section, "evaluation")
    for key, value in (
        ("quantization", quantization),
        ("pruning", pruning),
        ("distillation", distillation),
        ("evaluation", evaluation),
    ):
        if not isinstance(value, Mapping):
            raise ValueError(f"compression_pipeline.{key} must be a mapping")

    return CompressionPipelineConfig(
        target_size_mb=_required(section, "target_size_mb"),
        target_compression_ratio=_required(
            section,
            "target_compression_ratio",
        ),
        min_accuracy=_required(section, "min_accuracy"),
        methods=[CompressionMethod(str(method)) for method in raw_methods],
        quantization_config={
            "type": _required(quantization, "type"),
            "imgsz": _required(quantization, "imgsz"),
            "calibration_samples": _required(
                quantization,
                "calibration_samples",
            ),
        },
        pruning_config={
            "ratio": _required(pruning, "ratio"),
            "type": _required(pruning, "type"),
            "method": _required(pruning, "method"),
        },
        distillation_config={
            "temperature": _required(distillation, "temperature"),
            "alpha": _required(distillation, "alpha"),
            "beta": _required(distillation, "beta"),
        },
        evaluation_config={
            "imgsz": _required(evaluation, "imgsz"),
            "batch": _required(evaluation, "batch"),
            "workers": _required(evaluation, "workers"),
            "device": _required(evaluation, "device"),
            "conf_threshold": _required(evaluation, "conf_threshold"),
            "iou_threshold": _required(evaluation, "iou_threshold"),
            "plots": _required(evaluation, "plots"),
        },
        output_root=_required(section, "output_root"),
        continue_on_stage_error=_required(
            section,
            "continue_on_stage_error",
        ),
        copy_artifacts_to_output=_required(
            section,
            "copy_artifacts_to_output",
        ),
        shutdown_timeout_ms=_required(
            section,
            "shutdown_timeout_ms",
        ),
    )


__all__ = ["load_compression_pipeline_config"]
