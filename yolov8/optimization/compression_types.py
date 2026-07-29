#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型压缩相关类型定义（从 compression_pipeline.py 抽离）
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class CompressionMethod(Enum):
    """压缩方法枚举"""

    QUANTIZATION = "quantization"
    PRUNING = "pruning"
    DISTILLATION = "distillation"
    KNOWLEDGE_DISTILLATION = "knowledge_distillation"


@dataclass
class CompressionStage:
    """压缩阶段"""

    stage: int
    method: CompressionMethod
    config: Dict[str, Any]
    model_path: str
    metrics_before: Dict[str, float]
    metrics_after: Dict[str, float]
    compression_ratio: float
    accuracy_drop: float
    time_taken: float


@dataclass
class CompressionPipelineConfig:
    """Validated compression pipeline configuration."""

    target_size_mb: Optional[float] = None
    target_compression_ratio: Optional[float] = None
    min_accuracy: float = 0.0
    methods: List[CompressionMethod] = field(
        default_factory=lambda: [
            CompressionMethod.PRUNING,
            CompressionMethod.QUANTIZATION,
        ]
    )
    quantization_config: Dict[str, Any] = field(
        default_factory=lambda: {
            "type": "int8",
            "imgsz": 640,
            "calibration_samples": 32,
        }
    )
    pruning_config: Dict[str, Any] = field(
        default_factory=lambda: {
            "ratio": 0.02,
            "type": "structured",
            "method": "l1",
        }
    )
    distillation_config: Dict[str, Any] = field(
        default_factory=lambda: {"temperature": 4.0, "alpha": 0.5, "beta": 0.5}
    )
    evaluation_config: Dict[str, Any] = field(
        default_factory=lambda: {
            "imgsz": 640,
            "batch": 16,
            "workers": 0,
            "device": "auto",
            "conf_threshold": 0.001,
            "iou_threshold": 0.6,
            "plots": False,
        }
    )
    output_root: str = "runs/compression"
    continue_on_stage_error: bool = True
    copy_artifacts_to_output: bool = True
    shutdown_timeout_ms: int = 3000

    def __post_init__(self) -> None:
        self.methods = [
            method
            if isinstance(method, CompressionMethod)
            else CompressionMethod(str(method))
            for method in self.methods
        ]
        if not self.methods:
            raise ValueError("compression methods must not be empty")
        if len(set(self.methods)) != len(self.methods):
            raise ValueError("compression methods must not contain duplicates")

        self.target_size_mb = _optional_positive_float(
            self.target_size_mb,
            "target_size_mb",
        )
        self.target_compression_ratio = _optional_unit_float(
            self.target_compression_ratio,
            "target_compression_ratio",
        )
        self.min_accuracy = _unit_float(self.min_accuracy, "min_accuracy")
        self.quantization_config = dict(self.quantization_config)
        self.pruning_config = dict(self.pruning_config)
        self.distillation_config = dict(self.distillation_config)
        self.evaluation_config = dict(self.evaluation_config)

        quant_type = _choice(
            self.quantization_config.get("type"),
            "quantization.type",
            {"int8", "fp16"},
        )
        quant_imgsz = _positive_int(
            self.quantization_config.get("imgsz"),
            "quantization.imgsz",
        )
        calibration_samples = _positive_int(
            self.quantization_config.get("calibration_samples"),
            "quantization.calibration_samples",
        )
        self.quantization_config.update(
            type=quant_type,
            imgsz=quant_imgsz,
            calibration_samples=calibration_samples,
        )

        pruning_ratio = _open_unit_float(
            self.pruning_config.get("ratio"),
            "pruning.ratio",
        )
        pruning_type = _choice(
            self.pruning_config.get("type"),
            "pruning.type",
            {"structured"},
        )
        pruning_method = _choice(
            self.pruning_config.get("method"),
            "pruning.method",
            {"l1", "l2", "random"},
        )
        self.pruning_config.update(
            ratio=pruning_ratio,
            type=pruning_type,
            method=pruning_method,
        )

        self.evaluation_config = _validate_evaluation_config(
            self.evaluation_config
        )
        if not isinstance(self.output_root, str) or not self.output_root.strip():
            raise ValueError("output_root must be a non-empty string")
        self.output_root = self.output_root.strip()
        if not isinstance(self.continue_on_stage_error, bool):
            raise ValueError("continue_on_stage_error must be a boolean")
        if not isinstance(self.copy_artifacts_to_output, bool):
            raise ValueError("copy_artifacts_to_output must be a boolean")
        self.shutdown_timeout_ms = _positive_int(
            self.shutdown_timeout_ms,
            "shutdown_timeout_ms",
        )


def _number(value: Any, key: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{key} must be a finite number")
    return number


def _unit_float(value: Any, key: str) -> float:
    number = _number(value, key)
    if not 0.0 <= number <= 1.0:
        raise ValueError(f"{key} must be between 0 and 1")
    return number


def _open_unit_float(value: Any, key: str) -> float:
    number = _number(value, key)
    if not 0.0 < number < 1.0:
        raise ValueError(f"{key} must be greater than 0 and less than 1")
    return number


def _optional_unit_float(value: Any, key: str) -> Optional[float]:
    return None if value is None else _unit_float(value, key)


def _optional_positive_float(value: Any, key: str) -> Optional[float]:
    if value is None:
        return None
    number = _number(value, key)
    if number <= 0:
        raise ValueError(f"{key} must be greater than 0")
    return number


def _positive_int(value: Any, key: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{key} must be a positive integer")
    return value


def _non_negative_int(value: Any, key: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{key} must be a non-negative integer")
    return value


def _choice(value: Any, key: str, choices: set[str]) -> str:
    if not isinstance(value, str) or value.strip().lower() not in choices:
        allowed = ", ".join(sorted(choices))
        raise ValueError(f"{key} must be one of: {allowed}")
    return value.strip().lower()


def _validate_evaluation_config(config: Dict[str, Any]) -> Dict[str, Any]:
    required = {
        "imgsz",
        "batch",
        "workers",
        "device",
        "conf_threshold",
        "iou_threshold",
        "plots",
    }
    missing = sorted(required.difference(config))
    if missing:
        raise ValueError(
            "evaluation configuration is missing: " + ", ".join(missing)
        )
    device = config["device"]
    if not isinstance(device, str) or not device.strip():
        raise ValueError("evaluation.device must be a non-empty string")
    plots = config["plots"]
    if not isinstance(plots, bool):
        raise ValueError("evaluation.plots must be a boolean")
    return {
        "imgsz": _positive_int(config["imgsz"], "evaluation.imgsz"),
        "batch": _positive_int(config["batch"], "evaluation.batch"),
        "workers": _non_negative_int(
            config["workers"],
            "evaluation.workers",
        ),
        "device": device.strip(),
        "conf_threshold": _unit_float(
            config["conf_threshold"],
            "evaluation.conf_threshold",
        ),
        "iou_threshold": _unit_float(
            config["iou_threshold"],
            "evaluation.iou_threshold",
        ),
        "plots": plots,
    }


__all__ = ["CompressionMethod", "CompressionStage", "CompressionPipelineConfig"]
