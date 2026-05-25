#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型压缩相关类型定义（从 compression_pipeline.py 抽离）
"""

from __future__ import annotations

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
    """压缩管道配置"""

    target_size_mb: Optional[float] = None  # 目标模型大小（MB）
    target_compression_ratio: Optional[float] = None  # 目标压缩比例
    min_accuracy: float = 0.7  # 最小可接受精度
    methods: List[CompressionMethod] = field(
        default_factory=lambda: [CompressionMethod.QUANTIZATION, CompressionMethod.PRUNING]
    )
    quantization_config: Dict[str, Any] = field(default_factory=lambda: {"type": "int8", "imgsz": 640})
    pruning_config: Dict[str, Any] = field(default_factory=lambda: {"ratio": 0.2, "method": "l1"})
    distillation_config: Dict[str, Any] = field(
        default_factory=lambda: {"temperature": 4.0, "alpha": 0.5, "beta": 0.5}
    )


__all__ = ["CompressionMethod", "CompressionStage", "CompressionPipelineConfig"]

