#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
路径兼容垫片 — auto_ml_pipeline
将 yolov8.utils.auto_ml_pipeline 转发到 yolov8.utils.ai.auto_ml_pipeline
由架构师智能体维护 (2026-02-22)
"""

from yolov8.utils.ai.auto_ml_pipeline import (
    AutoMLPipeline,
    PipelineConfig,
    PipelineStage,
    create_auto_ml_pipeline,
)

__all__ = [
    "AutoMLPipeline",
    "PipelineConfig",
    "PipelineStage",
    "create_auto_ml_pipeline",
]
