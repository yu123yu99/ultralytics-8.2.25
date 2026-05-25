#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
路径兼容垫片 — resource_context
将 yolov8.utils.resource_context 转发到 yolov8.utils.system.resource_context
由架构师智能体维护 (2026-02-22)
"""

from yolov8.utils.system.resource_context import (
    ModelContext,
    VideoContext,
    FileContext,
    MemoryOrchestrator,
    with_model,
)

__all__ = [
    "ModelContext",
    "VideoContext",
    "FileContext",
    "MemoryOrchestrator",
    "with_model",
]
