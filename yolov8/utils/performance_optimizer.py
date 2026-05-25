#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
路径兼容垫片 — performance_optimizer
将 yolov8.utils.performance_optimizer 转发到 yolov8.utils.common.performance_optimizer
由架构师智能体维护 (2026-02-22)
"""
from yolov8.utils.common.performance_optimizer import (
    lru_cache_with_ttl,
    performance_monitor,
    batch_process,
    join_strings,
    FastLookup,
)

__all__ = [
    "lru_cache_with_ttl",
    "performance_monitor",
    "batch_process",
    "join_strings",
    "FastLookup",
]
