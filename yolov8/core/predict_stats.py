#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
路径兼容垫片 — predict_stats
将 yolov8.core.predict_stats 转发到 yolov8.core.experimental.predict_stats
由架构师智能体维护 (2026-02-22)
"""

from yolov8.core.experimental.predict_stats import (
    update_prediction_stat,
    get_prediction_stats_snapshot,
    get_statistics,
    reset_prediction_stats
)

__all__ = [
    "update_prediction_stat",
    "get_prediction_stats_snapshot",
    "get_statistics",
    "reset_prediction_stats"
]
