#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Backward-compatible import path for the real performance tracker."""

from yolov8.utils.model_performance_tracker import (
    ModelPerformanceTracker,
    PerformanceMetrics,
    create_performance_tracker,
)

__all__ = [
    "ModelPerformanceTracker",
    "PerformanceMetrics",
    "create_performance_tracker",
]
