#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
路径兼容垫片 — input_validator
将 yolov8.utils.input_validator 转发到实际位置 yolov8.utils.data.input_validator
由架构师智能体维护 (2026-02-22)
"""

from yolov8.utils.data.input_validator import (
    InputValidator,
    create_input_validator
)

__all__ = [
    "InputValidator",
    "create_input_validator"
]
