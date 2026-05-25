#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compatibility shim for the modular yolov8.utils.device package."""

from __future__ import annotations

from yolov8.utils.device import (  # noqa: F401
    DeviceDetector,
    DeviceManager,
    detect_device,
    get_device,
    get_device_performance_tips,
    get_gpu_ids,
    get_optimized_config_for_device,
)

__all__ = [
    "DeviceDetector",
    "DeviceManager",
    "detect_device",
    "get_device",
    "get_device_performance_tips",
    "get_gpu_ids",
    "get_optimized_config_for_device",
]


if __name__ == "__main__":
    device_type, recommended_config = detect_device()
    print(f"device={device_type}")
    print(f"recommended_config={recommended_config}")
