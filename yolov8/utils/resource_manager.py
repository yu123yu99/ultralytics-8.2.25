#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
路径兼容垫片 — resource_manager
将 yolov8.utils.resource_manager 转发到实际位置 yolov8.utils.system.resource_manager
由架构师智能体维护 (2026-02-22)
"""
from yolov8.utils.system.resource_manager import (
    ResourceManager,
    ResourceMonitor,
    ResourceStats,
    ResourceThresholds,
    FileManager,
    GPUMemoryManager,
    get_resource_manager,
    managed_file,
    managed_gpu_memory,
    trigger_cleanup,
    start_resource_monitoring,
    stop_resource_monitoring,
)

__all__ = [
    "ResourceManager",
    "ResourceMonitor",
    "ResourceStats",
    "ResourceThresholds",
    "FileManager",
    "GPUMemoryManager",
    "get_resource_manager",
    "managed_file",
    "managed_gpu_memory",
    "trigger_cleanup",
    "start_resource_monitoring",
    "stop_resource_monitoring",
]
