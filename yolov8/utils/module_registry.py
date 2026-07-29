#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
路径兼容垫片 — module_registry
将 yolov8.utils.module_registry 转发到实际位置 yolov8.utils.model.module_registry
由架构师智能体维护 (2026-02-22)
"""

from yolov8.utils.model.module_registry import (
    ModuleRegistry,
    ModuleAnalyzer,
    ModuleInfo,
    FunctionInfo,
    DuplicationReport,
    ConsolidationSuggestion,
    ModuleAnalysisError,
    ModuleNameCollisionError,
    ModuleRegistrySettings,
    ModuleScanError,
)

__all__ = [
    "ModuleRegistry",
    "ModuleAnalyzer",
    "ModuleInfo",
    "FunctionInfo",
    "DuplicationReport",
    "ConsolidationSuggestion",
    "ModuleAnalysisError",
    "ModuleNameCollisionError",
    "ModuleRegistrySettings",
    "ModuleScanError",
]
