#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
向后兼容层
"""
import warnings
from .model_utils import UnifiedModelManager as UnifiedModelManager
from .model_utils import get_model_manager as get_model_manager

__all__ = ["UnifiedModelManager", "get_model_manager"]

warnings.warn(
    "unified_model_manager.py 已废弃，请直接从 yolov8.utils.model_utils 导入。",
    DeprecationWarning,
    stacklevel=2,
)
