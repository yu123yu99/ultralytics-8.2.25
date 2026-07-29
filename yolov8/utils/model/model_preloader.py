#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
向后兼容层
"""
import warnings
from .model_utils import ModelPreloader as ModelPreloader
from .model_utils import get_model_preloader as get_preloader

__all__ = ["ModelPreloader", "get_preloader"]

warnings.warn(
    "model_preloader.py 已废弃，请直接从 yolov8.utils.model_utils 导入。",
    DeprecationWarning,
    stacklevel=2,
)
