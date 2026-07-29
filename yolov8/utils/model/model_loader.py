#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
向后兼容层
"""
import warnings
from .model_utils import ModelLoader as ModelLoader
from .model_utils import load_model as load_model

__all__ = ["ModelLoader", "load_model"]

warnings.warn(
    "model_loader.py 已废弃，请直接从 yolov8.utils.model_utils 导入。",
    DeprecationWarning,
    stacklevel=2,
)
