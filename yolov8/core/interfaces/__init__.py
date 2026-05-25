#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8/core/interfaces/__init__.py
核心组件抽象接口定义 (Core Interfaces)

架构约定（2026-02-20 / 2026-02-22 合并）：
  - 所有训练器、推理器、导出器必须继承并实现本文件中的对应抽象基类。
  - 新增组件时先在此处定义接口，再在 core/ 对应模块中实现。
  - 本包同时提供 AbstractXxx（原有接口）和 BaseXxx（新增更精简接口）。
"""

# ── 原有 Abstract 接口（保持向后兼容）──────────────────────────────────────
from .abstract_trainer import AbstractTrainer
from .abstract_predictor import AbstractPredictor
from .abstract_exporter import AbstractExporter
from .abstract_evaluator import AbstractEvaluator
from .abstract_data_loader import AbstractDataLoader

# ── 新增 Base 接口（2026-02-22 架构师补充）──────────────────────────────────
from .base_loader import BaseLoader
from .base_model import BaseModel
from .base_api import BaseAPIServer

__all__ = [
    # 原有接口
    "AbstractTrainer",
    "AbstractPredictor",
    "AbstractExporter",
    "AbstractEvaluator",
    "AbstractDataLoader",
    # 新增接口
    "BaseLoader",
    "BaseModel",
    "BaseAPIServer",
]
