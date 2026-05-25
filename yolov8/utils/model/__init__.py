#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8.utils.model — 模型工具子包

主要公开接口：
  - ModelService: 线程安全模型生命周期调度器（Lazy Loading / Warm-up / Hot-swap / OOM 保护）
  - ModelLoader / ModelPreloader / UnifiedModelManager: 基础加载与管理工具
  - CheckpointManager: 模型检查点管理
"""

from .model_service import (
    ModelService,
    ModelSlot,
    ModelSlotState,
    get_model_service,
)
from .model_utils import (
    ModelLoader,
    ModelPreloader,
    UnifiedModelManager,
    ModelState,
    HealthStatus,
    load_model,
    get_model_loader,
    get_model_manager,
)

__all__ = [
    # 服务调度器（新增）
    "ModelService",
    "ModelSlot",
    "ModelSlotState",
    "get_model_service",
    # 基础工具
    "ModelLoader",
    "ModelPreloader",
    "UnifiedModelManager",
    "ModelState",
    "HealthStatus",
    "load_model",
    "get_model_loader",
    "get_model_manager",
]
