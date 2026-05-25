#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
checkpoint_manager 兼容层
将 yolov8.utils.model.checkpoint_manager 重新导出，以支持旧的导入路径
"""

from yolov8.utils.model.checkpoint_manager import (
    CheckpointManager,
    create_checkpoint_manager,
)

__all__ = [
    "CheckpointManager",
    "create_checkpoint_manager",
]
