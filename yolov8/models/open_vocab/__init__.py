#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8.models.open_vocab — 开放词汇（零样本）检测子包

公开接口：
  - OpenVocabDetector: 统一的开放词汇检测器，支持 YOLO-World 和 VLM 降级模式
"""

from .yolo_world_adapter import OpenVocabDetector, DetectionResult

__all__ = [
    "OpenVocabDetector",
    "DetectionResult",
]
