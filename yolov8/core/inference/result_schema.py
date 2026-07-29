#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
推理结果数据模型 (Schema)
使用 Pydantic 确保数据类型的严格一致性，屏蔽 Tensor 细节。
"""
from typing import List, Optional
from pydantic import BaseModel, Field

class DetectionBox(BaseModel):
    """单条检测框信息"""
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_name: str

class DetectionResult(BaseModel):
    """完整推理结果"""
    image_path: Optional[str] = None
    width: int
    height: int
    detections: List[DetectionBox] = Field(default_factory=list)
    inference_time_ms: float = 0.0

class MultiInferenceResponse(BaseModel):
    """批量推理响应"""
    results: List[DetectionResult]
    total_time_ms: float
