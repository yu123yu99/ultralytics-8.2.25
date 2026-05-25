#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多任务统一调度中心 (Smart Dispatcher)
自动感知识别、分割、姿态及旋转框任务并分发后处理。
"""

import torch
from typing import Any, Dict, Optional


class SmartDispatcher:
    """智能任务分发器"""

    @staticmethod
    def identify_task(model: torch.nn.Module) -> str:
        """根据模型 Head 结构自动识别任务类型"""
        # 这里的逻辑基于 YOLOv8 的 Detect/Segment/Pose/OBB Head 差异
        head = model.model[-1]
        head_type = type(head).__name__

        if "Segment" in head_type:
            return "segment"
        elif "Pose" in head_type:
            return "pose"
        elif "OBB" in head_type:
            return "obb"
        return "detect"

    def __init__(self, model: torch.nn.Module):
        self.task = self.identify_task(model)
        print(f"✓ 智能分发器已加载，识别到任务类型: {self.task}")

    def post_process(self, preds: Any, **kwargs):
        """统一后处理入口"""
        if self.task == "segment":
            return self._process_segment(preds, **kwargs)
        elif self.task == "pose":
            return self._process_pose(preds, **kwargs)
        elif self.task == "obb":
            return self._process_obb(preds, **kwargs)
        return self._process_detect(preds, **kwargs)

    def _process_detect(self, preds, **kwargs):
        # 封装检测后处理逻辑
        return preds

    def _process_segment(self, preds, **kwargs):
        # 封装分割后处理逻辑
        return preds

    def _process_pose(self, preds, **kwargs):
        # 封装姿态后处理逻辑
        return preds

    def _process_obb(self, preds, **kwargs):
        # 封装旋转框后处理逻辑
        return preds
