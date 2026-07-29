#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VLM 理性预判过滤器 (Action Filter)
仅在检测到“异常运动”、“徘徊”或“特定敏感目标组合”时触发 VLM 逻辑。
"""

from typing import List, Dict, Any, Tuple
import numpy as np


class VLMActionFilter:
    """视觉语义触发过滤器"""

    def __init__(self):
        # 敏感对象列表
        self.sensitive_classes = {"person", "backpack", "suitcase", "cell phone"}
        # 历史轨迹记录 (简单示意：obj_id -> [last_boxes])
        self.trajectory_cache: Dict[str, List[Tuple[float, float, float, float]]] = {}
        self.max_history = 10

    def should_trigger_vlm(
        self, detections: List[Dict[str, Any]], frame_info: Dict[str, Any]
    ) -> bool:
        """
        核心判定逻辑
        1. 敏感类别出现
        2. 异常运动/徘徊检测
        3. 目标聚集度异常
        """
        if not detections:
            return False

        has_sensitive = False
        potential_loitering = False

        for det in detections:
            cls_name = det.get("name", "")
            if cls_name in self.sensitive_classes:
                has_sensitive = True

            # 徘徊检测 (基于 BBox 抖动与停留时长)
            obj_id = det.get("id", "unknown")
            box = det.get("box") or [0, 0, 0, 0]
            if self._update_and_check_loitering(obj_id, box):
                potential_loitering = True

        # 触发条件聚合
        if has_sensitive and potential_loitering:
            return True

        # 聚集度检测 (如 5 个人在小范围内)
        if len([d for d in detections if d.get("name") == "person"]) >= 5:
            return True

        return False

    def _update_and_check_loitering(self, obj_id: str, box: List[float]) -> bool:
        """更新轨迹并检查是否疑似徘徊"""
        if obj_id == "unknown":
            return False

        if obj_id not in self.trajectory_cache:
            self.trajectory_cache[obj_id] = []

        self.trajectory_cache[obj_id].append(tuple(box))
        if len(self.trajectory_cache[obj_id]) > self.max_history:
            self.trajectory_cache[obj_id].pop(0)

        # 如果最近 10 次检测的中心点位移均小于阈值，则视为“徘徊”
        if len(self.trajectory_cache[obj_id]) == self.max_history:
            centers = [
                ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
                for b in self.trajectory_cache[obj_id]
            ]
            std_dev = np.std(centers, axis=0)  # [std_x, std_y]
            if np.mean(std_dev) < 10.0:  # 10 像素以内
                return True

        return False


# 实例
vlm_action_filter = VLMActionFilter()
