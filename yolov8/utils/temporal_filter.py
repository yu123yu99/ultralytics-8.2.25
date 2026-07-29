#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
【视频时空一致性滤波器 - Predictive Smoothing】
针对视频推理或摄像头实时流，利用 IoU 邻域判定和置信度权重衰减，
消除检测框“瞬闪”和位置低频抖动现象。
"""

import numpy as np
import logging
from typing import List, Dict

logger = logging.getLogger(__name__)


class TemporalFilter:
    """简易版的时空平滑器（SORT 思想）"""

    def __init__(self, iou_threshold: float = 0.45, max_age: int = 5):
        self.iou_threshold = iou_threshold
        self.max_age = max_age  # 如果物体消失，保留多少帧
        self.tracks: List[Dict] = []

    def _calculate_iou(self, boxA, boxB):
        # box: [x1, y1, x2, y2]
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])
        interArea = max(0, xB - xA) * max(0, yB - yA)
        boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        return interArea / float(boxAArea + boxBArea - interArea + 1e-6)

    def update(self, current_detections: List[Dict]) -> List[Dict]:
        """
        输入: 当前帧检测列表 [{'box': [x1,y1,x2,y2], 'cls': 0, 'conf': 0.9}, ...]
        输出: 平滑后的检测列表
        """
        # 1. 预处理：更新已有轨迹的 age
        for track in self.tracks:
            track["age"] += 1

        matched_detect_indices = set()

        # 2. 尝试与现有轨迹关联
        for track in self.tracks:
            best_iou = 0
            best_idx = -1

            for idx, det in enumerate(current_detections):
                if idx in matched_detect_indices:
                    continue
                if det["cls"] != track["cls"]:
                    continue

                iou = self._calculate_iou(det["box"], track["box"])
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx

            if best_iou >= self.iou_threshold:
                # 匹配成功，更新轨迹
                det = current_detections[best_idx]
                # 坐标平滑 (加权平均 0.7*新 + 0.3*旧)
                smooth_box = np.array(det["box"]) * 0.7 + np.array(track["box"]) * 0.3
                track["box"] = smooth_box.tolist()
                track["conf"] = det["conf"]
                track["age"] = 0  # 重置生命值
                matched_detect_indices.add(best_idx)
                track["is_active"] = True
            else:
                # 匹配失败，该轨迹本帧可能发生了漏处理 (瞬灭)
                track["is_active"] = False

        # 3. 将未匹配到的探测结果作为新轨迹加入
        for idx, det in enumerate(current_detections):
            if idx not in matched_detect_indices:
                self.tracks.append(
                    {
                        "box": det["box"],
                        "cls": det["cls"],
                        "conf": det["conf"],
                        "age": 0,
                        "is_active": True,
                    }
                )

        # 4. 清理老旧轨迹并输出
        self.tracks = [t for t in self.tracks if t["age"] <= self.max_age]

        results = []
        for t in self.tracks:
            if t["age"] == 0 or (t["age"] > 0 and t["is_active"] is False):
                # 如果 age > 0 说明本帧没扫到，我们利用“余晖”补齐
                results.append(
                    {
                        "box": t["box"],
                        "cls": t["cls"],
                        "conf": t["conf"]
                        * (0.8 ** t["age"]),  # 随着消失时间延长，置信度衰减
                        "age": t["age"],
                    }
                )

        return results
