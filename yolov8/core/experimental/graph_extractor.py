#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
场景图提取引擎 (Scene Graph Extractor)
将视觉检测实体映射为语义三元组关系。
"""

from typing import List, Dict, Any, Tuple
import numpy as np


def _coerce_box(box: Any) -> Tuple[float, float, float, float] | None:
    try:
        values = [float(v) for v in box]
    except (TypeError, ValueError):
        return None
    if len(values) != 4 or not all(np.isfinite(values)):
        return None
    return values[0], values[1], values[2], values[3]


class SceneGraphExtractor:
    """视觉实体-语义关系提取器"""
    
    def __init__(self):
        self.active_entities: Dict[int, Dict[str, Any]] = {}

    def extract_triplets(self, detections: List[Dict[str, Any]], frame_size: Tuple[int, int]) -> List[Tuple[str, str, str]]:
        """
        从检测结果中提取三元组 (Subject, Predicate, Object)
        """
        triplets = []
        h, w = frame_size
        
        for i, d1 in enumerate(detections):
            name1 = d1.get("name", "unknown")
            box1 = _coerce_box(d1.get("box", [0, 0, 0, 0])) # [x1, y1, x2, y2]
            if "attributes" in d1:
                for attr in d1["attributes"]:
                    triplets.append((name1, "has_status", attr))
            
            # 1. 提取空间位置关系 (Spatial Relations)
            # 例如：A 在 B 的上方，A 靠近 B
            if box1 is None:
                continue

            for j, d2 in enumerate(detections):
                if i == j: continue
                
                name2 = d2.get("name", "unknown")
                box2 = _coerce_box(d2.get("box", [0, 0, 0, 0]))
                if box2 is None:
                    continue
                
                # 计算中心点距离
                c1 = ((box1[0] + box1[2])/2, (box1[1] + box1[3])/2)
                c2 = ((box2[0] + box2[2])/2, (box2[1] + box2[3])/2)
                dist = np.sqrt((c1[0]-c2[0])**2 + (c1[1]-c2[1])**2)
                
                # 范式关系检测
                if dist < (w * 0.1): # 近距离判定
                    triplets.append((name1, "is_near", name2))
                
                if box1[3] < box2[1]: # A 在 B 上方
                    triplets.append((name1, "is_above", name2))
        return list(set(triplets)) # 去重

    def update_entity_tracking(self, detections: List[Dict[str, Any]]):
        """更新跨帧实体的生命周期"""
        # 实际逻辑中会调用 ByteTrack 或相关结果进行 ID 持久化
        pass
