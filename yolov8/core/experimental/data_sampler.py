#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
智能数据采样器 (Dynamic Data Sampler)
实现基于模型不确定度与逻辑冲突的难例挖掘回传。
"""

import numpy as np
import time
from typing import Dict, Any, List, Optional
from yolov8.utils.common.event_bus import event_bus

class DynamicDataSampler:
    """基于不确定度的难例采样引擎"""
    
    def __init__(self, upload_threshold: float = 0.75):
        self.upload_threshold = upload_threshold
        self.recorded_samples: List[str] = []
        self.is_active = True

    def evaluate_sample(self, image_id: str, confidences: List[float], logic_conflict_prob: float = 0.0):
        """
        评估样本价值
        Args:
            image_id: 样本标识
            confidences: 各检测框的置信度列表
            logic_conflict_prob: 知识图谱反馈的逻辑冲突概率
        """
        if not self.is_active:
            return False
            
        # 1. 计算置信度熵 (Uncertainty)
        # 低置信度均值或高方差代表模型在该场景下不够确信
        avg_conf = np.mean(confidences) if confidences else 1.0
        uncertainty_score = (1.0 - avg_conf) + (logic_conflict_prob * 0.5)
        
        # 2. 判定是否触发回传
        if uncertainty_score > (1.0 - self.upload_threshold):
            self._trigger_upload(image_id, uncertainty_score)
            return True
        return False

    def _trigger_upload(self, image_id: str, score: float):
        """执行数据回传任务发布"""
        event_payload = {
            "image_id": image_id,
            "uncertainty_score": float(score),
            "priority": "high" if score > 0.5 else "normal",
            "timestamp": time.time()
        }
        
        # 模拟联邦加密与去标识化传输指令
        event_bus.publish("DATA_LOOP_UPLOAD_REQ", event_payload, sender="DynamicDataSampler")
        self.recorded_samples.append(image_id)
        
        # 同步状态至 UI
        event_bus.publish("DATA_LOOP_SYNC", {
            "action": "sample_captured",
            "total_mined": len(self.recorded_samples)
        }, sender="DynamicDataSampler")

    def get_stats(self) -> Dict[str, Any]:
        """获取采样统计"""
        return {
            "total_mined_samples": len(self.recorded_samples),
            "sampler_status": "ACTIVE" if self.is_active else "IDLE"
        }
