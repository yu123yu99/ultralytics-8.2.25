#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
动态环境优化器 (Dynamic Environment Optimizer)
基于 VLM 感知反馈动态调节相机 ISP 参数与预处理算法，提升极端环境鲁棒性。
"""

import time
from typing import Dict, List, Any, Optional
from yolov8.utils.common.event_bus import event_bus

class DynamicEnvironmentOptimizer:
    """自适应环境鲁棒性增强内核"""
    
    def __init__(self):
        self.current_exposure = 1.0
        self.is_hdr_active = False
        self.last_adjustment_ts = 0

    def analyze_vlm_feedback(self, vlm_report: str):
        """分析 VLM 描述中关于光影环境的情态词"""
        keywords_low_light = ["dark", "too dim", "hard to see", "night"]
        keywords_over_exposure = ["overexposed", "too bright", "glare"]
        
        needs_adj = False
        if any(kw in vlm_report.lower() for kw in keywords_low_light):
            self.current_exposure = min(2.0, self.current_exposure + 0.2)
            needs_adj = True
        elif any(kw in vlm_report.lower() for kw in keywords_over_exposure):
            self.current_exposure = max(0.2, self.current_exposure - 0.2)
            needs_adj = True
            
        if needs_adj and (time.time() - self.last_adjustment_ts > 1.0):
            self._apply_isp_settings()

    def _apply_isp_settings(self):
        """向相机驱动或预处理流水线分发调优参数"""
        self.last_adjustment_ts = time.time()
        
        # 构建物理/软件级指令
        isp_payload = {
            "exposure": self.current_exposure,
            "gain": 1.2 if self.current_exposure > 1.0 else 1.0,
            "denoise_level": "heavy" if self.current_exposure > 1.5 else "normal"
        }
        
        event_bus.publish("ISP_CONTROL_SIG", isp_payload, sender="EnvironmentOptimizer")
        
        # 通知 UI 实时演化曲线
        event_bus.publish("ENV_ROBUSTNESS_UPDATE", {
            "exposure_val": float(self.current_exposure),
            "mode": "LOW_LIGHT_BOOST" if self.current_exposure > 1.0 else "NORMAL"
        }, sender="EnvironmentOptimizer")

    def get_environment_health(self) -> Dict[str, Any]:
        """获取当前感知的环境复杂度分数"""
        return {
            "exposure_bias": self.current_exposure,
            "hdr_status": "ACTIVE" if self.is_hdr_active else "OFF",
            "perceived_clarity": 0.88 # 模拟清晰度得分
        }

# 全局单例
env_optimizer = DynamicEnvironmentOptimizer()
