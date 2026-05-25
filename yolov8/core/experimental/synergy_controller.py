#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
具身协同控制器 (Synergy Controller)
处理人类反馈并实时修正系统感知逻辑与知识图谱权重。
"""

import time
from typing import Dict, List, Any, Optional
from yolov8.utils.common.event_bus import event_bus

class SynergyController:
    """人机共治反馈闭环"""
    
    def __init__(self):
        self.human_feedback_count = 0
        self.consensus_score = 1.0 # 1.0 代表完美共识

    def process_human_correction(self, image_id: str, correction_type: str, details: Dict[str, Any]):
        """
        接收并处理来自操作员的实时判定修正
        """
        self.human_feedback_count += 1
        
        # 1. 记录修正事件
        correction_event = {
            "id": f"FIX-{int(time.time())}",
            "image_id": image_id,
            "type": correction_type, # 'FALSE_ALARM' 或 'MISSING_LABEL'
            "details": details,
            "ts": time.time()
        }
        
        # 2. 实时调整知识图谱规则权重 (模拟)
        # 降低导致该误报的逻辑链权重
        event_bus.publish("LOGIC_WEIGHT_ADJUST", {
            "factor": -0.2 if correction_type == "FALSE_ALARM" else 0.2,
            "target_rules": details.get("logic_roots", [])
        }, sender="SynergyController")
        
        # 3. 更新认知共识度
        self.consensus_score = max(0.0, self.consensus_score - 0.01)
        
        # 4. 通知 UI 同步反馈状态
        event_bus.publish("SYNERGY_STATE_SYNC", {
            "last_action": f"Human corrected: {correction_type}",
            "total_feedbacks": self.human_feedback_count,
            "consensus": float(self.consensus_score)
        }, sender="SynergyController")
        
        return correction_event

    def get_synergy_metrics(self) -> Dict[str, Any]:
        """获取人机协作效能报告"""
        return {
            "total_corrections": self.human_feedback_count,
            "agreement_rate": f"{self.consensus_score:.2%}"
        }

# 全局单例
synergy_controller = SynergyController()
