#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
因果干预引擎 (Causal Intervention Engine)
将知识图谱的因果溯源发现转化为系统的主动干预动作。
"""

from typing import Dict, Any, List, Optional
from yolov8.utils.common.event_bus import event_bus

class CausalInterventionEngine:
    """因果驱动的主动干预中枢"""
    
    def __init__(self):
        self.intervention_history: List[Dict[str, Any]] = []
        # 定义因果三元组到系统动作的映射字典
        self.action_mapping = {
            "low_light": {"action": "adjust_exposure", "param": 1.5},
            "crowded_scene": {"action": "increase_nms_threshold", "param": 0.6},
            "unstable_framerates": {"action": "enable_frame_interpolation", "param": True}
        }

    def process_causal_discovery(self, root_cause_nodes: List[str]):
        """根据根因发现触发干预"""
        for node in root_cause_nodes:
            node_key = node.lower()
            if node_key in self.action_mapping:
                action_info = self.action_mapping[node_key]
                self._execute_intervention(node, action_info)

    def _execute_intervention(self, cause: str, action_info: Dict[str, Any]):
        """执行具体的干预动作"""
        event_payload = {
            "cause": cause,
            "action": action_info["action"],
            "parameter": action_info["param"],
            "timestamp": event_bus.get_timestamp() if hasattr(event_bus, 'get_timestamp') else 0
        }
        
        # 发布干预指令至相应子系统 (如 Camera 控制器或推理优化器)
        event_bus.publish("CAUSAL_INTERVENTION", event_payload, sender="CausalInterventionEngine")
        
        self.intervention_history.append(event_payload)
        
        # 发布干预流更新至 UI
        event_bus.publish("INTERVENTION_FLOW_SYNC", {
            "last_action": event_payload,
            "total_actions": len(self.intervention_history)
        }, sender="CausalInterventionEngine")

    def get_intervention_audit(self) -> List[Dict[str, Any]]:
        """获取干预历史审计数据"""
        return self.intervention_history

# 全局单例
causal_intervention_engine = CausalInterventionEngine()
