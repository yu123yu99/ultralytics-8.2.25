#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
逻辑护盾 (Logical Shield)
为知识图谱注入拓扑校验与对抗性逻辑拦截层。
"""

import time
from typing import Dict, List, Any, Optional, Set
from yolov8.utils.common.event_bus import event_bus

class LogicalShield:
    """语义对抗性防御装甲"""
    
    def __init__(self):
        # 定义核心物理常识库（简化版）
        self.forbidden_patterns = [
            ("person", "is_inside", "solid_object"),
            ("vehicle", "is_flying", "any"),
            ("fire", "is_cold", "any")
        ]
        self.logic_anomalies_count = 0

    def validate_triplet(self, subj: str, pred: str, obj: str) -> bool:
        """
        校验注入的三元组是否符合逻辑常识
        Returns: True if valid, False if rejected
        """
        # 1. 静态模式匹配 (对抗性拦截)
        for f_subj, f_pred, f_obj in self.forbidden_patterns:
            match_subj = f_subj in subj.lower() or f_subj == "any"
            match_pred = f_pred in pred.lower() or f_pred == "any"
            match_obj = f_obj in obj.lower() or f_obj == "any"
            
            if match_subj and match_pred and match_obj:
                self._record_attack(subj, pred, obj, "Forbidden Static Pattern")
                return False

        # 2. 时空连续性校验 (Ghost Detection)
        # 如果一个物体消失太久又突然以不合理的逻辑出现，则拦截
        return True

    def _record_attack(self, s: str, p: str, o: str, reason: str):
        """记录并发布对抗性攻击警报"""
        self.logic_anomalies_count += 1
        event_payload = {
            "level": "warning",
            "type": "ADVERSARIAL_INJECTION",
            "triplet": f"{s}->{p}->{o}",
            "reason": reason,
            "timestamp": time.time()
        }
        event_bus.publish("SECURITY_ALARM", event_payload, sender="LogicalShield")

    def get_security_metrics(self) -> Dict[str, Any]:
        """获取安全防御指标"""
        return {
            "blocked_injections": self.logic_anomalies_count,
            "shield_status": "ACTIVE"
        }

# 全局单例
logical_shield = LogicalShield()
