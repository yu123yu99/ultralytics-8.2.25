#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
全息逻辑时空聚合器 (Spatiotemporal Logic Aggregator)
将离散的逻辑事件串联为具备上下文一致性的时空行为叙事。
"""

import time
import uuid
from typing import Dict, List, Any, Optional
from yolov8.utils.common.event_bus import event_bus

class SpatiotemporalLogicAggregator:
    """四维逻辑串联引擎"""
    
    def __init__(self):
        self.active_narratives: Dict[str, Dict[str, Any]] = {} # scene_id -> narrative_chain
        self.event_buffer: List[Dict[str, Any]] = []

    def aggregate_event(self, scene_id: str, triplet: str, anchor_3d: List[float]):
        """
        推入一个新的逻辑脉冲，并尝试与现有的行为链进行关联
        """
        ts = time.time()
        event = {"triplet": triplet, "pos": anchor_3d, "ts": ts}
        
        # 简单时空关联逻辑：寻找 5 秒内且 3D 距离相近的行为链
        found = False
        for chain_id, chain in self.active_narratives.items():
            if ts - chain["last_update"] < 5.0:
                 # 假设同场景即关联 (实际会计算 3D 欧式距离)
                 chain["events"].append(event)
                 chain["last_update"] = ts
                 found = True
                 break
        
        if not found:
            # 创建新的行为叙事链
            new_id = f"chain_{uuid.uuid4().hex[:8]}"
            self.active_narratives[new_id] = {
                "events": [event],
                "start_ts": ts,
                "last_update": ts,
                "status": "EVOLVING"
            }
            
        # 当链条足够长时，发布“叙事级认知”更新
        if len(self.active_narratives) > 0:
            event_bus.publish("LOGIC_NARRATIVE_UPDATE", {
                "active_chains": len(self.active_narratives),
                "latest_impact": triplet
            }, sender="LogicAggregator")

    def get_narrative_report(self) -> List[Dict[str, Any]]:
        """获取长周期行为叙事审计报告"""
        return sorted(self.active_narratives.values(), key=lambda x: x["start_ts"], reverse=True)

# 全局单例
logic_aggregator = SpatiotemporalLogicAggregator()
