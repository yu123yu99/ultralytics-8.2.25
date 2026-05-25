#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
自愈管理器 (Self-Healing Manager)
基于审计快照的故障自动修复与状态回滚系统。
"""

import json
import threading
from typing import Dict, Any, Optional
from yolov8.utils.common.event_bus import event_bus

class SelfHealingManager:
    """故障自愈与状态回滚引擎 (线程安全版)"""
    
    def __init__(self):
        self.healthy_snapshots: Dict[str, Any] = {}
        self.recovery_count = 0
        self._lock = threading.Lock()

    def save_healthy_snapshot(self, module_name: str, state: Dict[str, Any]):
        """带锁的健康状态快照保存"""
        with self._lock:
            self.healthy_snapshots[module_name] = {
                "state": state.copy(),
                "timestamp": event_bus.get_timestamp() if hasattr(event_bus, 'get_timestamp') else 0
            }

    def trigger_rollback(self, module_name: str) -> bool:
        """带锁的状态回滚"""
        with self._lock:
            if module_name not in self.healthy_snapshots:
                return False
                
            snapshot = self.healthy_snapshots[module_name]
            
            # 发布回滚指令
            event_bus.publish("SELF_HEALING_ROLLBACK", {
                "module": module_name,
                "snapshot": snapshot["state"],
                "msg": f"🔧 Self-Healing: Rolling back {module_name} to healthy state"
            }, sender="SelfHealingManager")
            
            self.recovery_count += 1
            return True

    def attempt_hot_patch(self, module_name: str):
        """尝试热补丁修复 (不重启主进程)"""
        event_bus.publish("SELF_HEALING_HOTPATCH", {
            "module": module_name,
            "msg": f"🔧 Self-Healing: Applying hot-patch to {module_name}"
        }, sender="SelfHealingManager")

    def get_recovery_metrics(self) -> Dict[str, Any]:
        """获取自愈统计指标"""
        return {
            "total_recoveries": self.recovery_count,
            "available_snapshots": len(self.healthy_snapshots)
        }

# 全局单例
self_healing_manager = SelfHealingManager()
