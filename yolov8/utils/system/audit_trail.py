#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
系统操作审计足迹 (System Audit Trail)
全时段记录 GUI 与 CLI 的核心操作，支持故障后的精准足迹追溯。
"""

import json
import logging
import time
import threading
from pathlib import Path
from collections import deque
from datetime import datetime

logger = logging.getLogger(__name__)

class SystemAuditTrail:
    """系统操作足迹记录器 (黑盒审计版)"""
    
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls, *args, **kwargs):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
            return cls._instance

    def __init__(self, capacity: int = 1000, log_dir: str = "logs/audit"):
        if hasattr(self, '_initialized'): return
        self.trail = deque(maxlen=capacity)
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._initialized = True

    def record_action(self, component: str, action: str, details: dict = None):
        """记录一次核心操作"""
        entry = {
            "timestamp": datetime.now().isoformat(),
            "component": component,
            "action": action,
            "details": details or {},
            "thread": threading.current_thread().name
        }
        with self._lock:
            self.trail.append(entry)
            
        # 实时持久化高敏感操作
        if details and details.get("priority") == "high":
            self.flush_to_disk()

    def flush_to_disk(self):
        """将足迹快照导出至磁盘"""
        timestamp = datetime.now().strftime("%Y%m%d")
        log_file = self.log_dir / f"audit_trail_{timestamp}.jsonl"
        
        with self._lock:
            current_snapshot = list(self.trail)
            self.trail.clear()
            
        try:
            with open(log_file, "a", encoding="utf-8") as f:
                for entry in current_snapshot:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception as _e:
            logger.debug("[SystemAuditTrail] flush failed: %s", _e, exc_info=True)
def audit_log(component: str, action: str, priority: str = "normal", **details):
    """全局便捷调用接口"""
    tracker = SystemAuditTrail()
    details["priority"] = priority
    tracker.record_action(component, action, details)
