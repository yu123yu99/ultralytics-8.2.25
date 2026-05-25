#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
结构化审计引擎 (Audit Engine)
订阅事件总线，记录关键业务决策与操作历史到 JSONL 文件。
"""

import os
import json
import logging
import threading
from yolov8.utils.common.event_bus import event_bus, SystemEvent
from pathlib import Path

logger = logging.getLogger(__name__)

class AuditEngine:
    """结构化审计引擎"""
    def __init__(self, log_dir="logs", audit_file="audit.jsonl"):
        self.audit_path = Path(log_dir) / audit_file
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        
        # 🟢 核心：启动时自动订阅关键审计主题
        event_bus.subscribe("SYSTEM_OP", self._on_audit_event)
        event_bus.subscribe("FILE_OP", self._on_audit_event)
        event_bus.subscribe("DETECTION_OP", self._on_audit_event)
        event_bus.subscribe("SECURITY_ALERT", self._on_audit_event)

    def _on_audit_event(self, event: SystemEvent):
        """处理并持久化审计事件"""
        audit_record = {
            "ts": event.timestamp,
            "topic": event.topic,
            "user": event.sender,
            "action": event.payload.get("action", "unknown"),
            "params": event.payload.get("params", {}),
            "result": event.payload.get("result", "info"),
            "msg": event.payload.get("message", "")
        }
        
        # 写入 JSONL (原子性追加)
        with self._lock:
            try:
                with open(self.audit_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(audit_record, ensure_ascii=False) + "\n")
            except Exception as e:
                logger.debug("[AuditEngine] persistent write failed: %s", e, exc_info=True)

    def get_history(self, limit=100):
        """回溯系统审计历史"""
        if not self.audit_path.exists():
            return []
        
        history = []
        with self._lock:
            try:
                with open(self.audit_path, "r", encoding="utf-8") as f:
                    lines = f.readlines()
                    for line in lines[-limit:]:
                        history.append(json.loads(line.strip()))
            except Exception as _e:
                logger.debug("[AuditEngine] history load failed: %s", _e, exc_info=True)
        return history[::-1] # 最新优先
