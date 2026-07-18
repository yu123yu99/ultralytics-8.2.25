#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
全局事件总线 (Event Bus)
实现轻量级的发布/订阅引擎，用于解耦系统逻辑、日志与审计流。
"""

import os
import threading
from pathlib import Path
from typing import Dict, List, Callable, Any
from dataclasses import dataclass, field
from datetime import datetime

_EVENT_LOG_FILE_ENV = "YOLO_EVENTBUS_LOG_FILE"
_EVENT_LOG_FILE_CONFIG_KEY = "event_bus.log_file"
_DEFAULT_EVENT_LOG_FILE = "logs/events.jsonl"

@dataclass
class SystemEvent:
    """系统事件载体"""
    topic: str
    payload: Dict[str, Any]
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    sender: str = "unknown"

class EventBus:
    """单例事件总线"""
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(EventBus, cls).__new__(cls)
                cls._instance._subscribers = {}
                cls._instance._global_lock = threading.Lock()
                import concurrent.futures
                import os
                # [防雪崩改造] 引入独立异步后台引线池。消除硬编码，优先根据配置的环境变量，或由系统分配。
                workers = int(os.environ.get("YOLO_EVENTBUS_WORKERS", 8))
                cls._instance._executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=workers, thread_name_prefix="EventBus-Worker"
                )
        return cls._instance

    def subscribe(self, topic: str, callback: Callable[[SystemEvent], None]):
        """订阅特定主题"""
        with self._global_lock:
            if topic not in self._subscribers:
                self._subscribers[topic] = []
            if callback not in self._subscribers[topic]:
                self._subscribers[topic].append(callback)

    def unsubscribe(self, topic: str, callback: Callable[[SystemEvent], None]):
        """✅ 核心内存防漏：退订特定主题"""
        with self._global_lock:
            if topic in self._subscribers:
                try:
                    self._subscribers[topic].remove(callback)
                    if not self._subscribers[topic]:
                        del self._subscribers[topic]
                except ValueError:
                    pass

    def unsubscribe_all(self, callback: Callable[[SystemEvent], None]):
        """✅ 核心内存防漏：从所有主题中退订该回调（如组件被销毁）"""
        with self._global_lock:
            topics_to_remove = []
            for topic, cbs in self._subscribers.items():
                try:
                    cbs.remove(callback)
                except ValueError:
                    pass
                if not cbs:
                    topics_to_remove.append(topic)
            for topic in topics_to_remove:
                del self._subscribers[topic]

    def publish(self, topic: str, payload: Dict[str, Any], sender: str = "system"):
        """发布事件到特定主题 (已实现真异步隔离防伪死锁)"""
        event = SystemEvent(topic=topic, payload=payload, sender=sender)
        
        # 获取快照字典副本，保障遍历快且安全
        subscribers = []
        with self._global_lock:
            if topic in self._subscribers:
                subscribers.extend(self._subscribers[topic])
            if "*" in self._subscribers: # 全量监听者
                subscribers.extend(self._subscribers["*"])

        def _safe_execute(cb, evt):
            try:
                cb(evt)
            except Exception as e:
                # 隔离具体订阅者的崩溃影响
                import logging
                logging.getLogger(__name__).error(f"[EventBus] Subscriber {cb} faltered on topic '{evt.topic}': {e}", exc_info=True)

        # 🔴 [防雪崩改造] 在多线程工作池执行分发，不占用发布者的时钟周期（Fire and Forget）
        for callback in subscribers:
            self._executor.submit(_safe_execute, callback, event)

# ─── 统一事件追踪落盘订阅者 (V2.5 终极演进要求) ──────────────────────────────────
_events_file_lock = threading.Lock()


def _resolve_event_log_file() -> Path:
    env_log_file = os.environ.get(_EVENT_LOG_FILE_ENV)
    if env_log_file:
        return Path(env_log_file)

    try:
        from yolov8.utils.common.env_config import get_config_manager

        configured = get_config_manager().get(_EVENT_LOG_FILE_CONFIG_KEY, None)
    except Exception:
        configured = None

    if configured:
        return Path(str(configured))
    return Path(_DEFAULT_EVENT_LOG_FILE)


def _persistent_event_logger(event: SystemEvent):
    """自动将所有发布到 event_bus 的事件追加到配置的 JSONL 日志。"""
    try:
        import json

        log_file = _resolve_event_log_file()
        log_file.parent.mkdir(parents=True, exist_ok=True)
        
        payload = event.payload if isinstance(event.payload, dict) else {}
        task_id = payload.get("task_id") or payload.get("TaskID") or "N/A"
        op_type = payload.get("op_type") or payload.get("action") or event.topic
        resources = payload.get("resources") or payload.get("resource_consumption") or {}
        result = payload.get("result") or payload.get("status") or "info"
        message = payload.get("message") or payload.get("msg") or ""
        
        record = {
            "timestamp": event.timestamp,
            "sender": event.sender,
            "topic": event.topic,
            "task_id": task_id,
            "op_type": op_type,
            "resources": resources,
            "result": result,
            "message": message,
            "payload": payload
        }
        
        with _events_file_lock:
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass

# 全局快捷访问
event_bus = EventBus()
event_bus.subscribe("*", _persistent_event_logger)
