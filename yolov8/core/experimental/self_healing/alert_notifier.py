#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
外部告警通知模块 (Alert Notifier)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
职责：
  1. 订阅 Event Bus 中自愈模块的事件 (例如卡死 SELF_HEALING_THREAD_STUCK、熔断 SELF_HEALING_CIRCUIT_BREAKER_FUSED)。
  2. 从全局配置中读取 Webhook、邮件等配置参数，拒绝任何形式的硬编码。
  3. 实现报警冷却机制（Cooldown），避免短时间内由于卡死故障风暴导致垃圾通知泛滥。
  4. 支持 Mock 钩子，方便集成测试期间截获并断言告警消息。
"""

import time
import logging
import urllib.request
import urllib.error
import json
import threading
from typing import Dict, Any, Optional

from yolov8.utils.common.event_bus import event_bus, SystemEvent
from yolov8.utils.common.http_utils import build_http_request, open_http_url
from yolov8.utils.config import get_config_manager

logger = logging.getLogger(__name__)


class AlertNotifier:
    """告警通知管理器 (单例，线程安全)"""
    _instance = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(AlertNotifier, cls).__new__(cls)
                cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        with self._lock:
            if self._initialized:
                return
            self._initialized = True
            self.last_alert_times: Dict[str, float] = {}  # 用于冷却控制
            self.mock_send_hook = None  # 允许单元测试拦截消息的钩子
            self._register_subscribers()

    def _cfg_get(self, key: str, default: Any) -> Any:
        try:
            config = get_config_manager()
            val = config.get(key, default)
            return val if val is not None else default
        except Exception:
            return default

    def _register_subscribers(self):
        """订阅相关自愈主题"""
        event_bus.subscribe("SELF_HEALING_THREAD_STUCK", self.on_thread_stuck)
        event_bus.subscribe("SELF_HEALING_CIRCUIT_BREAKER_FUSED", self.on_circuit_breaker_fused)
        logger.info("[AlertNotifier] 成功订阅自愈模块事件管道")

    def on_thread_stuck(self, event: SystemEvent):
        """线程卡死事件回调"""
        payload = event.payload
        thread_id = payload.get("thread_id", "unknown")
        msg = payload.get("msg", "Thread stuck")
        self._dispatch_alert(
            alert_type="thread_stuck",
            key=f"stuck_{thread_id}",
            title="⚠️ 工控流线程卡死警告",
            message=msg,
            metadata=payload.get("metadata")
        )

    def on_circuit_breaker_fused(self, event: SystemEvent):
        """自愈器熔断事件回调"""
        payload = event.payload
        thread_id = payload.get("thread_id", "unknown")
        msg = payload.get("msg", "Circuit Breaker Fused")
        self._dispatch_alert(
            alert_type="circuit_breaker_fused",
            key=f"fused_{thread_id}",
            title="🚨 工控自愈熔断保护熔断器激活",
            message=msg,
            metadata=payload.get("metadata")
        )

    def _dispatch_alert(self, alert_type: str, key: str, title: str, message: str, metadata: Optional[dict] = None):
        """分发告警，并控制冷却频率"""
        enabled = self._cfg_get("self_healing.alert.enabled", True)
        if not enabled:
            logger.debug(f"[AlertNotifier] 告警未启用。类型: {alert_type}, 键: {key}")
            return

        now = time.time()
        cooldown = float(self._cfg_get("self_healing.alert.cooldown_sec", 60.0))
        last_time = self.last_alert_times.get(key, 0.0)

        if now - last_time < cooldown:
            logger.debug(f"[AlertNotifier] 告警处于冷却中，跳过发送。键: {key}, 距离下次发送还需: {cooldown - (now - last_time):.1f}s")
            return

        self.last_alert_times[key] = now
        
        # 组装通知负载
        body = {
            "title": title,
            "message": message,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
            "alert_type": alert_type,
            "metadata": metadata or {}
        }

        # 触发 Mock 钩子，方便测试用
        if self.mock_send_hook:
            try:
                self.mock_send_hook(body)
            except Exception as e:
                logger.error(f"[AlertNotifier] 调用测试拦截钩子异常: {e}")

        # 1. 异步发送 Webhook
        webhook_url = self._cfg_get("self_healing.alert.webhook_url", "")
        if webhook_url:
            threading.Thread(
                target=self._send_webhook,
                args=(webhook_url, body),
                daemon=True,
                name="alert-webhook-worker"
            ).start()

        # 2. 模拟发送邮件
        email_receiver = self._cfg_get("self_healing.alert.email_receiver", "")
        if email_receiver:
            logger.info(f"[AlertNotifier] 📩 [MockMail] 已向管理员<{email_receiver}>发送警报: 【{title}】 - 内容: {message}")

    def _send_webhook(self, url: str, data: dict):
        """发送 JSON POST Webhook 请求"""
        try:
            req_data = json.dumps(data).encode("utf-8")
            req = build_http_request(
                url,
                data=req_data,
                headers={"Content-Type": "application/json"}
            )
            # 设置从配置中读取的超时值，防止阻塞线程
            timeout = float(self._cfg_get("self_healing.alert.webhook_timeout_sec", 3.0))
            with open_http_url(req, timeout=timeout) as response:
                status = response.getcode()
                logger.debug(f"[AlertNotifier] Webhook 发送成功，状态码: {status}")
        except urllib.error.URLError as e:
            logger.warning(f"[AlertNotifier] Webhook 发送连接异常 (URL={url}): {e.reason}")
        except urllib.error.HTTPError as e:
            logger.warning(f"[AlertNotifier] Webhook 发送状态码异常: {e.code}, 原因: {e.reason}")
        except Exception as e:
            logger.error(f"[AlertNotifier] 发送 Webhook 出现未知错误: {e}")


def get_alert_notifier() -> AlertNotifier:
    """Return the notifier singleton without initializing it at module import."""

    return AlertNotifier()


def __getattr__(name: str):
    """Preserve the legacy module-level singleton as a lazy attribute."""

    if name == "alert_notifier":
        return get_alert_notifier()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
