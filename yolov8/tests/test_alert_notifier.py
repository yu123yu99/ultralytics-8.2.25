# -*- coding: utf-8 -*-
"""
yolov8/tests/test_alert_notifier.py — 告警通知器单元测试
"""
import time
import pytest
from unittest.mock import patch, MagicMock

from yolov8.utils.common.event_bus import event_bus
from yolov8.core.experimental.self_healing.alert_notifier import alert_notifier


def test_alert_notifier_event_handling_and_cooldown():
    """测试 AlertNotifier 在收到 stuck/fused 事件时的处理及冷却过滤"""
    # 准备拦截容器
    received_alerts = []
    
    def mock_hook(body):
        received_alerts.append(body)
        
    alert_notifier.mock_send_hook = mock_hook
    alert_notifier.last_alert_times.clear()  # 清空历史

    # 1. 测试普通卡死事件的分发
    event_bus.publish("SELF_HEALING_THREAD_STUCK", {
        "thread_id": "test_thread_999",
        "msg": "Thread test_thread_999 is dead!",
        "metadata": {"source": "camera:1"}
    })
    
    # 因为 event_bus 是多线程异步执行，我们使用轮询等待它在后台分发完
    start_time = time.time()
    while len(received_alerts) < 1 and time.time() - start_time < 2.0:
        time.sleep(0.02)
    
    assert len(received_alerts) == 1
    alert = received_alerts[0]
    assert alert["alert_type"] == "thread_stuck"
    assert "test_thread_999" in alert["message"]
    assert "camera:1" in alert["metadata"]["source"]
    
    # 2. 测试 Cooldown 机制限制 (cooldown 默认为 30s)
    # 再次发布相同 key 告警 (stuck_test_thread_999)
    event_bus.publish("SELF_HEALING_THREAD_STUCK", {
        "thread_id": "test_thread_999",
        "msg": "Thread test_thread_999 is dead again!",
        "metadata": {"source": "camera:1"}
    })
    
    # 冷却事件应该不会被触发。我们等待一小段时间确认它确实被拦截
    time.sleep(0.2)
    assert len(received_alerts) == 1

    # 3. 不同的 key 应该不受 Cooldown 限制
    event_bus.publish("SELF_HEALING_CIRCUIT_BREAKER_FUSED", {
        "thread_id": "test_thread_999",
        "msg": "Thread test_thread_999 circuit breaker fused!",
        "metadata": {}
    })
    
    start_time = time.time()
    while len(received_alerts) < 2 and time.time() - start_time < 2.0:
        time.sleep(0.02)
    
    # fused 应该成功触发，因此数量增加到 2
    assert len(received_alerts) == 2
    assert received_alerts[1]["alert_type"] == "circuit_breaker_fused"

    # 清理
    alert_notifier.mock_send_hook = None
