# -*- coding: utf-8 -*-
"""
yolov8/tests/test_self_healing_api.py — 自愈 Web API 接口测试
"""

import pytest
import time
import uuid
from fastapi.testclient import TestClient

from yolov8.api import server as api_server
from yolov8.core.experimental.self_healing.self_healing import self_healing_manager
from yolov8.utils.config import get_config


@pytest.fixture
def client():
    """获取 API 测试客户端"""
    test_app = api_server.create_app(get_config())
    with TestClient(test_app, raise_server_exceptions=False) as test_client:
        api_middleware = test_app.state.api_middleware
        if api_middleware and getattr(api_middleware, "auth_enabled", False):
            api_key = api_middleware.authenticator.create_api_key(
                key_id=f"pytest_self_healing_{uuid.uuid4().hex}",
                permissions=["*"],
                expires_in=None,
            )
            test_client.headers.update({"X-API-Key": api_key})
        yield test_client


def test_get_self_healing_status_api(client):
    """测试获取自愈状态接口"""
    # 模拟在自愈管理器中注入状态
    thread_id = "api_test_camera_thread"
    with self_healing_manager._lock:
        self_healing_manager.heartbeats[thread_id] = {
            "timestamp": time.time(),
            "thread_obj": None,
            "metadata": {"source": "rtsp://api-test"},
        }
        self_healing_manager.fused_threads.add(thread_id)

    try:
        response = client.get("/api/v1/self-healing/status")
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True

        # 验证返回内容
        heartbeats = data.get("heartbeats", {})
        assert thread_id in heartbeats
        assert heartbeats[thread_id]["metadata"]["source"] == "rtsp://api-test"

        fused_threads = data.get("fused_threads", [])
        assert thread_id in fused_threads
    finally:
        # 清理
        with self_healing_manager._lock:
            self_healing_manager.heartbeats.pop(thread_id, None)
            self_healing_manager.fused_threads.discard(thread_id)


def test_post_self_healing_reset_api(client):
    """测试远程重置熔断器接口"""
    thread_id = "api_test_breaker_thread"
    with self_healing_manager._lock:
        self_healing_manager.fused_threads.add(thread_id)
        self_healing_manager.restart_history[thread_id] = [time.time()]

    try:
        # 1. 正常请求重置
        response = client.post(
            "/api/v1/self-healing/reset", json={"thread_id": thread_id}
        )
        assert response.status_code == 200, response.text
        data = response.json()
        assert data["success"] is True
        assert "reset successfully" in data["msg"]

        # 确认已成功复位
        with self_healing_manager._lock:
            assert thread_id not in self_healing_manager.fused_threads
            assert thread_id not in self_healing_manager.restart_history

        # 2. 异常请求 (参数不全)
        response = client.post("/api/v1/self-healing/reset", json={})
        assert response.status_code == 400
        assert "error" in response.json()
    finally:
        # 清理
        with self_healing_manager._lock:
            self_healing_manager.fused_threads.discard(thread_id)
            self_healing_manager.restart_history.pop(thread_id, None)
