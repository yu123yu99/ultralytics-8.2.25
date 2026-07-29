#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Modbus 与 OPC UA 工业协议客户端连接与读写冒烟集成测试
"""
from yolov8.core.protocols.modbus_client import ModbusTCPClient
from yolov8.core.protocols.opcua_client import OPCUAClient


class _PersistentlyFullQueue:
    maxsize = 1

    def put_nowait(self, _task):
        import queue

        raise queue.Full

    def get_nowait(self):
        return {"old": True}

def test_modbus_client_invalid_connection_fallback_and_close():
    # 实例化连接到一个无法访问的本地端口，不进行自动重连
    client = ModbusTCPClient(host="127.0.0.1", port=59999, auto_reconnect=False)
    
    # 尝试连接，理应返回 False，且连接状态为 False
    ok = client.connect()
    assert ok is False
    assert client.is_connected is False
    
    # 关闭客户端，验证能正常关闭后台相关线程
    client.close()
    
def test_opcua_client_invalid_connection_handling():
    # 实例化连接到一个无效端点，timeout 设为 1 秒以加速测试
    client = OPCUAClient(endpoint="opc.tcp://127.0.0.1:59999")
    client._config.timeout_sec = 1.0
    client._config.reconnect_sec = 1.0
    
    # 尝试连接，验证在连接失败时安全返回且不抛出死锁
    ok = client.connect()
    assert ok is False
    assert client.is_connected() is False
    
    # 验证 disconnect 动作能安全下线
    client.disconnect()


def test_modbus_async_write_reports_persistent_queue_saturation():
    client = ModbusTCPClient(host="127.0.0.1", port=59999, auto_reconnect=False)
    client._task_queue = _PersistentlyFullQueue()

    assert client.write_single_coil(1, True) is False
    assert client.write_single_register(2, 42) is False


def test_opcua_async_write_reports_persistent_queue_saturation(monkeypatch):
    from yolov8.core.protocols import opcua_client as opcua_module

    monkeypatch.setattr(opcua_module, "_BACKEND", "asyncua")
    client = OPCUAClient(endpoint="opc.tcp://127.0.0.1:59999")
    client._task_queue = _PersistentlyFullQueue()

    assert client.write_node("ns=2;i=1", 42) is False
    assert client.write_batch({"ns=2;i=1": 42}) == {"ns=2;i=1": False}
