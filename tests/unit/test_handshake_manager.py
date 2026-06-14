# -*- coding: utf-8 -*-
"""
OPC-UA 双向握手状态机 单元测试
覆盖：正常握手时序逻辑、PLC上升/下降沿触发、推理异常崩溃下的信号安全复位防死锁
"""
import pytest
from unittest.mock import MagicMock, patch
from yolov8.utils.common.env_config import ConfigManager
from yolov8.core.protocols.handshake_manager import OPCUAHandshakeManager


@pytest.fixture
def mock_config():
    """构造 Mock 配置管理器"""
    cfg = MagicMock(spec=ConfigManager)
    
    # 模拟 opcua 配置项
    opcua_cfg = MagicMock()
    opcua_cfg.endpoint = "opc.tcp://127.0.0.1:4840"
    opcua_cfg.namespace = "urn:test:plc"
    
    # 模拟 handshake 配置项
    handshake_cfg = MagicMock()
    handshake_cfg.enabled = True
    handshake_cfg.trigger_node = "ns=2;s=Test_Trigger"
    handshake_cfg.done_node = "ns=2;s=Test_Done"
    handshake_cfg.result_node = "ns=2;s=Test_Result"
    
    # 绑定
    opcua_cfg.handshake = handshake_cfg
    cfg.opcua = opcua_cfg
    cfg.plugins = MagicMock()
    
    # Stub get 路由方法
    def get_val(key, default=None):
        if key == "opcua.handshake.enabled":
            return handshake_cfg.enabled
        if key == "opcua.handshake.trigger_node":
            return handshake_cfg.trigger_node
        if key == "opcua.handshake.done_node":
            return handshake_cfg.done_node
        if key == "opcua.handshake.result_node":
            return handshake_cfg.result_node
        return default
        
    cfg.get.side_effect = get_val
    return cfg


@patch("yolov8.core.protocols.handshake_manager.OPCUAClient")
def test_handshake_flow_normal_sequence(MockOPCUAClient, mock_config):
    """测试常规握手上升沿和下降沿的流转状态机"""
    # 1. 模拟并打桩 OPCUAClient.instance
    mock_client = MagicMock()
    MockOPCUAClient.instance.return_value = mock_client
    mock_client.is_connected.return_value = True
    
    # 用于收集写入历史的 dict
    written_values = {}
    def mock_write(node_id, value, sync=False):
        written_values[node_id] = value
        return True
    mock_client.write_node.side_effect = mock_write
    
    # 用于捕获注册的回调
    trigger_callback_holder = []
    def mock_subscribe(node_id, callback, period_ms):
        trigger_callback_holder.append(callback)
        return True
    mock_client.subscribe.side_effect = mock_subscribe
    
    # 2. 注入模拟推理逻辑
    dummy_callback = MagicMock(return_value="OK_PRODUCT_123")
    
    manager = OPCUAHandshakeManager(mock_config, dummy_callback)
    success = manager.start()
    
    assert success is True
    assert manager._state == "IDLE"
    assert len(trigger_callback_holder) == 1
    # 启动时应自动将 Done 信号拉低复位
    assert written_values[manager.done_node] is False
    
    # 3. 模拟 PLC 上升沿：向 trigger_node 写入 True
    trigger_cb = trigger_callback_holder[0]
    trigger_cb(True)  # 触发
    
    # 等待异步推理线程执行完毕
    import time
    time.sleep(0.2)
    
    # 检查状态机跳转
    assert manager._state == "DONE"
    dummy_callback.assert_called_once()
    # 检查结果与 Done 信号回写
    assert written_values[manager.result_node] == "OK_PRODUCT_123"
    assert written_values[manager.done_node] is True
    
    # 4. 模拟 PLC 下降沿：向 trigger_node 写入 False，释放 Done 信号
    trigger_cb(False)
    assert manager._state == "IDLE"
    assert written_values[manager.done_node] is False


@patch("yolov8.core.protocols.handshake_manager.OPCUAClient")
def test_handshake_flow_inference_crash_recovery(MockOPCUAClient, mock_config):
    """测试当推理发生致命崩溃时，状态机能够自愈并将 Done 复位以防锁线"""
    mock_client = MagicMock()
    MockOPCUAClient.instance.return_value = mock_client
    mock_client.is_connected.return_value = True
    
    written_values = {}
    def mock_write(node_id, value, sync=False):
        written_values[node_id] = value
        return True
    mock_client.write_node.side_effect = mock_write
    
    trigger_callback_holder = []
    def mock_subscribe(node_id, callback, period_ms):
        trigger_callback_holder.append(callback)
        return True
    mock_client.subscribe.side_effect = mock_subscribe
    
    # 模拟一个会抛出 Runtime 崩溃的回调
    crash_callback = MagicMock(side_effect=RuntimeError("Camera disconnected during frame grab"))
    
    manager = OPCUAHandshakeManager(mock_config, crash_callback)
    manager.start()
    
    # 触发上升沿
    trigger_cb = trigger_callback_holder[0]
    trigger_cb(True)
    
    import time
    time.sleep(0.2)
    
    # 状态机由于推理异常，必须自愈回退到 IDLE，且 Done 必须被安全写回 False
    assert manager._state == "IDLE"
    assert written_values[manager.done_node] is False
    crash_callback.assert_called_once()
