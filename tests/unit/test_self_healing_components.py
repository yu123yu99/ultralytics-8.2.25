#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tests/unit/test_self_healing_components.py - 对显存降级、VLM 指数退避与 OPC-UA 异步队列的自动化集成单元测试
"""
import time
import pytest
from unittest.mock import MagicMock, patch
from yolov8.core.inference.inference_gateway import InferenceGateway
from yolov8.core.vlm_rule_engine import VLMRuleEngine, VLMRule
from yolov8.core.protocols.opcua_client import OPCUAClient
from yolov8.utils.config import get_config

def test_inference_gateway_vram_degradation():
    """测试显存降级自愈算法的 imgsz 参数参数化拦截改写"""
    cfg = get_config()
    gateway = InferenceGateway.instance(cfg)

    # 模拟高水位，触发 imgsz 降级
    gateway._gpu_mem_orange_pct = 0.0
    gateway._degradation_ratio = 0.7

    mock_engine = MagicMock()
    mock_engine._execute_predict_original = MagicMock(return_value=(None, [], 5.0))

    # 执行推理，确保不被误判为静态引擎
    with patch.object(gateway, "_is_static_engine", return_value=False):
        gateway.execute_predict(mock_engine, source="dummy.jpg", imgsz=640)

    # 验证 imgsz 被改写为 448 (640 * 0.7)
    _, call_kwargs = mock_engine._execute_predict_original.call_args
    assert call_kwargs.get("imgsz") == 448

    # 恢复原状态以防影响后续测试
    gateway._gpu_mem_orange_pct = cfg.get("prediction.gpu_mem_orange_pct", 85.0)

def test_vlm_backoff_retry_logic():
    """测试 VLM 网络瞬断时的指数退避重试以及次数限制"""
    cfg = get_config()
    engine = VLMRuleEngine(cfg)

    # 创建一个测试规则
    rule = VLMRule(
        rule_id="test_retry_rule",
        name="Test Retry Logic",
        base_class="person",
        base_min_conf=0.3,
        vlm_prompt="Is there any hazard?",
        expected_keyword="yes",
        industrial_actions=[]
    )

    mock_vlm = MagicMock()
    calls = []

    # 前两次抛出异常，第三次成功
    def mock_analyze(frame, prompt):
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("API Rate Limit Exceeded")
        return "yes, hazard detected"

    mock_vlm.analyze = mock_analyze
    mock_vlm.backend = MagicMock()

    # 调整重试间隔为 0.01 秒以加快单测运行速度
    cfg.set("vlm.retry_max_attempts", 3)
    cfg.set("vlm.retry_initial_delay_sec", 0.01)
    cfg.set("vlm.retry_backoff_factor", 2.0)

    with patch.object(engine, "_get_vlm", return_value=mock_vlm):
        # 创建临时图片绕过存在性校验
        from pathlib import Path
        temp_img = Path("temp_unit_test.jpg")
        temp_img.touch()

        try:
            engine._vlm_verify_and_act(rule, str(temp_img), cam_id=0)
            assert len(calls) == 3, f"Expected 3 attempts, but got {len(calls)}"
        finally:
            if temp_img.exists():
                temp_img.unlink()

def test_opcua_async_queue_nonblocking():
    """测试 OPC-UA 客户端的队列无阻塞写入以及后台异步消费"""
    cfg = get_config()
    opcua = OPCUAClient.instance(cfg=cfg)

    opcua._connected = True
    # 强行模拟 asyncua 后台环境
    with patch("yolov8.core.protocols.opcua_client._BACKEND", "asyncua"), \
         patch.object(opcua, "_execute_write_node_sync") as mock_sync_write:

         # 启动后台工作线程
         opcua._stop_write.clear()
         import threading
         opcua._write_thread = threading.Thread(
             target=opcua._write_loop,
             name="OPCUAWriteWorkerUnit",
             daemon=True
         )
         opcua._write_thread.start()

         t0 = time.time()
         # 异步推送应该在一瞬间返回 (0ms 物理隔离)
         opcua.write_node("ns=2;i=50", 123, sync=False)
         t_elapsed = (time.time() - t0) * 1000.0
         assert t_elapsed < 5.0, f"Main thread blocked too long: {t_elapsed:.2f}ms"

         # 等待后台工作线程从队列中提取并消费该写操作
         time.sleep(0.1)
         mock_sync_write.assert_called_once_with("ns=2;i=50", 123)

         # 释放连接和关闭线程
         opcua.disconnect()


def test_self_healing_disk_cleanup(tmp_path):
    """测试磁盘空间自愈清理逻辑"""
    from yolov8.core.experimental.self_healing.self_healing import SelfHealingManager
    import os

    mgr = SelfHealingManager()
    
    test_dir = tmp_path / "test_cleanup"
    test_dir.mkdir()
    
    f1 = test_dir / "test1.log"
    f1.write_text("a" * 1000) 
    f2 = test_dir / "test2.png"
    f2.write_text("b" * 1000) 
    
    cfg_mock = {
        "self_healing.disk.enabled": True,
        "self_healing.disk.paths": [str(test_dir)],
        "self_healing.disk.max_size_mb": 0.00095, 
        "self_healing.disk.min_free_gb": 0.0001
    }
    
    def mock_get(key, default=None):
        return cfg_mock.get(key, default)
        
    with patch.object(mgr, "_cfg_get", side_effect=mock_get):
        result = mgr.heal_disk_space()
        
        assert result["status"] == "success"
        assert result["cleaned_files_count"] >= 1
        
        remaining_files = os.listdir(str(test_dir))
        assert len(remaining_files) < 2


def test_self_healing_thread_stuck():
    """测试线程卡死自愈重建"""
    from yolov8.core.experimental.self_healing.self_healing import SelfHealingManager
    
    mgr = SelfHealingManager()
    
    called = []
    def mock_heal_callback():
        called.append(True)
        
    mgr.report_heartbeat("stuck_thread_1", metadata={"source": "cam0"})
    mgr.register_healing_callback("stuck_thread_1", mock_heal_callback)
    
    mgr.heartbeats["stuck_thread_1"]["timestamp"] = time.time() - 20.0
    
    cfg_mock = {
        "self_healing.thread.enabled": True,
        "self_healing.thread.heartbeat_timeout_sec": 15.0
    }
    
    def mock_get(key, default=None):
        return cfg_mock.get(key, default)
        
    with patch.object(mgr, "_cfg_get", side_effect=mock_get):
        res = mgr.monitor_and_heal_threads()
        
        assert "stuck_thread_1" in res["healed_threads"]
        assert len(called) == 1
        assert mgr.recovery_count == 1


def test_audit_logger_ledger_integrity(tmp_path):
    """测试可信防篡改哈希链审计日志完整性校验与篡改检测"""
    from yolov8.core.audit_logger import AuditLogger
    import sqlite3
    
    db_file = tmp_path / "test_audit.db"
    
    logger_inst = AuditLogger(db_path=str(db_file))
    
    try:
        logger_inst.log_ops_event("self_healing", {"msg": "heal disk"})
        logger_inst.log_ops_event("hot_reload", {"msg": "reload model"})
        logger_inst.log_ops_event("cluster_change", {"msg": "failover"})
        
        time.sleep(1.0)
        
        assert logger_inst.verify_ledger_integrity() is True
        
        conn = sqlite3.connect(str(db_file))
        conn.execute("UPDATE ops_events SET payload = ? WHERE id = 2", ('{"msg": "tampered content"}',))
        conn.commit()
        conn.close()
        
        assert logger_inst.verify_ledger_integrity() is False
        
    finally:
        logger_inst.close()
        if db_file.exists():
            db_file.unlink()


def test_watchdog_multigpu_monitoring():
    """测试硬件看门狗的多GPU温度采集：取各卡最高温度"""
    from yolov8.apps.hardware_watchdog import HardwareWatchdog
    
    # 用 mock 隔离 pynvml
    mock_pynvml = MagicMock()
    mock_pynvml.nvmlDeviceGetCount.return_value = 2
    mock_pynvml.nvmlDeviceGetHandleByIndex.side_effect = ["handle0", "handle1"]
    
    def mock_get_temp(handle, sensor):
        if handle == "handle0":
            return 45.0
        return 88.0  # 第二张卡温度更高
        
    mock_pynvml.nvmlDeviceGetTemperature.side_effect = mock_get_temp
    
    with patch.dict("sys.modules", {"pynvml": mock_pynvml}):
        wd = HardwareWatchdog(cfg=None)
        # 强制将 _nvml_ok 设置为 True，注入 mock 句柄
        wd._nvml_ok = True
        wd._nvml_handles = [(0, "handle0"), (1, "handle1")]
        
        highest_temp = wd._read_gpu_temp()
        assert highest_temp == 88.0, f"Expected highest temp 88.0, but got {highest_temp}"


def test_watchdog_config_hot_reload():
    """测试硬件看门狗通过 EventBus 的配置动态热更新生效"""
    from yolov8.apps.hardware_watchdog import HardwareWatchdog
    from yolov8.utils.common.event_bus import event_bus
    
    wd = HardwareWatchdog(cfg=None)
    # 原始黄色警戒温度是 75.0°C
    assert wd._config.temp_yellow == 75.0
    
    # 模拟 ConfigManager 发布热更新事件
    new_cfg_data = {
        "prediction": {"device": "cpu"},
        "hardware_watchdog": {
            "temp_yellow": 65.0,  # 修改为 65.0°C
            "temp_red": 80.0,
            "temp_critical": 88.0,
            "temp_cool": 60.0,
            "fps_full": 30.0,
            "fps_mid": 12.0,
            "fps_low": 5.0,
            "fps_minimal": 1.0,
            "poll_interval_sec": 3.0,
            "hysteresis_count": 2
        }
    }
    
    event_bus.publish("CONFIG_RELOADED", new_cfg_data, sender="ConfigManager")
    
    # 等待异步事件总线线程分发完成
    time.sleep(0.1)
    
    # 验证警报温度动态更新为 65.0°C 且无需重启
    assert wd._config.temp_yellow == 65.0
    assert wd._config.fps_mid == 12.0
    wd.stop()


def test_protocol_backpressure_events():
    """测试 OPC-UA/Modbus 客户端在发送队列满时，发布 PROTOCOL_BACKPRESSURE 事件"""
    from yolov8.core.protocols.opcua_client import OPCUAClient
    from yolov8.utils.common.event_bus import event_bus
    
    opcua = OPCUAClient(cfg=None)
    
    # 记录收到的 backpressure 事件
    received_events = []
    def on_backpressure(event):
        received_events.append(event)
        
    event_bus.subscribe("PROTOCOL_BACKPRESSURE", on_backpressure)
    
    try:
        # 将队列容量限制在 1
        opcua._task_queue = MagicMock()
        # 抛出 Queue.Full 异常
        import queue
        opcua._task_queue.put_nowait.side_effect = queue.Full()
        opcua._task_queue.maxsize = 1
        
        # 触发写任务，引起 queue.Full
        opcua._put_task({"type": "single", "node_id": "ns=2;i=10", "value": 1})
        
        # 延时等待事件在 EventBus 线程池中分发完成
        time.sleep(0.1)
        
        # 断言我们成功收到了反向流控报警事件
        assert len(received_events) == 1
        evt = received_events[0]
        assert evt.payload["protocol"] == "opcua"
        assert evt.payload["max_size"] == 1
    finally:
        event_bus.unsubscribe("PROTOCOL_BACKPRESSURE", on_backpressure)


def test_watchdog_backpressure_throttling():
    """测试硬件看门狗在监听到 PROTOCOL_BACKPRESSURE 事件后能够自动下调推理 FPS 限制并在冷却后恢复"""
    from yolov8.apps.hardware_watchdog import HardwareWatchdog
    from yolov8.utils.common.event_bus import event_bus
    
    wd = HardwareWatchdog(cfg=None)
    # 正常状态下限制应该为默认的 fps_full (30.0)
    assert wd.get_fps_limit() == 30.0
    
    # 模拟发布 PROTOCOL_BACKPRESSURE 事件
    event_bus.publish("PROTOCOL_BACKPRESSURE", {"protocol": "opcua"}, sender="OPCUAClient")
    
    # 等待异步事件总线线程分发完成
    time.sleep(0.1)
    
    # 应当触发限速，帧率降为 fps_mid (15.0)
    assert wd.get_fps_limit() == 15.0
    
    # 模拟冷却时间已过 (将 cooldown 缩短以便测试)
    wd._backpressure_cooldown_sec = 0.01
    time.sleep(0.02)
    
    # 冷却过后应当自愈恢复为 fps_full (30.0)
    assert wd.get_fps_limit() == 30.0
    wd.stop()


