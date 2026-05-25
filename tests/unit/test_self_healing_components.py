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

    # 执行推理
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
