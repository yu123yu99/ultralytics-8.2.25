# -*- coding: utf-8 -*-
"""
yolov8/tests/test_system_resilience.py — 系统并发与容灾集成测试
"""
import time
import pytest
import threading
import numpy as np
from unittest.mock import MagicMock, patch

from yolov8.core.inference.inference_gateway import InferenceGateway
from yolov8.utils.position_3d_estimator import StereoDepthEstimator
from yolov8.vlm.llava_backend import LLaVABackend
from yolov8.core.vlm_rule_engine import VLMRuleEngine, VLMRule

def test_inference_gateway_memory_breaker():
    """测试推理网关内存熔断熔断自保护机制"""
    gateway = InferenceGateway.instance()

    # 模拟内存使用率超限
    with patch("psutil.virtual_memory") as mock_mem:
        mock_mem.return_value.percent = 99.0
        with pytest.raises(RuntimeError) as exc_info:
            gateway.check_memory_breaker()
        assert "SYSTEM MELTDOWN" in str(exc_info.value)

    # 模拟 GPU 显存使用率超限
    with patch("psutil.virtual_memory") as mock_mem, \
         patch("torch.cuda.is_available", return_value=True), \
         patch("torch.cuda.current_device", return_value=0), \
         patch("torch.cuda.mem_get_info", return_value=(100 * 1024**2, 1000 * 1024**2)):
        mock_mem.return_value.percent = 50.0  # 保证系统内存正常
        # 显存被占用了 900M/1000M = 90% (等于或超过配置的 max_gpu_mem_pct=90.0)
        with pytest.raises(RuntimeError) as exc_info:
            gateway.check_memory_breaker()
        assert "GPU MELTDOWN" in str(exc_info.value)


def test_inference_gateway_concurrency_lock():
    """测试推理网关的并发锁排队机制"""
    gateway = InferenceGateway.instance()
    engine_mock = MagicMock()

    # 模拟底层的 YOLO 推理耗时 100ms
    def slow_predict(source, **kwargs):
        time.sleep(0.1)
        return "result"
    engine_mock._execute_predict_original = slow_predict

    active_threads = []
    execution_start_times = []

    def worker():
        gateway.execute_predict(engine_mock, np.zeros((10, 10, 3), dtype=np.uint8))
        execution_start_times.append(time.time())

    # 启动 3 个线程并发进行推理
    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t3 = threading.Thread(target=worker)

    t1.start()
    t2.start()
    t3.start()

    t1.join()
    t2.join()
    t3.join()

    # 排队时各次推理开始的间距应该大于等于 100ms
    execution_start_times.sort()
    diff1 = execution_start_times[1] - execution_start_times[0]
    diff2 = execution_start_times[2] - execution_start_times[1]

    assert diff1 >= 0.08  # 略微放宽网络和线程切换抖动误差
    assert diff2 >= 0.08


def test_stereo_depth_estimator():
    """测试双目立体测距深度生成"""
    estimator = StereoDepthEstimator(baseline_mm=60.0, focal_length_px=718.856)

    # 构建左右虚拟拼接图像 (左右半幅高度一致，横向半宽)
    left_img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    right_img = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)

    depth_map = estimator.compute_depth(left_img, right_img)
    assert depth_map.shape == (100, 100)
    assert np.all(depth_map >= 0.0)


def test_llava_backend_quantization_and_mock_fallback():
    """测试 LLaVABackend 在无显卡或未安装依赖下的 Mock 安全降级"""
    backend = LLaVABackend()

    # 模拟导入失败或未搭载 CUDA
    with patch("transformers.AutoProcessor.from_pretrained", side_effect=ImportError("No module named transformers")):
        backend.load_model(precision="int4")
        assert backend.model == "MockLocalLLaVAInstance"

        # 检验其推理调用是否能走到 Mock 模式的兜底
        res = backend.analyze_image("dummy.jpg", "是否有异常")
        assert "[LLaVA 本地响应]" in res


def test_vlm_engine_conservative_fallback():
    """测试当 VLM 故障崩溃时，VLMRuleEngine 是否触发了保守型报警兜底机制"""
    config_mock = MagicMock()
    config_mock.get.return_value = True  # vlm.conservative_fallback_on_failure = True

    engine = VLMRuleEngine(cfg=config_mock)

    rule = VLMRule(
        rule_id="test_rule",
        name="测试越界",
        base_class="person",
        base_min_conf=0.3,
        vlm_prompt="是否有越界人员",
        expected_keyword="是"
    )

    # 注入一个 modbus 动作，验证它在崩溃时是否依然被强制执行
    action_mock = MagicMock()
    rule.industrial_actions = [{"type": "mock_action"}]
    engine.register_rule(rule)

    # 模拟 VLM 请求崩溃 (VLMManager.analyze 抛出异常)
    vlm_manager_mock = MagicMock()
    vlm_manager_mock.analyze.side_effect = RuntimeError("VLM Server Timeout")

    with patch.object(engine, "_get_vlm", return_value=vlm_manager_mock), \
         patch("pathlib.Path.exists", return_value=True), \
         patch.object(engine, "_execute_industrial_actions") as mock_actions:

        # 触发 VLM 验证
        engine._vlm_verify_and_act(rule, "dummy.jpg", cam_id=0)

        # 验证是否触发了兜底执行
        mock_actions.assert_called_once_with(rule)
