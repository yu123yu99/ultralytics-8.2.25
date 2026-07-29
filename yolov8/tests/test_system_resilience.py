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

    with (
        patch.object(gateway, "_max_sys_mem_pct", 92.0),
        patch.object(gateway, "_max_gpu_mem_pct", 90.0),
    ):
        # 模拟内存使用率超限
        with patch("psutil.virtual_memory") as mock_mem:
            mock_mem.return_value.percent = 99.0
            with pytest.raises(RuntimeError) as exc_info:
                gateway.check_memory_breaker()
            assert "SYSTEM MELTDOWN" in str(exc_info.value)

        # 模拟 GPU 显存使用率超限
        with (
            patch("psutil.virtual_memory") as mock_mem,
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.current_device", return_value=0),
            patch(
                "torch.cuda.mem_get_info", return_value=(100 * 1024**2, 1000 * 1024**2)
            ),
        ):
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
    with patch(
        "transformers.AutoProcessor.from_pretrained",
        side_effect=ImportError("No module named transformers"),
    ):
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
        expected_keyword="是",
    )

    # 注入一个 modbus 动作，验证它在崩溃时是否依然被强制执行
    rule.industrial_actions = [{"type": "mock_action"}]
    engine.register_rule(rule)

    # 模拟 VLM 请求崩溃 (VLMManager.analyze 抛出异常)
    vlm_manager_mock = MagicMock()
    vlm_manager_mock.analyze.side_effect = RuntimeError("VLM Server Timeout")

    with (
        patch.object(engine, "_get_vlm", return_value=vlm_manager_mock),
        patch("pathlib.Path.exists", return_value=True),
        patch.object(engine, "_execute_industrial_actions") as mock_actions,
    ):
        # 触发 VLM 验证
        engine._vlm_verify_and_act(rule, "dummy.jpg", cam_id=0)

        # 验证兜底执行仍被触发，但不再把未显式允许的动作直接下发到工业执行。
        mock_actions.assert_called_once()
        fallback_rule = mock_actions.call_args.args[0]
        assert fallback_rule.rule_id == rule.rule_id
        assert fallback_rule.industrial_actions == []


def test_self_healing_circuit_breaker():
    """测试自愈管理器的流线程重启熔断机制 (Circuit Breaker)"""
    from yolov8.core.experimental.self_healing.self_healing import self_healing_manager

    thread_id = "test_flaky_rtsp_thread"

    # 模拟配置：允许 180 秒内最多重启 2 次
    with patch.object(
        self_healing_manager,
        "_cfg_get",
        side_effect=lambda key, default: {
            "self_healing.thread.enabled": True,
            "self_healing.thread.heartbeat_timeout_sec": 0.1,  # 秒级超时
            "self_healing.thread.max_restarts_window_sec": 180.0,
            "self_healing.thread.max_restarts_count": 2,
        }.get(key, default),
    ):
        restart_calls = 0

        def fake_restart_callback():
            nonlocal restart_calls
            restart_calls += 1

        self_healing_manager.register_healing_callback(thread_id, fake_restart_callback)
        self_healing_manager.fused_threads.discard(thread_id)
        self_healing_manager.restart_history.pop(thread_id, None)

        try:
            # 1. 模拟线程上报了一次过期的心跳 (10s 前)
            self_healing_manager.heartbeats[thread_id] = {
                "timestamp": time.time() - 10.0,
                "thread_obj": None,
                "metadata": {},
            }

            # 第一次检测卡死，触发重启自愈
            res = self_healing_manager.monitor_and_heal_threads()
            assert restart_calls == 1
            assert thread_id in res["healed_threads"]
            assert thread_id not in self_healing_manager.fused_threads

            # 2. 模拟线程重启后依然没有正常跳动，再次过期
            self_healing_manager.heartbeats[thread_id]["timestamp"] = time.time() - 10.0

            # 第二次检测卡死，触发重启自愈
            res = self_healing_manager.monitor_and_heal_threads()
            assert restart_calls == 2
            assert thread_id in res["healed_threads"]
            assert thread_id not in self_healing_manager.fused_threads

            # 3. 第三次卡死，此时应该触发熔断 (超出 max_restarts_count=2)
            self_healing_manager.heartbeats[thread_id]["timestamp"] = time.time() - 10.0
            res = self_healing_manager.monitor_and_heal_threads()

            # 重启回调不会再被执行 (restart_calls 依然是 2)
            assert restart_calls == 2
            assert thread_id not in res["healed_threads"]
            # 成功置入熔断集合
            assert thread_id in self_healing_manager.fused_threads

            # 4. 测试重置熔断器
            self_healing_manager.reset_circuit_breaker(thread_id)
            assert thread_id not in self_healing_manager.fused_threads

            # 重置后，第四次卡死就可以再次成功执行一次自愈
            self_healing_manager.heartbeats[thread_id]["timestamp"] = time.time() - 10.0
            res = self_healing_manager.monitor_and_heal_threads()
            assert restart_calls == 3
            assert thread_id in res["healed_threads"]

        finally:
            self_healing_manager.unregister_healing_callback(thread_id)
            self_healing_manager.fused_threads.discard(thread_id)
            self_healing_manager.restart_history.pop(thread_id, None)


def test_cluster_ha_failover_limits():
    """测试集群HA控制器在漂移调度时的负载分值计算与温度上限规避"""
    from yolov8.core.cluster_ha_manager import ClusterHAController
    from yolov8.core.cluster_task_engine import TaskSpec

    controller = ClusterHAController.instance()

    # 注入测试专属 HA 配置参数
    controller._cpu_weight = 0.4
    controller._gpu_weight = 0.6
    controller._assigned_task_weight = 30.0
    controller._max_gpu_temp_limit = 85.0
    controller._reassign_cooldown = 0.1  # 极短冷却

    # 模拟两个节点信息：
    # 节点 A (ip="192.168.1.100"): GPU 温度高 (88.0°C)，但空闲 (cpu=10%, gpu=10%) -> 超温熔断规避
    # 节点 B (ip="192.168.1.101"): GPU 温度低 (60.0°C)，空闲 (cpu=20%, gpu=20%) -> 应该选为首选
    mock_nodes = {
        "node_a": {
            "ip": "192.168.1.100",
            "hostname": "NodeA",
            "status": "ONLINE",
            "cpu_pct": 10.0,
            "gpu_pct": 10.0,
            "gpu_temp": 88.0,
        },
        "node_b": {
            "ip": "192.168.1.101",
            "hostname": "NodeB",
            "status": "ONLINE",
            "cpu_pct": 20.0,
            "gpu_pct": 20.0,
            "gpu_temp": 60.0,
        },
    }

    client_class = controller._dispatch_task_to_node.__func__.__globals__[
        "ClusterMasterClient"
    ]
    with (
        patch.object(controller.discovery, "get_nodes", return_value=mock_nodes),
        patch.object(client_class, "send_task") as mock_send,
        patch.object(client_class, "stop_task") as mock_stop,
    ):
        # 注册一个需要 GPU 设备的任务
        spec = TaskSpec(
            task_id="test_ha_task",
            source="rtsp://dummy",
            model_path="dummy.pt",
            device="0",  # 需要GPU
        )

        controller._active_tasks.clear()
        controller._task_cooldowns.clear()

        controller.register_task(spec)

        # 第一次执行 checks：由于未分配，自动寻找节点 B（因为节点 A GPU 温度过高触发熔断规避）
        controller._run_ha_checks()

        # 确认选定了节点 B
        task_info = controller._active_tasks["test_ha_task"]
        assert task_info["assigned_ip"] == "192.168.1.101"
        assert task_info["is_active"] is True
        mock_send.assert_called_once()

        # 2. 模拟网络异常派发失败
        mock_send.reset_mock()
        mock_send.side_effect = RuntimeError("Socket connection failed")

        # 标记为掉线重分配状态
        task_info["assigned_ip"] = None
        task_info["is_active"] = False
        time.sleep(0.15)  # 稍微等待超过冷却时间

        # 第二次执行 checks：由于 send 抛出异常，应该捕获并将状态重置，防止进入僵尸 Active 态
        controller._run_ha_checks()

        # 状态应该仍被重置为 None / False (即表示分发失败)
        assert task_info["assigned_ip"] is None
        assert task_info["is_active"] is False
        mock_stop.assert_not_called()
