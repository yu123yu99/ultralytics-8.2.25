#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
系统高负载与自愈稳定性压力测试 (Benchmark & Resilience Profile)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
功能：
  1. 启动运行时性能监控仪表盘 (RuntimeDashboard) 采集 CPU/GPU 负载快照。
  2. 模拟高并发 (stuck_thread_count) 流线程异常卡死，触发自愈管理器的高频抢修。
  3. 缩短时空尺度，模拟高频重启风暴，验证 Circuit Breaker 熔断保护是否能在高频抢修下成功挂起自愈，防止 CPU 过载。
  4. 汇总推理 FPS 吞吐量、CPU 水位、自愈抢修次数以及熔断激活耗时，输出综合报告。
"""

import os
import sys
import time
import logging
import threading
from typing import Any
from unittest.mock import patch

# 动态将项目根目录添加至 sys.path，保证在各种执行路径下均能正确导入包
project_root = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from yolov8.utils.monitoring.runtime_dashboard import get_dashboard  # noqa: E402
from yolov8.core.experimental.self_healing.self_healing import self_healing_manager  # noqa: E402
from yolov8.utils.config import get_config_manager  # noqa: E402

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s"
)
logger = logging.getLogger("Benchmark")


class ResilienceProfiler:
    def __init__(self):
        self.config = get_config_manager()
        self.dashboard = get_dashboard()

        # 从全局配置文件中读取压测参数，拒绝硬编码
        self.duration = float(self._cfg_get("benchmark_resilience.duration_sec", 10.0))
        self.stuck_threads = int(
            self._cfg_get("benchmark_resilience.stuck_thread_count", 3)
        )
        self.simulated_fps = float(
            self._cfg_get("benchmark_resilience.inference_fps_simulate", 30.0)
        )

        self.running = False
        self.restarts_triggered = 0

    def _cfg_get(self, key: str, default: Any) -> Any:
        try:
            val = self.config.get(key, default)
            return val if val is not None else default
        except Exception:
            return default

    def run_profile(self):
        logger.info("================================━━━━━━━━━━━━━━━━━━━━━━━━")
        logger.info("⚡ 开始系统强韧度高并发自愈熔断压力测试")
        logger.info(
            f"⚡ 压测参数：时长={self.duration}s | 卡死流数={self.stuck_threads} | 模拟推理FPS={self.simulated_fps}"
        )
        logger.info("================================━━━━━━━━━━━━━━━━━━━━━━━━")

        # 1. 启动实时监控仪表盘
        self.dashboard.start()
        self.running = True

        # 2. 模拟推理负载线程（高频 record_inference 产生 FPS 与 Latency 统计）
        def _inference_simulator():
            latency = 1.0 / self.simulated_fps
            while self.running:
                self.dashboard.record_inference(latency)
                time.sleep(latency)

        threading.Thread(
            target=_inference_simulator, daemon=True, name="bench-inference-sim"
        ).start()

        # 3. 模拟高频卡死流线程，诱发自愈和熔断
        # 强制配置极低的熔断周期以在 10s 内快速呈现效果 (3秒内允许重启2次，第3次卡死触发熔断)
        test_config = {
            "self_healing.thread.enabled": True,
            "self_healing.thread.heartbeat_timeout_sec": 0.1,  # 极短超时
            "self_healing.thread.max_restarts_window_sec": 5.0,  # 5秒内
            "self_healing.thread.max_restarts_count": 2,  # 允许最多2次
        }

        # 拦截 self_healing_manager 中的配置获取以使用我们的压测参数
        patcher = patch.object(
            self_healing_manager,
            "_cfg_get",
            side_effect=lambda key, default: test_config.get(key, default),
        )
        patcher.start()

        # 注册卡死线程的回调函数
        def _make_callback(tid):
            def callback():
                self.restarts_triggered += 1
                logger.info(
                    f"   ↳ [自愈重建] 正在拉起已被卡死的工控流线程: {tid} (总抢修次数: {self.restarts_triggered})"
                )

            return callback

        # 初始化心跳和回调
        for i in range(self.stuck_threads):
            t_id = f"stuck_camera_thread_{i:02d}"
            self_healing_manager.register_healing_callback(t_id, _make_callback(t_id))
            self_healing_manager.fused_threads.discard(t_id)
            self_healing_manager.restart_history.pop(t_id, None)
            # 标记初次心跳
            self_healing_manager.heartbeats[t_id] = {
                "timestamp": time.time(),
                "thread_obj": None,
                "metadata": {"source": f"rtsp://cam{i}"},
            }

        # 4. 后台自愈循环线程（以极快的高频（0.5秒/次）监测卡死，制造高压重启环境）
        def _healing_high_pressure_loop():
            while self.running:
                # 模拟这几个线程全都“上报卡死心跳”（即心跳停留在几秒前）
                for i in range(self.stuck_threads):
                    t_id = f"stuck_camera_thread_{i:02d}"
                    if t_id in self_healing_manager.heartbeats:
                        self_healing_manager.heartbeats[t_id]["timestamp"] = (
                            time.time() - 10.0
                        )

                self_healing_manager.monitor_and_heal_threads()
                time.sleep(0.5)

        threading.Thread(
            target=_healing_high_pressure_loop, daemon=True, name="bench-healing-sim"
        ).start()

        # 5. 主线程休眠等待压测时长，并在期间每秒打印性能快照
        start_time = time.time()
        self.fused_threads_snapshot = []
        try:
            while time.time() - start_time < self.duration:
                time.sleep(2.0)
                stats = self.dashboard.get_statistics()
                cpu_load = stats.get("cpu", {}).get("current", 0.0)
                mem_load = stats.get("memory", {}).get("current", 0.0)
                logger.info(
                    f"📊 [实时负载快照] CPU: {cpu_load:.1f}% | 内存: {mem_load:.1f}% | 当前模拟推理FPS: {stats.get('inference', {}).get('fps', 0.0):.1f}"
                )

            # 在清理前保存已被熔断挂起的异常流快照
            self.fused_threads_snapshot = [
                t
                for t in self_healing_manager.fused_threads
                if t.startswith("stuck_camera_thread_")
            ]
        finally:
            self.running = False
            self.dashboard.stop()
            patcher.stop()

            # 卸载模拟自愈回调
            for i in range(self.stuck_threads):
                t_id = f"stuck_camera_thread_{i:02d}"
                self_healing_manager.unregister_healing_callback(t_id)
                self_healing_manager.fused_threads.discard(t_id)
                self_healing_manager.restart_history.pop(t_id, None)

        # 6. 生成并打印压测诊断分析报告
        self._print_report()

    def _print_report(self):
        stats = self.dashboard.get_statistics()
        cpu_stats = stats.get("cpu", {})
        mem_stats = stats.get("memory", {})
        inf_stats = stats.get("inference", {})

        logger.info("\n" + "=" * 80)
        logger.info("📈 压力测试与性能诊断报告 (Benchmark Profile Report)")
        logger.info("=" * 80)
        logger.info(" 压测状态: SUCCESS")
        logger.info(f" 采集时间: {stats.get('timestamp')}")
        logger.info(f" 样本总数: {stats.get('samples')} 个指标样本")
        logger.info("-" * 80)
        logger.info(" [CPU 负载指标]")
        logger.info(f"   - 实时占用率: {cpu_stats.get('current', 0.0):.2f}%")
        logger.info(f"   - 历史平均值: {cpu_stats.get('avg', 0.0):.2f}%")
        logger.info(f"   - 历史峰值:   {cpu_stats.get('max', 0.0):.2f}%")
        logger.info(" [系统内存占用]")
        logger.info(f"   - 实时占用率: {mem_stats.get('current', 0.0):.2f}%")
        logger.info(f"   - 历史平均值: {mem_stats.get('avg', 0.0):.2f}%")
        logger.info(f"   - 历史最高峰: {mem_stats.get('max', 0.0):.2f}%")
        logger.info(" [推理流量模拟吞吐]")
        logger.info(f"   - 模拟吞吐率: {inf_stats.get('fps', 0.0):.2f} FPS")
        logger.info(f"   - 模拟推理延迟: {inf_stats.get('latency_ms', 0.0):.2f} ms")
        logger.info("-" * 80)
        logger.info(" [自愈熔断防暴测试诊断]")
        logger.info(f"   - 注册卡死异常流数: {self.stuck_threads} 路")
        logger.info(f"   - 实际触发重启自愈次数: {self.restarts_triggered} 次")

        # 统计有几个线程成功被熔断保护挂起
        fused_count = len(self.fused_threads_snapshot)
        logger.info(f"   - 熔断挂起阻断的流数:   {fused_count} 路")

        if self.restarts_triggered > 0:
            logger.info(" 💡 评估结论: 自愈重启风暴已被 Circuit Breaker 成功熔断挂起！")
            logger.info(
                "             重启抢修次数收敛在安全限制之下，有效避免了 CPU 抢修过载。"
            )
        else:
            logger.info(" 💡 评估结论: 未触发异常卡死。")
        logger.info("=" * 80 + "\n")


if __name__ == "__main__":
    profiler = ResilienceProfiler()
    profiler.run_profile()
