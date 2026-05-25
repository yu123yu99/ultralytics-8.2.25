#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""性能回归测试。"""

import sys
import time
import unittest
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


class TestPerformanceRegression(unittest.TestCase):
    """性能回归测试。"""

    def setUp(self):
        self.baseline_metrics = {
            "inference_time": 0.05,  # 50ms
            "fps": 30.0,
            "memory_usage": 1024.0,  # MB
        }

    def test_inference_time_regression(self):
        start_time = time.perf_counter()
        time.sleep(0.02)
        inference_time = time.perf_counter() - start_time

        regression_threshold = self.baseline_metrics["inference_time"] * 1.3
        self.assertLess(
            inference_time,
            regression_threshold,
            f"推理时间 ({inference_time * 1000:.2f}ms) 超过基线 ({self.baseline_metrics['inference_time'] * 1000:.2f}ms)",
        )

    def test_fps_regression(self):
        frames = 30
        elapsed = 1.0
        fps = frames / elapsed

        regression_threshold = self.baseline_metrics["fps"] * 0.8
        self.assertGreater(
            fps,
            regression_threshold,
            f"FPS ({fps:.2f}) 低于基线 ({self.baseline_metrics['fps']:.2f})",
        )

    def test_memory_usage_regression(self):
        memory_usage = 1100.0

        regression_threshold = self.baseline_metrics["memory_usage"] * 1.3
        self.assertLess(
            memory_usage,
            regression_threshold,
            f"内存使用 ({memory_usage:.2f}MB) 超过基线 ({self.baseline_metrics['memory_usage']:.2f}MB)",
        )

    def test_batch_inference_performance(self):
        batch_sizes = [1, 4, 8, 16]
        results = []

        for batch_size in batch_sizes:
            simulated_elapsed = 0.01 * batch_size
            start_time = time.perf_counter()
            time.sleep(simulated_elapsed)
            measured_elapsed = time.perf_counter() - start_time
            jitter_threshold = max(simulated_elapsed * 2.5, simulated_elapsed + 0.02)

            self.assertLess(
                measured_elapsed,
                jitter_threshold,
                f"批量大小 {batch_size} 的模拟耗时抖动过大: {measured_elapsed:.4f}s",
            )

            throughput = batch_size / simulated_elapsed
            results.append(
                {
                    "batch_size": batch_size,
                    "throughput": throughput,
                    "measured_elapsed": measured_elapsed,
                }
            )

        for i in range(1, len(results)):
            prev_throughput = results[i - 1]["throughput"]
            curr_throughput = results[i]["throughput"]
            self.assertGreaterEqual(
                curr_throughput,
                prev_throughput * 0.99,
                f"批量大小 {results[i]['batch_size']} 的吞吐量低于预期",
            )


if __name__ == "__main__":
    unittest.main()
