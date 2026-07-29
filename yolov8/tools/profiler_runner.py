#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLO 视觉中枢 — 性能剖析与高强度压力测试工具 (profiler_runner.py)
"""

import cProfile
import pstats
import time
import argparse
import sys
import numpy as np
from pathlib import Path

# 添加项目根目录到 sys.path
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from yolov8.core.inference.inference_engine import InferenceEngine  # noqa: E402
from yolov8.utils.config import get_config_manager  # noqa: E402


def run_stress_test(engine: InferenceEngine, duration: float, batch_size: int = 1):
    print(
        f"[Stress Test] 开始进行高强度推理压测，持续时间: {duration} 秒，单次批量大小: {batch_size} ..."
    )
    dummy_img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)

    count = 0
    start_time = time.time()
    while time.time() - start_time < duration:
        source = [dummy_img] * batch_size if batch_size > 1 else dummy_img
        engine.predict(source, imgsz=640)
        count += 1

    elapsed = time.time() - start_time
    fps = (count * batch_size) / elapsed
    print(
        f"[Stress Test] 压测完成！共执行了 {count} 次推理，总处理帧数 {count * batch_size} 帧，耗时 {elapsed:.2f} 秒，平均推理 FPS: {fps:.2f}"
    )


def main():
    parser = argparse.ArgumentParser(description="YOLOv8 Performance Profiler")
    parser.add_argument(
        "--duration", type=float, default=5.0, help="Stress test duration in seconds"
    )
    parser.add_argument(
        "--batch-size", type=int, default=1, help="Inference batch size"
    )
    parser.add_argument(
        "--model", type=str, default=None, help="Path to model weights (.pt)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="profiler_results.prof",
        help="Output profiler report file",
    )
    args = parser.parse_args()

    config = get_config_manager()
    engine = InferenceEngine(config)

    model_path = args.model
    # 加载模型
    print("[Info] 正在加载模型中...")
    engine.load_model(model_path)

    # 预热首帧
    print("[Info] 正在预热第一帧...")
    engine.predict(np.zeros((640, 640, 3), dtype=np.uint8), imgsz=640)

    # 开始 cProfile 监测
    prof = cProfile.Profile()
    prof.enable()

    run_stress_test(engine, args.duration, args.batch_size)

    prof.disable()

    # 保存剖析结果并输出统计
    prof.dump_stats(args.output)
    print(f"[Stats] 剖析结果已保存至 {args.output}")
    print("\n========= Top 20 耗时函数统计 =========")
    stats = pstats.Stats(prof).sort_stats(pstats.SortKey.CUMULATIVE)
    stats.print_stats(20)


if __name__ == "__main__":
    main()
