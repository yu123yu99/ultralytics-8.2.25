#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8 工业级多智能体协同控制系统 — 综合性能分析评测脚本
"""

import sys
from pathlib import Path

# 将项目根目录加入 sys.path
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from yolov8.utils.profiler import ComprehensiveProfiler  # noqa: E402
from yolov8.optimization.layer_profiler_engine import profile_model  # noqa: E402
from yolov8.config.config_utils import GUIConfigManager  # noqa: E402


def run_system_profile():
    print("=" * 70)
    print(" YOLOv8 工业级多智能体协同控制系统 — 性能压力与瓶颈分析 ")
    print("=" * 70)

    # 找到 yolov8n.pt 权重路径
    model_path = project_root / "yolov8" / "weights" / "yolov8n.pt"
    if not model_path.exists():
        model_path = project_root / "weights" / "yolov8n.pt"  # 备用路径

    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        return

    # 1. 评测模型逐层推理耗时与资源消耗
    print("\n[1/2] 正在评估 YOLO 模型加载及推理的性能指标...")
    with ComprehensiveProfiler("YOLOv8n 模型推理与资源占用") as prof:
        # 对模型进行逐层耗时统计 (预热 2 次，重复 5 次，在 CPU 上执行)
        layer_stats = profile_model(
            model_path=str(model_path),
            input_size=(1, 3, 640, 640),
            warmup=2,
            repeat=5,
            device_str="cpu",
        )

    # 打印耗时前 5 的网络层
    print("\n--- 推理延迟最高的前 5 个网络层 ---")
    for idx, stat in enumerate(layer_stats[:5]):
        print(
            f"排名 {idx + 1}: 层名={stat.name} | 类型={stat.type_name} | 参数量={stat.params} | 平均延迟={stat.latency_ms:.2f}ms | 输出形状={stat.output_shape}"
        )

    # 打印 ComprehensiveProfiler 报告
    prof.print_report(top_n=5)

    # 2. 评测配置系统（GUIConfigManager）吞吐效率
    print("\n[2/2] 正在评估 GUIConfigManager 配置读写及同步延迟...")
    with ComprehensiveProfiler("GUI 配置文件高频读写性能") as config_prof:
        config = GUIConfigManager()

        # 模拟高频读写 1000 次
        for _ in range(1000):
            # 高频读取
            val = config.get("prediction.conf", 0.25)
            # 高频写入（仅写入内存，不保存到磁盘）
            config.set("prediction.conf", val)

        # 模拟保存到磁盘 10 次
        for _ in range(10):
            config.save()

    config_prof.print_report(top_n=5)

    print("\n" + "=" * 70)
    print(" 性能压力测试与分析报告完成！ ")
    print("=" * 70)


if __name__ == "__main__":
    run_system_profile()
