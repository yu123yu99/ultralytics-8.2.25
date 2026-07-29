#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8 工业级多智能体协同控制系统 — 外部生态多模型适配矩阵验证脚本
"""

import sys
from pathlib import Path

# 将项目根目录加入 sys.path
project_root = Path(__file__).resolve().parents[2]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from yolov8.utils.yolo_family_adapter import (  # noqa: E402
    build_yolo_support_matrix,
    build_model_profile,
    is_legacy_yolo_family,
    is_external_yolo_family,
)


def validate_support_matrix():
    print("=" * 70)
    print(" YOLOv8 工业级多智能体协同控制系统 — 适配矩阵自检 ")
    print("=" * 70)

    # 1. 自动生成多模型生态支持矩阵
    print("\n[1/3] 正在加载并构建 YOLO 支持矩阵(Support Matrix)...")
    matrix = build_yolo_support_matrix()
    print(f"成功扫描到 {len(matrix)} 个家族/任务映射项。")

    # 打印前 10 个支持项的能力清单
    print(
        "\n%-18s | %-12s | %-8s | %-8s | %-8s | %-8s | %-8s"
        % ("模型版本/名称", "任务类型", "训练", "验证", "预测", "跟踪", "导出")
    )
    print("-" * 80)
    for profile in matrix[:10]:
        print(
            "%-20s | %-14s | %-8s | %-8s | %-8s | %-8s | %-8s"
            % (
                profile.version,
                profile.task_label,
                "√" if profile.supports_train else "x",
                "√" if profile.supports_val else "x",
                "√" if profile.supports_predict else "x",
                "√" if profile.supports_track else "x",
                "√" if profile.supports_export else "x",
            )
        )

    # 2. 单独针对关键模型实例进行适配检测
    print("\n[2/3] 正在对关键网络模型执行深度适配画像评估...")
    test_models = [
        "yolov8n.pt",
        "FastSAM-s.pt",
        "rtdetr-l.pt",
        "yolov8n-seg.pt",
    ]

    for model_name in test_models:
        model_path = project_root / "yolov8" / "weights" / model_name
        if not model_path.exists():
            model_path = project_root / "weights" / model_name

        if model_path.exists():
            profile = build_model_profile(model_path)
            print(f"\n模型: {model_name}")
            print(f"  ├─ 家族分类: {profile.family} (版本: {profile.version})")
            print(f"  ├─ 任务类型: {profile.task_label} (ID: {profile.task_type})")
            print(f"  ├─ 加载器: {profile.loader_name} (源自: {profile.source_module})")
            if profile.notes:
                print(f"  ├─ 适配备注: {'; '.join(profile.notes)}")
        else:
            print(f"\n模型: {model_name} (未在 weights 目录中找到，跳过深度自检)")

    # 3. 校验生态模型与旧版模型适配标识
    print("\n[3/3] 校验生态与旧版判定标识...")
    legacy_families = ["yolov5", "yolov6", "yolov7", "yolov9"]
    external_families = ["ppyoloe", "yolox", "yolor", "yolo_nas"]

    for fam in legacy_families:
        if not is_legacy_yolo_family(fam):
            raise RuntimeError(f"Legacy YOLO family {fam} check failed!")
    for fam in external_families:
        if not is_external_yolo_family(fam):
            raise RuntimeError(f"External YOLO family {fam} check failed!")

    print("判定标识测试通过！")

    print("\n" + "=" * 70)
    print(" 适配矩阵自检完成！所有判定模块正常。 ")
    print("=" * 70)


if __name__ == "__main__":
    validate_support_matrix()
