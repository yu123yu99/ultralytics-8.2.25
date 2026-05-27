#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Quick action registry for the primary GUI command center."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class QuickActionSpec:
    action_id: str
    label: str
    description: str
    target_kind: str
    target: str
    shortcut: str
    keywords: str


QUICK_ACTIONS: tuple[QuickActionSpec, ...] = (
    QuickActionSpec(
        action_id="image_detection",
        label="图像检测",
        description="选择本地图片或目录，在主控台中启动目标检测。",
        target_kind="media_file",
        target="home",
        shortcut="Ctrl+I",
        keywords="image picture 图片 检测 推理",
    ),
    QuickActionSpec(
        action_id="video_analysis",
        label="视频分析",
        description="打开目标跟踪页面，对本地视频进行逐帧分析。",
        target_kind="page",
        target="track",
        shortcut="Ctrl+V",
        keywords="video 视频 分析 跟踪 track",
    ),
    QuickActionSpec(
        action_id="realtime_stream",
        label="实时推流",
        description="进入感知接入中心，管理摄像头与 RTSP 流。",
        target_kind="page",
        target="rtsp_manager",
        shortcut="Ctrl+S",
        keywords="stream rtsp camera 摄像头 实时 推流",
    ),
    QuickActionSpec(
        action_id="batch_inference",
        label="批量推理",
        description="打开批量处理对话框，处理多张图片或目录。",
        target_kind="dialog",
        target="batch_process",
        shortcut="Ctrl+B",
        keywords="batch 批量 推理 图片 目录",
    ),
    QuickActionSpec(
        action_id="model_training",
        label="模型训练",
        description="进入训练管理页面，配置数据集与训练参数。",
        target_kind="page",
        target="train",
        shortcut="Ctrl+T",
        keywords="train training 训练 微调",
    ),
    QuickActionSpec(
        action_id="performance_evaluation",
        label="效能评估",
        description="进入模型评估中心，运行验证集指标评估。",
        target_kind="page",
        target="validate",
        shortcut="Ctrl+E",
        keywords="evaluate validate profiler mAP Recall 评估 验证 性能",
    ),
)

QUICK_ACTION_BY_ID = {action.action_id: action for action in QUICK_ACTIONS}


def get_quick_action(action_id: str) -> QuickActionSpec | None:
    return QUICK_ACTION_BY_ID.get(action_id)


def iter_quick_action_command_targets() -> tuple[tuple[str, str, str, str], ...]:
    return tuple(
        (
            action.action_id,
            action.label,
            "快速入口",
            f"{action.keywords} {action.description}",
        )
        for action in QUICK_ACTIONS
    )


__all__ = [
    "QUICK_ACTIONS",
    "QUICK_ACTION_BY_ID",
    "QuickActionSpec",
    "get_quick_action",
    "iter_quick_action_command_targets",
]
