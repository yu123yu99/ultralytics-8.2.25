#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Readiness checks for external YOLO ecosystem bridges."""
from __future__ import annotations

from pathlib import Path

from yolov8.utils.yolo_ecosystem_runtime import EcosystemRuntimeInfo
from yolov8.adapters.yolo_ecosystem_bridge_common import (
    _resolve_darknet_cfg,
    _resolve_ppyoloe_cfg,
    _resolve_yolor_cfg,
    _resolve_yolor_hyp,
    _resolve_yolo_nas_variant,
    _resolve_yolox_variant,
)


BRIDGED_ECOSYSTEM_FAMILIES = ("yolor", "yolov3", "yolov4", "yolox", "yolo_nas", "ppyoloe")


def ecosystem_bridge_ready(
    family: str | None,
    *,
    task_type: str | None = "detect",
    runtime: EcosystemRuntimeInfo | None = None,
    model_path: str | Path | None = None,
) -> bool:
    normalized_family = str(family or "").strip().lower()
    normalized_task = str(task_type or "detect").strip().lower()
    if normalized_family not in BRIDGED_ECOSYSTEM_FAMILIES:
        return False
    if normalized_task != "detect":
        return False
    if runtime is None:
        return True
    if not (runtime.available and runtime.can_train and runtime.can_val):
        return False
    if normalized_family == "yolor":
        return bool(_resolve_yolor_cfg(runtime, str(model_path or ""))) and bool(
            _resolve_yolor_hyp(runtime, 640)
        )
    if normalized_family in {"yolov3", "yolov4"}:
        return bool(_resolve_darknet_cfg(runtime, normalized_family, str(model_path or "")))
    if normalized_family == "yolox":
        return bool(_resolve_yolox_variant(str(model_path or "")))
    if normalized_family == "yolo_nas":
        return bool(_resolve_yolo_nas_variant(str(model_path or "")))
    if normalized_family == "ppyoloe":
        return bool(_resolve_ppyoloe_cfg(runtime, str(model_path or "")))
    return False

def build_ecosystem_bridge_reason(
    runtime: EcosystemRuntimeInfo,
    *,
    task_type: str | None = "detect",
    model_path: str | Path | None = None,
) -> str:
    if not runtime.available:
        return runtime.describe()

    normalized_task = str(task_type or "detect").strip().lower()
    if normalized_task != "detect":
        return f"{runtime.display_name} 当前只接入了 detect 训练/验证桥接，暂不支持 {normalized_task} 任务。"

    if runtime.family not in BRIDGED_ECOSYSTEM_FAMILIES:
        return (
            f"已识别到 {runtime.display_name} runtime，当前版本先完成生态识别、设置与前置灰置；"
            "执行桥接将在后续阶段继续接入。"
        )

    if not runtime.can_train or not runtime.can_val:
        return runtime.describe()

    family = str(runtime.family or "").strip().lower()
    if family == "yolor":
        if not _resolve_yolor_cfg(runtime, str(model_path or "")):
            return f"{runtime.display_name} 缺少可用的 cfg 配置文件，当前权重还不能进入统一训练/验证桥接。"
        if not _resolve_yolor_hyp(runtime, 640):
            return f"{runtime.display_name} 缺少可用的 hyp 超参文件，当前权重还不能进入统一训练/验证桥接。"
    elif family in {"yolov3", "yolov4"}:
        if not _resolve_darknet_cfg(runtime, family, str(model_path or "")):
            return f"{runtime.display_name} 缺少与当前权重匹配的 Darknet cfg 文件，当前还不能进入统一训练/验证桥接。"
    elif family == "yolox":
        if not _resolve_yolox_variant(str(model_path or "")):
            return f"{runtime.display_name} 当前只接入 yolox_nano/tiny/s/m/l/x detect 权重桥接。"
    elif family == "yolo_nas":
        if not _resolve_yolo_nas_variant(str(model_path or "")):
            return f"{runtime.display_name} 当前只接入 yolo_nas_s/m/l detect 权重桥接。"
    elif family == "ppyoloe":
        if not _resolve_ppyoloe_cfg(runtime, str(model_path or "")):
            return "PP-YOLOE 缺少与当前权重匹配的 config 文件，当前还不能进入统一训练/验证桥接。"
    return ""
