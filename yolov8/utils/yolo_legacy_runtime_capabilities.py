#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Legacy YOLO capability gates and user-facing reasons."""
from __future__ import annotations

from pathlib import Path

from yolov8.utils.yolo_legacy_runtime_bridge import (
    _resolve_legacy_export_script,
    _resolve_legacy_predict_script,
)
from yolov8.utils.yolo_legacy_runtime_commands import _resolve_legacy_task_scripts
from yolov8.utils.yolo_legacy_runtime_common import _infer_legacy_task_type, _normalize_legacy_task
from yolov8.utils.yolo_legacy_runtime_constants import (
    LEGACY_YOLO_FAMILIES,
    _LEGACY_EXPORTABLE_FAMILIES,
    _LEGACY_EXPORT_FORMATS,
    _LEGACY_PREDICTABLE_FAMILIES,
    _LEGACY_TASK_LABELS,
)
from yolov8.utils.yolo_legacy_runtime_discovery import discover_legacy_runtime
from yolov8.utils.yolo_legacy_runtime_results import LegacyRuntimeConditionSnapshot, LegacyRuntimeInfo


def legacy_supported_tasks(
    family: str,
    *,
    config=None,
) -> tuple[str, ...]:
    runtime = discover_legacy_runtime(family, config=config)
    if not runtime.available:
        return ("detect",)
    supported = ["detect"]
    for task_type in ("classify", "segment"):
        train_script, val_script = _resolve_legacy_task_scripts(runtime, task_type)
        if train_script and val_script:
            supported.append(task_type)
    return tuple(supported)


def legacy_task_bridge_ready(
    family: str,
    *,
    task_type: str | None = "detect",
    runtime: LegacyRuntimeInfo | None = None,
    model_path: str | Path | None = None,
) -> bool:
    runtime = runtime or discover_legacy_runtime(family)
    if not runtime.available:
        return False
    normalized_task = _normalize_legacy_task(task_type or _infer_legacy_task_type(model_path or ""))
    train_script, val_script = _resolve_legacy_task_scripts(runtime, normalized_task)
    return bool(train_script and val_script)


def build_legacy_bridge_reason(
    runtime: LegacyRuntimeInfo,
    *,
    task_type: str | None = "detect",
    model_path: str | Path | None = None,
) -> str:
    if not runtime.available:
        return runtime.describe()

    normalized_task = _normalize_legacy_task(task_type or _infer_legacy_task_type(model_path or ""))
    if normalized_task == "detect":
        return ""

    train_script, val_script = _resolve_legacy_task_scripts(runtime, normalized_task)
    if train_script and val_script:
        return ""
    task_label = _LEGACY_TASK_LABELS.get(normalized_task, normalized_task)
    if normalized_task == "segment" and runtime.family == "yolov6":
        return f"{runtime.display_name} 当前未检测到兼容的 yolov6-seg / seg / segment 分支布局，" f"因此暂不放开 {task_label} 训练/验证。"
    if normalized_task == "segment" and runtime.family == "yolov7":
        return f"{runtime.display_name} 当前未检测到兼容的 mask 或 u7/seg 分支布局" "（含 seg 兼容布局），" f"因此暂不放开 {task_label} 训练/验证。"
    if normalized_task == "classify" and runtime.family == "yolov6":
        return (
            f"{runtime.display_name} 当前未检测到兼容的 cls/classify 分类分支布局"
            "（含 classification 兼容布局），"
            f"因此暂不放开 {task_label} 训练/验证。"
        )
    if normalized_task == "classify" and runtime.family == "yolov7":
        return (
            f"{runtime.display_name} 当前未检测到兼容的 cls/u7-cls 分类分支布局"
            "（含 classification 兼容布局），"
            f"因此暂不放开 {task_label} 训练/验证。"
        )
    return f"{runtime.display_name} 官方 legacy runtime 当前未提供 {task_label} 的统一训练/验证脚本，" "项目因此保持诚实灰置。"


def legacy_predict_bridge_ready(
    family: str,
    *,
    task_type: str | None = "detect",
    runtime: LegacyRuntimeInfo | None = None,
    model_path: str | Path | None = None,
) -> bool:
    runtime = runtime or discover_legacy_runtime(family)
    if not runtime.available:
        return False
    normalized_task = _normalize_legacy_task(task_type or _infer_legacy_task_type(model_path or ""))
    if normalized_task == "detect":
        return runtime.family in _LEGACY_PREDICTABLE_FAMILIES and bool(
            _resolve_legacy_predict_script(runtime, "detect")
        )
    return bool(_resolve_legacy_predict_script(runtime, normalized_task))


def build_legacy_predict_reason(
    runtime: LegacyRuntimeInfo,
    *,
    task_type: str | None = "detect",
    model_path: str | Path | None = None,
) -> str:
    if not runtime.available:
        return runtime.describe()
    normalized_task = _normalize_legacy_task(task_type or _infer_legacy_task_type(model_path or ""))
    if legacy_predict_bridge_ready(runtime.family, task_type=normalized_task, runtime=runtime, model_path=model_path):
        return ""
    if normalized_task != "detect":
        task_label = _LEGACY_TASK_LABELS.get(normalized_task, normalized_task)
        if normalized_task == "segment" and runtime.family == "yolov6":
            return f"{runtime.display_name} 当前未检测到兼容的 yolov6-seg / seg / segment 分支，因此暂不放开 {task_label} 统一推理桥接。"
        if normalized_task == "segment" and runtime.family == "yolov7":
            return f"{runtime.display_name} 当前未检测到兼容的 mask / seg / u7/seg 分支，因此暂不放开 {task_label} 统一推理桥接。"
        if normalized_task == "classify" and runtime.family == "yolov6":
            return f"{runtime.display_name} 当前未检测到兼容的 cls / classify / classification 分类分支，因此暂不放开 {task_label} 统一推理桥接。"
        if normalized_task == "classify" and runtime.family == "yolov7":
            return f"{runtime.display_name} 当前未检测到兼容的 cls / u7/cls / classification 分类分支，因此暂不放开 {task_label} 统一推理桥接。"
        return f"{runtime.display_name} legacy runtime 当前未接入 {task_label} 的统一推理桥接。"
    return f"{runtime.display_name} legacy runtime 当前尚未接入统一推理桥接入口。"


def legacy_export_bridge_ready(
    family: str,
    *,
    task_type: str | None = "detect",
    runtime: LegacyRuntimeInfo | None = None,
    model_path: str | Path | None = None,
    export_format: str = "onnx",
) -> bool:
    runtime = runtime or discover_legacy_runtime(family)
    if not runtime.available:
        return False
    normalized_task = _normalize_legacy_task(task_type or _infer_legacy_task_type(model_path or ""))
    normalized_format = str(export_format or "onnx").strip().lower()
    if normalized_format not in _LEGACY_EXPORT_FORMATS:
        return False
    if normalized_task == "detect":
        return bool(_resolve_legacy_export_script(runtime, normalized_task, export_format=normalized_format))
    if (
        runtime.family not in _LEGACY_EXPORTABLE_FAMILIES
        and not (runtime.family == "yolov6" and normalized_task == "classify")
        and not (runtime.family == "yolov7" and normalized_task in {"classify", "segment"})
    ):
        return False
    return bool(_resolve_legacy_export_script(runtime, normalized_task, export_format=normalized_format))


def build_legacy_export_reason(
    runtime: LegacyRuntimeInfo,
    *,
    task_type: str | None = "detect",
    model_path: str | Path | None = None,
    export_format: str = "onnx",
) -> str:
    if not runtime.available:
        return runtime.describe()
    normalized_task = _normalize_legacy_task(task_type or _infer_legacy_task_type(model_path or ""))
    normalized_format = str(export_format or "onnx").strip().lower()
    if normalized_format not in _LEGACY_EXPORT_FORMATS:
        return f"{runtime.display_name} legacy runtime 当前仅支持 ONNX / TorchScript 导出。"
    if legacy_export_bridge_ready(
        runtime.family,
        task_type=normalized_task,
        runtime=runtime,
        model_path=model_path,
        export_format=normalized_format,
    ):
        return ""
    task_label = _LEGACY_TASK_LABELS.get(normalized_task, normalized_task)
    if normalized_task == "segment" and runtime.family == "yolov6":
        return f"{runtime.display_name} 的 yolov6-seg 分支当前尚未接入统一导出桥，导出能力继续保持灰置。"
    if normalized_task == "segment" and runtime.family == "yolov7":
        return f"{runtime.display_name} 的 mask / u7 seg 分支当前尚未接入稳定统一导出桥，导出能力继续保持灰置。"
    if normalized_task == "classify" and runtime.family == "yolov6":
        return f"{runtime.display_name} 当前未检测到兼容的 cls/classify 分类分支布局，因此暂不放开统一导出桥。"
    if normalized_task == "classify" and runtime.family == "yolov7":
        return f"{runtime.display_name} 当前未检测到 u7/cls 分类分支布局，因此暂不放开统一导出桥。"
    if normalized_task == "detect" and runtime.family in {"yolov6", "yolov7"}:
        return f"{runtime.display_name} 当前未检测到兼容的 detect 导出脚本（如 export.py），因此暂不放开统一导出桥。"
    return f"{runtime.display_name} legacy runtime 当前未接入 {task_label} 的统一导出桥接。"


def list_legacy_runtime_condition_snapshots(
    *,
    config=None,
    families: tuple[str, ...] | None = None,
) -> list[LegacyRuntimeConditionSnapshot]:
    selected_families = tuple(families or LEGACY_YOLO_FAMILIES)
    snapshots: list[LegacyRuntimeConditionSnapshot] = []
    for family in selected_families:
        normalized_family = str(family or "").strip().lower()
        if normalized_family not in LEGACY_YOLO_FAMILIES:
            continue
        runtime = discover_legacy_runtime(normalized_family, config=config)
        detect_export_enabled = legacy_export_bridge_ready(
            normalized_family,
            task_type="detect",
            runtime=runtime,
        )
        detect_export_reason = ""
        if not detect_export_enabled:
            detect_export_reason = build_legacy_export_reason(
                runtime,
                task_type="detect",
            )

        classify_enabled = legacy_task_bridge_ready(
            normalized_family,
            task_type="classify",
            runtime=runtime,
        )
        classify_reason = ""
        if not classify_enabled:
            classify_reason = build_legacy_bridge_reason(
                runtime,
                task_type="classify",
            )

        segment_enabled = legacy_task_bridge_ready(
            normalized_family,
            task_type="segment",
            runtime=runtime,
        )
        segment_reason = ""
        if not segment_enabled:
            segment_reason = build_legacy_bridge_reason(
                runtime,
                task_type="segment",
            )

        snapshots.append(
            LegacyRuntimeConditionSnapshot(
                family=normalized_family,
                display_name=runtime.display_name,
                runtime_root=runtime.root_dir,
                runtime_available=runtime.available,
                detect_export_enabled=detect_export_enabled,
                detect_export_reason=detect_export_reason,
                classify_enabled=classify_enabled,
                classify_reason=classify_reason,
                segment_enabled=segment_enabled,
                segment_reason=segment_reason,
            )
        )
    return snapshots
