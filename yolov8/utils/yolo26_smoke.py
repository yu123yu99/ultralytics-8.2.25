#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Real YOLO26 multi-task smoke helpers."""
from __future__ import annotations

from yolov8.utils.yolo_modern_smoke import (
    ModernYoloSmokeCase as Yolo26SmokeCase,
    ModernYoloSmokeResult as Yolo26SmokeResult,
    ensure_modern_smoke_weights,
    prepare_modern_smoke_datasets,
    run_all_modern_yolo_task_smokes,
    run_modern_yolo_task_smoke,
)

_SMOKE_NAME = "yolo26_smoke"
_SMOKE_TASK_ORDER = ("detect", "segment", "classify", "pose", "obb")
_SMOKE_CASES: dict[str, Yolo26SmokeCase] = {
    "detect": Yolo26SmokeCase(
        family="yolo26",
        task_type="detect",
        display_name="YOLO26 检测",
        weights_name="yolo26n.pt",
    ),
    "segment": Yolo26SmokeCase(
        family="yolo26",
        task_type="segment",
        display_name="YOLO26 分割",
        weights_name="yolo26n-seg.pt",
    ),
    "classify": Yolo26SmokeCase(
        family="yolo26",
        task_type="classify",
        display_name="YOLO26 分类",
        weights_name="yolo26n-cls.pt",
    ),
    "pose": Yolo26SmokeCase(
        family="yolo26",
        task_type="pose",
        display_name="YOLO26 姿态",
        weights_name="yolo26n-pose.pt",
        default_imgsz=96,
    ),
    "obb": Yolo26SmokeCase(
        family="yolo26",
        task_type="obb",
        display_name="YOLO26 旋转框",
        weights_name="yolo26n-obb.pt",
        default_imgsz=96,
    ),
}


def prepare_yolo26_smoke_datasets(project_root=None) -> dict[str, str]:
    return prepare_modern_smoke_datasets(
        _SMOKE_NAME,
        task_order=_SMOKE_TASK_ORDER,
        project_root=project_root,
    )


def ensure_yolo26_smoke_weights(task_type: str, *, project_root=None, on_step=None):
    normalized = str(task_type or "").strip().lower()
    if normalized not in _SMOKE_CASES:
        raise ValueError(f"不支持的 YOLO26 smoke 任务：{task_type}")
    case = _SMOKE_CASES[normalized]
    return case, ensure_modern_smoke_weights(
        case,
        smoke_name=_SMOKE_NAME,
        project_root=project_root,
        on_step=on_step,
    )


def run_yolo26_task_smoke(
    task_type: str,
    *,
    project_root=None,
    device: str = "auto",
    imgsz: int | None = None,
    epochs: int = 1,
    batch: int = 1,
    on_step=None,
) -> Yolo26SmokeResult:
    normalized = str(task_type or "").strip().lower()
    if normalized not in _SMOKE_CASES:
        raise ValueError(f"不支持的 YOLO26 smoke 任务：{task_type}")
    return run_modern_yolo_task_smoke(
        _SMOKE_CASES[normalized],
        smoke_name=_SMOKE_NAME,
        task_order=_SMOKE_TASK_ORDER,
        project_root=project_root,
        device=device,
        imgsz=imgsz,
        epochs=epochs,
        batch=batch,
        on_step=on_step,
    )


def run_all_yolo26_task_smokes(
    *,
    project_root=None,
    device: str = "auto",
    imgsz: int | None = None,
    epochs: int = 1,
    batch: int = 1,
    on_step=None,
) -> list[Yolo26SmokeResult]:
    return run_all_modern_yolo_task_smokes(
        _SMOKE_CASES,
        _SMOKE_TASK_ORDER,
        smoke_name=_SMOKE_NAME,
        project_root=project_root,
        device=device,
        imgsz=imgsz,
        epochs=epochs,
        batch=batch,
        on_step=on_step,
    )


__all__ = [
    "Yolo26SmokeCase",
    "Yolo26SmokeResult",
    "ensure_yolo26_smoke_weights",
    "prepare_yolo26_smoke_datasets",
    "run_all_yolo26_task_smokes",
    "run_yolo26_task_smoke",
]
