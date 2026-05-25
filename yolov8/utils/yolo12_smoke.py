#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Real YOLO12 multi-task smoke helpers."""
from __future__ import annotations

from yolov8.utils.yolo_modern_smoke import (
    ModernYoloSmokeCase as Yolo12SmokeCase,
    ModernYoloSmokeResult as Yolo12SmokeResult,
    ensure_modern_smoke_weights,
    prepare_modern_smoke_datasets,
    resolve_modern_smoke_sources,
    run_all_modern_yolo_task_smokes,
    run_modern_yolo_task_smoke,
)

_SMOKE_NAME = "yolo12_smoke"
_SMOKE_TASK_ORDER = ("detect", "segment", "classify", "pose", "obb")
_SMOKE_CASES: dict[str, Yolo12SmokeCase] = {
    "detect": Yolo12SmokeCase(
        family="yolo12",
        task_type="detect",
        display_name="YOLO12 检测",
        weights_name="yolo12n.pt",
    ),
    "segment": Yolo12SmokeCase(
        family="yolo12",
        task_type="segment",
        display_name="YOLO12 分割",
        model_cfg_relpath="cfg/models/12/yolo12-seg.yaml",
        train_from_cfg=True,
    ),
    "classify": Yolo12SmokeCase(
        family="yolo12",
        task_type="classify",
        display_name="YOLO12 分类",
        model_cfg_relpath="cfg/models/12/yolo12-cls.yaml",
        train_from_cfg=True,
    ),
    "pose": Yolo12SmokeCase(
        family="yolo12",
        task_type="pose",
        display_name="YOLO12 姿态",
        model_cfg_relpath="cfg/models/12/yolo12-pose.yaml",
        default_imgsz=96,
        train_from_cfg=True,
    ),
    "obb": Yolo12SmokeCase(
        family="yolo12",
        task_type="obb",
        display_name="YOLO12 旋转框",
        model_cfg_relpath="cfg/models/12/yolo12-obb.yaml",
        default_imgsz=96,
        train_from_cfg=True,
    ),
}


def prepare_yolo12_smoke_datasets(project_root=None) -> dict[str, str]:
    return prepare_modern_smoke_datasets(
        _SMOKE_NAME,
        task_order=_SMOKE_TASK_ORDER,
        project_root=project_root,
    )


def ensure_yolo12_smoke_weights(*, project_root=None, on_step=None):
    case = _SMOKE_CASES["detect"]
    return case, ensure_modern_smoke_weights(
        case,
        smoke_name=_SMOKE_NAME,
        project_root=project_root,
        on_step=on_step,
    )


def resolve_yolo12_smoke_sources(task_type: str, *, project_root=None, on_step=None):
    normalized = str(task_type or "").strip().lower()
    if normalized not in _SMOKE_CASES:
        raise ValueError(f"不支持的 YOLO12 smoke 任务：{task_type}")
    case = _SMOKE_CASES[normalized]
    pretrained_ref, train_source_ref = resolve_modern_smoke_sources(
        case,
        smoke_name=_SMOKE_NAME,
        project_root=project_root,
        on_step=on_step,
    )
    return case, pretrained_ref, train_source_ref


def run_yolo12_task_smoke(
    task_type: str,
    *,
    project_root=None,
    device: str = "auto",
    imgsz: int | None = None,
    epochs: int = 1,
    batch: int = 1,
    on_step=None,
) -> Yolo12SmokeResult:
    normalized = str(task_type or "").strip().lower()
    if normalized not in _SMOKE_CASES:
        raise ValueError(f"不支持的 YOLO12 smoke 任务：{task_type}")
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


def run_all_yolo12_task_smokes(
    *,
    project_root=None,
    device: str = "auto",
    imgsz: int | None = None,
    epochs: int = 1,
    batch: int = 1,
    on_step=None,
) -> list[Yolo12SmokeResult]:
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
    "Yolo12SmokeCase",
    "Yolo12SmokeResult",
    "ensure_yolo12_smoke_weights",
    "prepare_yolo12_smoke_datasets",
    "resolve_yolo12_smoke_sources",
    "run_all_yolo12_task_smokes",
    "run_yolo12_task_smoke",
]
