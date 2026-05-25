#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Real YOLO10 smoke helpers."""
from __future__ import annotations

from yolov8.utils.yolo_modern_smoke import (
    ModernYoloSmokeCase as Yolo10SmokeCase,
    ModernYoloSmokeResult as Yolo10SmokeResult,
    ensure_modern_smoke_weights,
    prepare_modern_smoke_datasets,
    run_all_modern_yolo_task_smokes,
    run_modern_yolo_task_smoke,
)

_SMOKE_NAME = "yolo10_smoke"
_SMOKE_TASK_ORDER = ("detect",)
_SMOKE_CASES: dict[str, Yolo10SmokeCase] = {
    "detect": Yolo10SmokeCase(
        family="yolo10",
        task_type="detect",
        display_name="YOLO10 检测",
        weights_name="yolov10n.pt",
        model_cfg_relpath="cfg/models/v10/yolov10n.yaml",
        train_from_cfg=True,
    ),
}


def prepare_yolo10_smoke_datasets(project_root=None) -> dict[str, str]:
    return prepare_modern_smoke_datasets(
        _SMOKE_NAME,
        task_order=_SMOKE_TASK_ORDER,
        project_root=project_root,
    )


def ensure_yolo10_smoke_weights(*, project_root=None, on_step=None):
    case = _SMOKE_CASES["detect"]
    return case, ensure_modern_smoke_weights(
        case,
        smoke_name=_SMOKE_NAME,
        project_root=project_root,
        on_step=on_step,
    )


def run_yolo10_detect_smoke(
    *,
    project_root=None,
    device: str = "auto",
    imgsz: int | None = None,
    epochs: int = 1,
    batch: int = 1,
    on_step=None,
) -> Yolo10SmokeResult:
    return run_modern_yolo_task_smoke(
        _SMOKE_CASES["detect"],
        smoke_name=_SMOKE_NAME,
        task_order=_SMOKE_TASK_ORDER,
        project_root=project_root,
        device=device,
        imgsz=imgsz,
        epochs=epochs,
        batch=batch,
        on_step=on_step,
    )


def run_all_yolo10_task_smokes(
    *,
    project_root=None,
    device: str = "auto",
    imgsz: int | None = None,
    epochs: int = 1,
    batch: int = 1,
    on_step=None,
) -> list[Yolo10SmokeResult]:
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
    "Yolo10SmokeCase",
    "Yolo10SmokeResult",
    "ensure_yolo10_smoke_weights",
    "prepare_yolo10_smoke_datasets",
    "run_all_yolo10_task_smokes",
    "run_yolo10_detect_smoke",
]
