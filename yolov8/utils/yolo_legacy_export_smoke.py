#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Real export smoke helpers for legacy non-detect bridges."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil

import torch

from yolov8.config.config_utils import GUIConfigManager
from yolov8.utils.common.http_utils import build_http_request, open_http_url
from yolov8.utils.yolo_legacy_runtime import (
    LEGACY_YOLO_FAMILIES,
    discover_legacy_runtime,
    run_legacy_export,
)


@dataclass(slots=True)
class LegacyExportSmokeCase:
    family: str
    task_type: str
    display_name: str
    weights_name: str
    weights_url: str = ""
    imgsz: int = 224
    export_format: str = "onnx"


@dataclass(slots=True)
class LegacyExportSmokeResult:
    family: str
    task_type: str
    display_name: str
    source_weights: str
    output_path: str
    export_format: str
    device: str


_SMOKE_CASES: dict[tuple[str, str], LegacyExportSmokeCase] = {
    ("yolov5", "classify"): LegacyExportSmokeCase(
        family="yolov5",
        task_type="classify",
        display_name="YOLOv5 分类",
        weights_name="yolov5n-cls.pt",
        weights_url="https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5n-cls.pt",
        imgsz=224,
    ),
    ("yolov5", "segment"): LegacyExportSmokeCase(
        family="yolov5",
        task_type="segment",
        display_name="YOLOv5 分割",
        weights_name="yolov5n-seg.pt",
        weights_url="https://github.com/ultralytics/yolov5/releases/download/v7.0/yolov5n-seg.pt",
        imgsz=320,
    ),
    ("yolov9", "classify"): LegacyExportSmokeCase(
        family="yolov9",
        task_type="classify",
        display_name="YOLOv9 分类",
        weights_name="yolov9n-cls.pt",
        imgsz=224,
    ),
    ("yolov9", "segment"): LegacyExportSmokeCase(
        family="yolov9",
        task_type="segment",
        display_name="YOLOv9 分割",
        weights_name="yolov9n-seg.pt",
        imgsz=320,
    ),
}


def _project_root(project_root: str | Path | None = None) -> Path:
    return Path(project_root or Path.cwd()).resolve()


def _weights_dir(project_root: str | Path | None = None) -> Path:
    return _project_root(project_root) / "yolov8" / "weights" / "legacy_export_smoke"


def _normalize_key(family: str, task_type: str) -> tuple[str, str]:
    return str(family or "").strip().lower(), str(task_type or "").strip().lower()


def _download_file(url: str, target: Path, on_step=None) -> str:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 0:
        if on_step is not None:
            on_step(f"复用已有权重：{target.name}")
        return str(target)
    if on_step is not None:
        on_step(f"下载权重：{target.name}")
    request = build_http_request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Codex/YOLO-Legacy-Export-Smoke",
            "Accept": "*/*",
        },
    )
    with open_http_url(request) as response, target.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    return str(target)


def _local_weight_candidates(case: LegacyExportSmokeCase, *, project_root: str | Path | None = None) -> list[Path]:
    root = _project_root(project_root)
    candidates = [
        _weights_dir(root) / case.weights_name,
        root / "yolov8" / "weights" / case.weights_name,
    ]
    task_suffix = "cls" if case.task_type == "classify" else "seg"
    runtime_runs = root / "runs"
    patterns = [
        f"legacy_train_{task_suffix}*/weights/best.pt",
        f"legacy_train_{task_suffix}*/weights/last.pt",
    ]
    for pattern in patterns:
        candidates.extend(runtime_runs.rglob(pattern))
    return candidates


def ensure_legacy_export_smoke_weights(
    family: str,
    task_type: str,
    *,
    project_root: str | Path | None = None,
    on_step=None,
) -> tuple[LegacyExportSmokeCase, str]:
    key = _normalize_key(family, task_type)
    if key not in _SMOKE_CASES:
        raise ValueError(f"不支持的 legacy 导出 smoke 家族/任务：{family}/{task_type}")

    case = _SMOKE_CASES[key]
    for candidate in _local_weight_candidates(case, project_root=project_root):
        if candidate.exists() and candidate.is_file() and candidate.stat().st_size > 0:
            if on_step is not None:
                on_step(f"复用本地权重：{candidate.name}")
            return case, str(candidate.resolve())

    if case.weights_url:
        target = _weights_dir(project_root) / case.weights_name
        return case, _download_file(case.weights_url, target, on_step=on_step)

    raise RuntimeError(f"{case.display_name} 当前未找到可用 smoke 权重，请先准备本地权重后再执行导出 smoke。")


def _resolve_device(requested: str) -> str:
    normalized = str(requested or "auto").strip().lower()
    if normalized != "auto":
        return requested
    return "0" if torch.cuda.is_available() else "cpu"


def run_legacy_export_smoke(
    family: str,
    task_type: str,
    *,
    config=None,
    project_root: str | Path | None = None,
    device: str = "auto",
    imgsz: int | None = None,
    export_format: str | None = None,
    on_step=None,
) -> LegacyExportSmokeResult:
    normalized_family, normalized_task = _normalize_key(family, task_type)
    if normalized_family not in LEGACY_YOLO_FAMILIES:
        raise ValueError(f"不支持的 legacy 家族：{family}")

    runtime = discover_legacy_runtime(normalized_family, config=config)
    if not runtime.available:
        raise RuntimeError(runtime.describe())

    case, weights_path = ensure_legacy_export_smoke_weights(
        normalized_family,
        normalized_task,
        project_root=project_root,
        on_step=on_step,
    )
    smoke_device = _resolve_device(device)
    resolved_imgsz = int(imgsz if imgsz is not None else case.imgsz)
    resolved_format = str(export_format or case.export_format).strip().lower()
    run_root = _project_root(project_root) / "runs" / "legacy_export_smoke" / normalized_family / normalized_task
    run_root.mkdir(parents=True, exist_ok=True)

    if on_step is not None:
        on_step(f"{case.display_name}：执行 {resolved_format.upper()} 导出 smoke")

    export_result = run_legacy_export(
        runtime,
        weights=weights_path,
        imgsz=resolved_imgsz,
        export_format=resolved_format,
        device=smoke_device,
        half=False,
        run_name=f"{normalized_family}_{normalized_task}_{resolved_format}",
        project_dir=str(run_root),
        on_line=lambda line: on_step(line) if on_step is not None else None,
    )

    return LegacyExportSmokeResult(
        family=normalized_family,
        task_type=normalized_task,
        display_name=case.display_name,
        source_weights=weights_path,
        output_path=export_result.path,
        export_format=resolved_format,
        device=smoke_device,
    )


def default_runtime_config():
    return GUIConfigManager()


__all__ = [
    "LegacyExportSmokeCase",
    "LegacyExportSmokeResult",
    "default_runtime_config",
    "ensure_legacy_export_smoke_weights",
    "run_legacy_export_smoke",
]
