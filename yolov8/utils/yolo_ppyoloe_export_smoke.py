#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Real export smoke helpers for PP-YOLOE ONNX bridge."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from yolov8.config.config_utils import GUIConfigManager
from yolov8.utils.yolo_ecosystem_bridge import run_ecosystem_export
from yolov8.utils.yolo_ecosystem_runtime import discover_ecosystem_runtime
from yolov8.utils.yolo_ppyoloe_smoke import ensure_ppyoloe_smoke_weights


@dataclass(slots=True)
class PpYoloeExportSmokeResult:
    source_weights: str
    output_path: str
    export_format: str
    device: str


def _project_root(project_root: str | Path | None = None) -> Path:
    return Path(project_root or Path.cwd()).resolve()


def _resolve_device(requested: str) -> str:
    normalized = str(requested or "auto").strip().lower()
    if normalized != "auto":
        return requested
    return "0" if torch.cuda.is_available() else "cpu"


def run_ppyoloe_export_smoke(
    *,
    config=None,
    project_root: str | Path | None = None,
    device: str = "auto",
    imgsz: int = 320,
    export_format: str = "onnx",
    on_step=None,
) -> PpYoloeExportSmokeResult:
    runtime = discover_ecosystem_runtime("ppyoloe", config=config)
    if not runtime.available:
        raise RuntimeError(runtime.describe())

    smoke_device = _resolve_device(device)
    _case, weights_path = ensure_ppyoloe_smoke_weights(project_root=project_root, on_step=on_step)
    run_root = _project_root(project_root) / "runs" / "ppyoloe_export_smoke"
    run_root.mkdir(parents=True, exist_ok=True)

    if on_step is not None:
        on_step(f"PP-YOLOE：执行 {export_format.upper()} 导出 smoke")

    export_result = run_ecosystem_export(
        runtime,
        weights=weights_path,
        export_format=export_format,
        imgsz=imgsz,
        half=False,
        device=smoke_device,
        run_name=f"ppyoloe_export_{export_format}",
        project_dir=str(run_root),
        on_line=lambda line: on_step(line) if on_step is not None else None,
    )

    return PpYoloeExportSmokeResult(
        source_weights=weights_path,
        output_path=export_result.output_path,
        export_format=export_format,
        device=smoke_device,
    )


def default_runtime_config():
    return GUIConfigManager()


__all__ = [
    "PpYoloeExportSmokeResult",
    "default_runtime_config",
    "run_ppyoloe_export_smoke",
]
