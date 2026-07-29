#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Real export smoke helpers for PP-YOLOE ONNX bridge."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

from yolov8.config.config_utils import GUIConfigManager
from yolov8.utils.yolo_ecosystem_bridge import run_ecosystem_export
from yolov8.utils.yolo_ecosystem_runtime import discover_ecosystem_runtime
from yolov8.utils.yolo_ppyoloe_onnx_validation import (
    PpYoloeOnnxValidationResult,
    validate_ppyoloe_onnx,
)
from yolov8.utils.yolo_ppyoloe_device import resolve_ppyoloe_device
from yolov8.utils.yolo_ppyoloe_smoke import ensure_ppyoloe_smoke_weights


@dataclass(slots=True)
class PpYoloeExportSmokeResult:
    source_weights: str
    output_path: str
    export_format: str
    device: str
    onnx_validation: PpYoloeOnnxValidationResult | None = None


def _project_root(project_root: str | Path | None = None) -> Path:
    return Path(project_root or Path.cwd()).resolve()


def run_ppyoloe_export_smoke(
    *,
    config=None,
    project_root: str | Path | None = None,
    device: str | None = None,
    imgsz: int | None = None,
    export_format: str = "onnx",
    on_step=None,
) -> PpYoloeExportSmokeResult:
    runtime_config = config or default_runtime_config()
    runtime = discover_ecosystem_runtime("ppyoloe", config=runtime_config)
    if not runtime.available:
        raise RuntimeError(runtime.describe())

    configured_device = str(
        device or runtime_config.get("ecosystem_runtime.ppyoloe.acceptance.device")
    )
    configured_imgsz = int(
        imgsz or runtime_config.get("ecosystem_runtime.ppyoloe.acceptance.image_size")
    )
    smoke_device = resolve_ppyoloe_device(
        configured_device,
        python_executable=str(getattr(runtime, "export_python", "") or sys.executable),
        timeout_seconds=float(
            runtime_config.get("ecosystem_runtime.ppyoloe.acceptance.device_probe_timeout_seconds")
        ),
    )
    _case, weights_path = ensure_ppyoloe_smoke_weights(
        project_root=project_root,
        config=runtime_config,
        on_step=on_step,
    )
    run_root = _project_root(project_root) / "runs" / "ppyoloe_export_smoke"
    run_root.mkdir(parents=True, exist_ok=True)

    if on_step is not None:
        on_step(f"PP-YOLOE：执行 {export_format.upper()} 导出 smoke")

    export_result = run_ecosystem_export(
        runtime,
        weights=weights_path,
        export_format=export_format,
        imgsz=configured_imgsz,
        half=False,
        device=smoke_device,
        run_name=f"ppyoloe_export_{export_format}",
        project_dir=str(run_root),
        on_line=lambda line: on_step(line) if on_step is not None else None,
    )

    onnx_validation = None
    if str(export_format).strip().lower() == "onnx":
        if on_step is not None:
            on_step("PP-YOLOE: validate ONNX graph and execute ONNX Runtime inference")
        onnx_validation = validate_ppyoloe_onnx(
            export_result.output_path,
            image_size=configured_imgsz,
            minimum_model_bytes=int(
                runtime_config.get("ecosystem_runtime.ppyoloe.acceptance.onnx_minimum_model_bytes")
            ),
            providers=runtime_config.get("ecosystem_runtime.ppyoloe.acceptance.onnx_providers"),
            reference_path=Path(export_result.output_path).with_suffix(".paddle_reference.npz"),
            parity_relative_tolerance=float(
                runtime_config.get("ecosystem_runtime.ppyoloe.acceptance.onnx_parity_relative_tolerance")
            ),
            parity_absolute_tolerance=float(
                runtime_config.get("ecosystem_runtime.ppyoloe.acceptance.onnx_parity_absolute_tolerance")
            ),
        )

    return PpYoloeExportSmokeResult(
        source_weights=weights_path,
        output_path=export_result.output_path,
        export_format=export_format,
        device=smoke_device,
        onnx_validation=onnx_validation,
    )


def default_runtime_config():
    return GUIConfigManager()


__all__ = [
    "PpYoloeExportSmokeResult",
    "default_runtime_config",
    "run_ppyoloe_export_smoke",
]
