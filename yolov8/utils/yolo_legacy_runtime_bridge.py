#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prediction and export runner helpers for legacy YOLO runtimes."""
from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

from yolov8.utils.yolo_legacy_runtime_commands import (
    _legacy_runtime_has_yolov6_classify_support,
    _legacy_runtime_has_yolov6_segment_support,
    _legacy_runtime_has_yolov7_classify_support,
    _legacy_runtime_has_yolov7_mask_support,
    _legacy_runtime_has_yolov7_u7_segment_support,
    _legacy_run_name,
    _normalize_device,
    _resolve_first_relative_path,
    _resolve_relative_path,
)
from yolov8.utils.yolo_legacy_runtime_common import _infer_legacy_task_type, _normalize_legacy_task
from yolov8.utils.yolo_legacy_runtime_constants import (
    _LEGACY_EXPORT_SCRIPT_OVERRIDES,
    _LEGACY_IMAGE_SUFFIXES,
    _LEGACY_PREDICT_SCRIPT_OVERRIDES,
)
from yolov8.utils.yolo_legacy_runtime_export import build_legacy_export_runner_script_lines
from yolov8.utils.yolo_legacy_runtime_predict import (
    build_legacy_classify_predict_runner_script_lines,
    build_legacy_detect_like_predict_runner_script_lines,
)
from yolov8.utils.yolo_legacy_runtime_results import LegacyRuntimeInfo, _LegacyPredictFrameResult


def _resolve_legacy_predict_script(
    runtime: LegacyRuntimeInfo,
    task_type: str | None,
) -> str:
    normalized_task = _normalize_legacy_task(task_type)
    if normalized_task == "detect":
        candidate = Path(runtime.root_dir) / "detect.py"
        return str(candidate) if candidate.exists() else ""
    if normalized_task == "segment":
        if runtime.family == "yolov6" and _legacy_runtime_has_yolov6_segment_support(runtime):
            candidate = _resolve_first_relative_path(
                runtime, "tools/infer.py", "seg/tools/infer.py", "segment/predict.py"
            )
            return candidate or ""
        if runtime.family == "yolov7" and _legacy_runtime_has_yolov7_u7_segment_support(runtime):
            candidate = _resolve_first_relative_path(runtime, "seg/segment/predict.py", "u7/seg/segment/predict.py")
            return candidate or ""
        if runtime.family == "yolov7" and _legacy_runtime_has_yolov7_mask_support(runtime):
            candidate = _resolve_first_relative_path(runtime, "mask/detect.py", "detect.py")
            return candidate or ""
    if (
        normalized_task == "classify"
        and runtime.family == "yolov6"
        and _legacy_runtime_has_yolov6_classify_support(runtime)
    ):
        candidate = _resolve_first_relative_path(
            runtime,
            "cls/predict.py",
            "cls/detect.py",
            "classify/predict.py",
            "classify/detect.py",
            "classification/predict.py",
            "classification/detect.py",
        )
        return candidate or ""
    if (
        normalized_task == "classify"
        and runtime.family == "yolov7"
        and _legacy_runtime_has_yolov7_classify_support(runtime)
    ):
        candidate = _resolve_first_relative_path(
            runtime, "cls/detect.py", "u7/cls/detect.py", "classification/detect.py"
        )
        return candidate or ""
    overrides = _LEGACY_PREDICT_SCRIPT_OVERRIDES.get(runtime.family, {}).get(normalized_task, ())
    for relative in overrides:
        candidate = Path(runtime.root_dir) / relative
        if candidate.exists():
            return str(candidate)
    return ""


def _resolve_legacy_export_script(
    runtime: LegacyRuntimeInfo,
    task_type: str | None,
    *,
    export_format: str = "onnx",
) -> str:
    normalized_task = _normalize_legacy_task(task_type)
    normalized_format = str(export_format or "onnx").strip().lower()
    if runtime.family == "yolov6" and normalized_task == "detect":
        if normalized_format == "torchscript":
            candidate = _resolve_relative_path(runtime, "deploy/NCNN/export_torchscript.py")
            if candidate:
                return candidate
            fallback = _resolve_relative_path(runtime, "export.py")
            return fallback or ""
        candidate = _resolve_relative_path(runtime, "deploy/ONNX/export_onnx.py")
        if candidate:
            return candidate
        fallback = _resolve_relative_path(runtime, "export.py")
        return fallback or ""
    if (
        runtime.family == "yolov6"
        and normalized_task == "classify"
        and _legacy_runtime_has_yolov6_classify_support(runtime)
    ):
        candidate = _resolve_first_relative_path(
            runtime, "cls/export.py", "classify/export.py", "classification/export.py"
        )
        return candidate or ""
    if runtime.family == "yolov7":
        if normalized_task == "classify" and _legacy_runtime_has_yolov7_classify_support(runtime):
            candidate = _resolve_first_relative_path(
                runtime, "cls/export.py", "u7/cls/export.py", "classification/export.py"
            )
            return candidate or ""
        if normalized_task == "segment" and _legacy_runtime_has_yolov7_u7_segment_support(runtime):
            candidate = _resolve_first_relative_path(runtime, "seg/export.py", "u7/seg/export.py", "segment/export.py")
            return candidate or ""
    overrides = _LEGACY_EXPORT_SCRIPT_OVERRIDES.get(runtime.family, {}).get(normalized_task, ())
    for relative in overrides:
        candidate = Path(runtime.root_dir) / relative
        if candidate.exists():
            return str(candidate)
    fallback = Path(runtime.root_dir) / "export.py"
    return str(fallback) if fallback.exists() else ""



def _legacy_runtime_module_root(
    runtime: LegacyRuntimeInfo,
    *,
    task_type: str | None,
    script_path: str | None = None,
) -> str:
    runtime_root = Path(runtime.root_dir).resolve()
    if script_path:
        try:
            relative = Path(script_path).resolve().relative_to(runtime_root)
        except ValueError:
            return str(Path(script_path).resolve().parent)
        if relative.parts:
            first_part = relative.parts[0]
            if first_part in {"classify", "segment", "cls", "seg"}:
                return str((runtime_root / first_part).resolve())
        return str(runtime_root)

    normalized_task = _normalize_legacy_task(task_type)
    if runtime.family == "yolov7":
        if normalized_task == "classify" and _legacy_runtime_has_yolov7_classify_support(runtime):
            return str((runtime_root / "cls").resolve())
        if normalized_task == "segment" and _legacy_runtime_has_yolov7_u7_segment_support(runtime):
            return str((runtime_root / "seg").resolve())
    if normalized_task == "classify":
        candidate = runtime_root / "cls"
        if candidate.exists():
            return str(candidate.resolve())
        candidate = runtime_root / "u7" / "cls"
        if candidate.exists():
            return str(candidate.resolve())
    if normalized_task == "classify":
        candidate = runtime_root / "classify"
        if candidate.exists():
            return str(candidate.resolve())
        candidate = runtime_root / "classification"
        if candidate.exists():
            return str(candidate.resolve())
    if normalized_task == "segment":
        candidate = runtime_root / "seg"
        if candidate.exists():
            return str(candidate.resolve())
        candidate = runtime_root / "u7" / "seg"
        if candidate.exists():
            return str(candidate.resolve())
        candidate = runtime_root / "segment"
        if candidate.exists():
            return str(candidate.resolve())
    return str(runtime_root)



def _collect_legacy_prediction_images(source: Any) -> list[str]:
    if isinstance(source, (list, tuple, set)):
        images: list[str] = []
        for item in source:
            images.extend(_collect_legacy_prediction_images(item))
        return images

    source_path = Path(str(source)).expanduser().resolve()
    if source_path.is_file():
        return [str(source_path)]
    if source_path.is_dir():
        return [
            str(path.resolve())
            for path in sorted(source_path.rglob("*"))
            if path.is_file() and path.suffix.lower() in _LEGACY_IMAGE_SUFFIXES
        ]
    raise FileNotFoundError(f"legacy 推理桥未找到输入源：{source}")


def _write_legacy_classify_predict_runner(
    *,
    runtime: LegacyRuntimeInfo,
    weights: str,
    image_path: str,
    imgsz: int,
    device: str,
    save: bool,
    project_dir: str,
    run_name: str,
) -> tuple[list[str], str]:
    import json

    save_dir = Path(project_dir) / run_name
    save_dir.mkdir(parents=True, exist_ok=True)
    output_json = save_dir / f"{Path(image_path).stem}.predictions.json"
    script_path = save_dir / f"{Path(image_path).stem}_legacy_cls_predict.py"
    module_root = _legacy_runtime_module_root(runtime, task_type="classify")
    payload_literal = repr(
        {
            "runtime_root": str(Path(runtime.root_dir).resolve()),
            "module_root": module_root,
            "weights": str(Path(str(weights)).resolve()),
            "image_path": str(Path(str(image_path)).resolve()),
            "imgsz": int(imgsz),
            "device": _normalize_device(device),
            "save": bool(save),
            "output_json": str(output_json.resolve()),
        }
    )
    script_lines = build_legacy_classify_predict_runner_script_lines(payload_literal)
    script_path.write_text("\n".join(script_lines) + "\n", encoding="utf-8")
    return [sys.executable, str(script_path)], str(output_json)


def _write_legacy_detect_like_predict_runner(
    *,
    runtime: LegacyRuntimeInfo,
    weights: str,
    image_path: str,
    imgsz: int,
    conf: float,
    iou: float,
    device: str,
    save: bool,
    task_type: str,
    project_dir: str,
    run_name: str,
) -> tuple[list[str], str]:
    save_dir = Path(project_dir) / run_name
    save_dir.mkdir(parents=True, exist_ok=True)
    output_json = save_dir / f"{Path(image_path).stem}.predictions.json"
    script_path = save_dir / f"{Path(image_path).stem}_legacy_detect_predict.py"
    predict_script = _resolve_legacy_predict_script(runtime, task_type)
    module_root = _legacy_runtime_module_root(runtime, task_type=task_type, script_path=predict_script)
    payload_literal = repr(
        {
            "runtime_root": str(Path(runtime.root_dir).resolve()),
            "module_root": module_root,
            "weights": str(Path(str(weights)).resolve()),
            "image_path": str(Path(str(image_path)).resolve()),
            "imgsz": int(imgsz),
            "conf": float(conf),
            "iou": float(iou),
            "device": _normalize_device(device),
            "save": bool(save),
            "task_type": _normalize_legacy_task(task_type),
            "output_json": str(output_json.resolve()),
        }
    )
    script_lines = build_legacy_detect_like_predict_runner_script_lines(payload_literal)
    script_path.write_text("\n".join(script_lines) + "\n", encoding="utf-8")
    return [sys.executable, str(script_path)], str(output_json)


def _legacy_prediction_payload_to_results(payload: dict[str, Any]) -> list[Any]:
    return [_LegacyPredictFrameResult(item) for item in list(payload.get("predictions") or [])]



def _write_legacy_export_runner(
    *,
    runtime: LegacyRuntimeInfo,
    weights: str,
    imgsz: int,
    export_format: str,
    device: str,
    half: bool,
    project_dir: str,
    run_name: str,
) -> tuple[list[str], str]:
    task_type = _infer_legacy_task_type(weights)
    export_script = _resolve_legacy_export_script(runtime, task_type, export_format=export_format)
    if not export_script:
        raise RuntimeError(runtime.describe())
    module_root = _legacy_runtime_module_root(runtime, task_type=task_type, script_path=export_script)

    save_dir = Path(project_dir) / run_name
    save_dir.mkdir(parents=True, exist_ok=True)
    output_json = save_dir / "legacy_export_result.json"
    script_path = save_dir / "legacy_export_runner.py"
    payload_literal = repr(
        {
            "runtime_root": str(Path(runtime.root_dir).resolve()),
            "family": str(runtime.family),
            "task_type": str(task_type),
            "module_root": module_root,
            "export_script": str(Path(export_script).resolve()),
            "weights": str(Path(str(weights)).resolve()),
            "imgsz": int(imgsz),
            "export_format": str(export_format or "onnx").strip().lower(),
            "device": _normalize_device(device),
            "half": bool(half),
            "project_dir": str(save_dir.resolve()),
            "run_name": str(run_name),
            "output_json": str(output_json.resolve()),
        }
    )
    script_lines = build_legacy_export_runner_script_lines(payload_literal)
    script_path.write_text("\n".join(script_lines) + "\n", encoding="utf-8")
    return [sys.executable, str(script_path)], str(output_json)



__all__ = [
    "_collect_legacy_prediction_images",
    "_legacy_prediction_payload_to_results",
    "_legacy_runtime_module_root",
    "_resolve_legacy_export_script",
    "_resolve_legacy_predict_script",
    "_write_legacy_classify_predict_runner",
    "_write_legacy_detect_like_predict_runner",
    "_write_legacy_export_runner",
]
