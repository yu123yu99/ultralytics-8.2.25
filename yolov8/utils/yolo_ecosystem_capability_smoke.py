#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified capability smoke ledger for external detect ecosystem families."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from yolov8.config.config_utils import GUIConfigManager
from yolov8.utils.yolo_ecosystem_detect_smoke import ensure_ecosystem_detect_smoke_weights
from yolov8.utils.yolo_family_adapter import build_model_profile, load_yolo_family_model
from yolov8.utils.yolo_nas_smoke import ensure_yolo_nas_smoke_weights
from yolov8.utils.yolo_ppyoloe_smoke import ensure_ppyoloe_smoke_weights


_CAPABILITY_SMOKE_FAMILIES = ("yolor", "yolov3", "yolov4", "yolox", "yolo_nas", "ppyoloe")


@dataclass(slots=True)
class EcosystemCapabilitySmokeResult:
    family: str
    display_name: str
    source_weights: str
    device: str
    imgsz: int
    predict_enabled: bool
    predict_count: int
    predict_reason: str
    track_enabled: bool
    track_ids: list[int]
    track_reason: str
    export_enabled: bool
    export_format: str
    export_output_path: str
    export_reason: str


def _project_root(project_root: str | Path | None = None) -> Path:
    return Path(project_root or Path.cwd()).resolve()


def _resolve_device(requested: str) -> str:
    normalized = str(requested or "auto").strip().lower()
    if normalized != "auto":
        return requested
    return "0" if torch.cuda.is_available() else "cpu"


def _pick_source_frames(project_root: str | Path | None = None) -> tuple[str, str]:
    root = _project_root(project_root)
    candidates = [
        root / "data" / "samples" / "bus.jpg",
        root / "data" / "samples" / "zidane.jpg",
        root / "assets" / "images" / "bus.jpg",
        root / "assets" / "images" / "zidane.jpg",
    ]
    existing = [path for path in candidates if path.exists() and path.is_file()]
    if len(existing) >= 2:
        return str(existing[0]), str(existing[1])
    if len(existing) == 1:
        return str(existing[0]), str(existing[0])
    raise RuntimeError("未找到可用于外部生态 capability smoke 的示例图片。")


def _ensure_smoke_weights(
    family: str,
    *,
    project_root: str | Path | None = None,
    on_step=None,
) -> tuple[str, str]:
    normalized_family = str(family or "").strip().lower()
    if normalized_family == "yolo_nas":
        case, weight_path = ensure_yolo_nas_smoke_weights(
            project_root=project_root,
            on_step=on_step,
        )
        return case.display_name, weight_path
    if normalized_family == "ppyoloe":
        case, weight_path = ensure_ppyoloe_smoke_weights(
            project_root=project_root,
            on_step=on_step,
        )
        return case.display_name, weight_path
    case, weight_path = ensure_ecosystem_detect_smoke_weights(
        normalized_family,
        project_root=project_root,
        on_step=on_step,
    )
    return case.display_name, weight_path


def _coerce_track_ids(results: list[object]) -> list[int]:
    if not results:
        return []
    boxes = getattr(results[0], "boxes", None)
    if boxes is None or getattr(boxes, "id", None) is None:
        return []
    return [int(item) for item in boxes.id.tolist()]


def run_ecosystem_capability_smoke(
    family: str,
    *,
    config=None,
    project_root: str | Path | None = None,
    device: str = "auto",
    imgsz: int = 640,
    export_format: str = "onnx",
    on_step=None,
) -> EcosystemCapabilitySmokeResult:
    normalized_family = str(family or "").strip().lower()
    if normalized_family not in _CAPABILITY_SMOKE_FAMILIES:
        raise ValueError(f"不支持的外部生态 capability smoke 家族：{family}")

    display_name, weights_path = _ensure_smoke_weights(
        normalized_family,
        project_root=project_root,
        on_step=on_step,
    )
    smoke_device = _resolve_device(device)
    source_a, source_b = _pick_source_frames(project_root)
    model, profile = load_yolo_family_model(weights_path)
    resolved_imgsz = int(imgsz)

    predict_enabled = profile.capability_enabled("predict")
    predict_reason = profile.capability_reason("predict")
    predict_count = 0
    if predict_enabled:
        if on_step is not None:
            on_step(f"{display_name}：执行 predict smoke")
        results = model.predict(
            source_a,
            device=smoke_device,
            imgsz=resolved_imgsz,
            conf=0.25,
            iou=0.45,
            verbose=False,
        )
        if results:
            predict_count = len(getattr(results[0], "boxes", []) or [])

    track_enabled = profile.capability_enabled("track")
    track_reason = profile.capability_reason("track")
    track_ids: list[int] = []
    if track_enabled:
        if on_step is not None:
            on_step(f"{display_name}：执行 track smoke")
        model.track(
            source_a,
            device=smoke_device,
            imgsz=resolved_imgsz,
            conf=0.25,
            iou=0.45,
            persist=True,
            verbose=False,
        )
        track_results = model.track(
            source_b,
            device=smoke_device,
            imgsz=resolved_imgsz,
            conf=0.25,
            iou=0.45,
            persist=True,
            verbose=False,
        )
        track_ids = _coerce_track_ids(track_results)

    export_enabled = profile.capability_enabled("export")
    export_reason = profile.capability_reason("export")
    export_output_path = ""
    normalized_export_format = str(export_format or "onnx").strip().lower()
    if export_enabled:
        if on_step is not None:
            on_step(f"{display_name}：执行 {normalized_export_format.upper()} export smoke")
        export_output_path = str(
            model.export(
                format=normalized_export_format,
                device=smoke_device,
                imgsz=resolved_imgsz,
                half=False,
                verbose=False,
            )
        )

    return EcosystemCapabilitySmokeResult(
        family=normalized_family,
        display_name=display_name,
        source_weights=str(Path(weights_path).resolve()),
        device=smoke_device,
        imgsz=resolved_imgsz,
        predict_enabled=predict_enabled,
        predict_count=predict_count,
        predict_reason=predict_reason,
        track_enabled=track_enabled,
        track_ids=track_ids,
        track_reason=track_reason,
        export_enabled=export_enabled,
        export_format=normalized_export_format,
        export_output_path=export_output_path,
        export_reason=export_reason,
    )


def run_all_ecosystem_capability_smokes(
    families: tuple[str, ...] = _CAPABILITY_SMOKE_FAMILIES,
    **kwargs,
) -> list[EcosystemCapabilitySmokeResult]:
    return [run_ecosystem_capability_smoke(family, **kwargs) for family in families]


def default_runtime_config():
    return GUIConfigManager()


__all__ = [
    "EcosystemCapabilitySmokeResult",
    "default_runtime_config",
    "run_all_ecosystem_capability_smokes",
    "run_ecosystem_capability_smoke",
]
