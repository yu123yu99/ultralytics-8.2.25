#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Real track smoke helpers for legacy segment bridges."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import torch

from yolov8.config.config_utils import GUIConfigManager
from yolov8.utils.yolo_legacy_export_smoke import ensure_legacy_export_smoke_weights
from yolov8.utils.yolo_legacy_runtime import (
    create_legacy_predict_adapter,
    discover_legacy_runtime,
)


@dataclass(slots=True)
class LegacyTrackSmokeCase:
    family: str
    display_name: str
    weights_name: str
    imgsz: int = 320


@dataclass(slots=True)
class LegacyTrackSmokeResult:
    family: str
    display_name: str
    source_weights: str
    first_frame_path: str
    second_frame_path: str
    first_track_ids: list[int]
    second_track_ids: list[int]
    device: str
    imgsz: int


_TRACK_CASES: dict[str, LegacyTrackSmokeCase] = {
    "yolov5": LegacyTrackSmokeCase(
        family="yolov5",
        display_name="YOLOv5 实例分割跟踪",
        weights_name="yolov5n-seg.pt",
        imgsz=320,
    ),
    "yolov9": LegacyTrackSmokeCase(
        family="yolov9",
        display_name="YOLOv9 实例分割跟踪",
        weights_name="yolov9n-seg.pt",
        imgsz=320,
    ),
}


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
    raise RuntimeError("未找到可用于 legacy track smoke 的示例图片（例如 data/samples/bus.jpg）。")


def run_legacy_track_smoke(
    family: str,
    *,
    config=None,
    project_root: str | Path | None = None,
    device: str = "auto",
    imgsz: int | None = None,
    on_step=None,
) -> LegacyTrackSmokeResult:
    normalized_family = str(family or "").strip().lower()
    if normalized_family not in _TRACK_CASES:
        raise ValueError(f"不支持的 legacy 跟踪 smoke 家族：{family}")

    runtime = discover_legacy_runtime(normalized_family, config=config)
    if not runtime.available:
        raise RuntimeError(runtime.describe())

    case = _TRACK_CASES[normalized_family]
    _case, weights_path = ensure_legacy_export_smoke_weights(
        normalized_family,
        "segment",
        project_root=project_root,
        on_step=on_step,
    )
    first_frame, second_frame = _pick_source_frames(project_root)
    smoke_device = _resolve_device(device)
    resolved_imgsz = int(imgsz if imgsz is not None else case.imgsz)
    adapter = create_legacy_predict_adapter(runtime, weights_path)

    if on_step is not None:
        on_step(f"{case.display_name}：执行 legacy segment track smoke")

    first_results = adapter.track(
        first_frame,
        conf=0.25,
        iou=0.45,
        device=smoke_device,
        imgsz=resolved_imgsz,
        persist=True,
    )
    second_results = adapter.track(
        second_frame,
        conf=0.25,
        iou=0.45,
        device=smoke_device,
        imgsz=resolved_imgsz,
        persist=True,
    )

    first_ids = []
    second_ids = []
    if first_results and getattr(first_results[0].boxes, "id", None) is not None:
        first_ids = [int(item) for item in first_results[0].boxes.id.tolist()]
    if second_results and getattr(second_results[0].boxes, "id", None) is not None:
        second_ids = [int(item) for item in second_results[0].boxes.id.tolist()]

    return LegacyTrackSmokeResult(
        family=normalized_family,
        display_name=case.display_name,
        source_weights=str(Path(weights_path).resolve()),
        first_frame_path=str(Path(first_frame).resolve()),
        second_frame_path=str(Path(second_frame).resolve()),
        first_track_ids=first_ids,
        second_track_ids=second_ids,
        device=smoke_device,
        imgsz=resolved_imgsz,
    )


def default_runtime_config():
    return GUIConfigManager()


__all__ = [
    "LegacyTrackSmokeCase",
    "LegacyTrackSmokeResult",
    "default_runtime_config",
    "run_legacy_track_smoke",
]
