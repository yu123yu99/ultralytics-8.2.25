#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Common data structures and inference helpers for YOLO family adaptation."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_DETECTION_LIKE_TASKS = {"detect", "segment", "pose", "obb"}
_TASK_LABELS = {
    "detect": "目标检测",
    "segment": "实例分割",
    "classify": "图像分类",
    "pose": "姿态估计",
    "obb": "旋转框检测",
    "track": "目标跟踪",
}
_CAPABILITY_LABELS = {
    "train": "训练",
    "validate": "验证",
    "predict": "推理",
    "track": "跟踪",
    "export": "导出",
    "report": "报告",
    "leaderboard": "排行榜",
    "ab_test": "A/B 实验",
    "release": "发布",
}
_MODERN_YOLO_FAMILY_PREFIXES = (
    ("yolo26", ("yolo26", "yolov26")),
    ("yolo12", ("yolo12", "yolov12")),
    ("yolo11", ("yolo11", "yolov11")),
    ("yolo10", ("yolo10", "yolov10")),
)
_EXTERNAL_YOLO_FAMILY_PREFIXES = (
    ("yolov4", ("yolov4", "yolo4")),
    ("yolov3", ("yolov3", "yolo3")),
    ("yolox", ("yolox",)),
    ("yolor", ("yolor",)),
    ("yolo_nas", ("yolo_nas", "yolonas", "yolo-nas")),
    ("ppyoloe", ("ppyoloe", "ppyolo")),
)
_LEGACY_YOLO_FAMILY_PREFIXES = (
    ("yolov9", ("yolov9", "yolo9")),
    ("yolov8", ("yolov8", "yolo8")),
    ("yolov7", ("yolov7", "yolo7")),
    ("yolov6", ("yolov6", "yolo6")),
    ("yolov5", ("yolov5", "yolo5")),
)
_CAPABILITY_ORDER = tuple(_CAPABILITY_LABELS.keys())


@dataclass(slots=True)
class YoloCapability:
    """单项能力状态。"""

    enabled: bool
    reason: str = ""


@dataclass(slots=True)
class YoloModelProfile:
    """统一模型画像。"""

    family: str
    version: str
    task_type: str
    task_label: str
    display_name: str
    loader_name: str
    source_module: str = ""
    supports_train: bool = False
    supports_val: bool = False
    supports_predict: bool = False
    supports_export: bool = False
    supports_track: bool = False
    notes: list[str] = field(default_factory=list)
    capabilities: dict[str, YoloCapability] = field(default_factory=dict)

    def capability_enabled(self, capability: str) -> bool:
        state = self.capabilities.get(str(capability or "").strip().lower())
        return bool(state.enabled) if state else False

    def capability_reason(self, capability: str) -> str:
        state = self.capabilities.get(str(capability or "").strip().lower())
        return str(state.reason or "") if state else ""


def _metric_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _normalize_task(task_type: str | None) -> str:
    raw = str(task_type or "").strip().lower().replace("-", "_")
    return raw if raw in _TASK_LABELS else "detect"


def _normalize_capability(capability: str | None) -> str:
    raw = str(capability or "").strip().lower()
    return raw if raw in _CAPABILITY_LABELS else ""


def task_type_to_label(task_type: str | None) -> str:
    return _TASK_LABELS.get(_normalize_task(task_type), "目标检测")


def capability_to_label(capability: str | None) -> str:
    normalized = _normalize_capability(capability)
    return _CAPABILITY_LABELS.get(normalized, normalized or "能力")


def task_prefers_directory_dataset(task_type: str | None) -> bool:
    """分类任务通常直接使用目录，其余任务默认使用 YAML。"""
    return _normalize_task(task_type) == "classify"


def infer_model_family(model_path: str | Path) -> str:
    stem = Path(str(model_path or "")).stem.lower()
    if "world" in stem:
        return "yolo_world"
    if stem.startswith("rtdetr"):
        return "rtdetr"
    if stem.startswith("fastsam"):
        return "fastsam"
    if stem.startswith("mobile_sam") or stem.startswith("sam"):
        return "sam"
    if stem.startswith("nas"):
        return "nas"
    for family, prefixes in _MODERN_YOLO_FAMILY_PREFIXES + _EXTERNAL_YOLO_FAMILY_PREFIXES + _LEGACY_YOLO_FAMILY_PREFIXES:
        if stem.startswith(prefixes):
            return family
    return "generic"


def infer_model_version(model_path: str | Path) -> str:
    return family_to_version(infer_model_family(model_path), model_path)


def family_to_version(family: str, model_path: str | Path | None = None) -> str:
    family = str(family or "").strip().lower()
    if family == "yolo_world":
        stem = Path(str(model_path or "")).stem.lower()
        return "YOLO-World v2" if "worldv2" in stem else "YOLO-World"
    mapping = {
        "yolo26": "YOLO26",
        "yolo12": "YOLO12",
        "yolo11": "YOLO11",
        "yolo10": "YOLO10",
        "yolov9": "YOLOv9",
        "yolov8": "YOLOv8",
        "yolov7": "YOLOv7",
        "yolov6": "YOLOv6",
        "yolov5": "YOLOv5",
        "yolov4": "YOLOv4/Darknet",
        "yolov3": "YOLOv3/Darknet",
        "yolox": "YOLOX",
        "yolor": "YOLOR",
        "yolo_nas": "YOLO-NAS",
        "ppyoloe": "PP-YOLOE",
        "rtdetr": "RT-DETR",
        "fastsam": "FastSAM",
        "sam": "SAM",
        "nas": "NAS",
        "generic": "通用 YOLO",
    }
    return mapping.get(family, family.upper())


def infer_model_task_type(model_path: str | Path, loaded_model: Any | None = None) -> str:
    if loaded_model is not None:
        task_value = str(getattr(loaded_model, "task", "") or "").strip().lower()
        if task_value:
            return _normalize_task(task_value)

    stem = Path(str(model_path or "")).stem.lower()
    if stem.endswith(("_seg", "-seg")) or "segment" in stem:
        return "segment"
    if stem.endswith(("_cls", "-cls")) or "classify" in stem:
        return "classify"
    if stem.endswith(("_pose", "-pose")) or "pose" in stem:
        return "pose"
    if stem.endswith(("_obb", "-obb")) or "obb" in stem:
        return "obb"
    if "track" in stem:
        return "track"
    if stem.startswith(("fastsam", "sam", "mobile_sam")):
        return "segment"
    return "detect"


__all__ = [
    "_CAPABILITY_LABELS",
    "_CAPABILITY_ORDER",
    "_DETECTION_LIKE_TASKS",
    "_EXTERNAL_YOLO_FAMILY_PREFIXES",
    "_LEGACY_YOLO_FAMILY_PREFIXES",
    "_MODERN_YOLO_FAMILY_PREFIXES",
    "_TASK_LABELS",
    "YoloCapability",
    "YoloModelProfile",
    "_metric_float",
    "_normalize_capability",
    "_normalize_task",
    "capability_to_label",
    "family_to_version",
    "infer_model_family",
    "infer_model_task_type",
    "infer_model_version",
    "task_prefers_directory_dataset",
    "task_type_to_label",
]
