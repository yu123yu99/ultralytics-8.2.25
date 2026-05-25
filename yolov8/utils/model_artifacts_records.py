#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared records and normalization helpers for unified model artifacts."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_TAG_SPLIT_RE = re.compile(r"[,，;；\n]+")
_BASE_MODEL_PREFIXES = (
    "yolo26",
    "yolov26",
    "yolo12",
    "yolov12",
    "yolov8",
    "yolo10",
    "yolov10",
    "yolo11",
    "rtdetr",
    "sam",
    "mobile_sam",
    "fastsam",
    "midas",
    "yolox",
    "yolor",
    "yolov4",
    "yolov3",
    "ppyoloe",
    "yolonas",
)
_SUPPORTED_UNIFIED_MODEL_EXTENSIONS = (".pt", ".pth", ".weights", ".pdparams")
_SUPPORTED_ROOT_MODEL_MIGRATION_EXTENSIONS = _SUPPORTED_UNIFIED_MODEL_EXTENSIONS + (
    ".onnx",
    ".engine",
    ".torchscript",
    ".tflite",
    ".xml",
    ".bin",
)
_MODEL_LIBRARY_META_FILE = "_model_library_meta.json"
_MAX_VALIDATION_HISTORY = 50
_MODEL_TASK_TYPE_LABELS = {
    "detect": "目标检测",
    "segment": "实例分割",
    "classify": "图像分类",
    "pose": "姿态估计",
    "obb": "旋转框检测",
    "track": "目标跟踪",
}
_MODEL_TASK_TYPE_ALIASES = {
    "detect": "detect",
    "detection": "detect",
    "det": "detect",
    "目标检测": "detect",
    "segment": "segment",
    "seg": "segment",
    "实例分割": "segment",
    "classify": "classify",
    "classification": "classify",
    "cls": "classify",
    "图像分类": "classify",
    "pose": "pose",
    "姿态估计": "pose",
    "obb": "obb",
    "旋转框检测": "obb",
    "track": "track",
    "tracking": "track",
    "目标跟踪": "track",
}
_MODEL_TASK_TYPE_ORDER = (
    "detect",
    "segment",
    "classify",
    "pose",
    "obb",
    "track",
)
_METADATA_UNSET = object()


@dataclass(slots=True)
class TrainingArtifactSyncResult:
    """Result of syncing training artifacts into the unified model directory."""

    save_dir: str = ""
    primary_rel_path: str = ""
    copied_rel_paths: list[str] = field(default_factory=list)

    @property
    def has_models(self) -> bool:
        return bool(self.copied_rel_paths)


@dataclass(slots=True)
class HistoricalTrainingArchiveResult:
    """Result of archiving historical training models."""

    discovered_runs: int = 0
    archived_runs: int = 0
    archived_rel_paths: list[str] = field(default_factory=list)
    primary_rel_paths: list[str] = field(default_factory=list)
    skipped_runs: int = 0

    @property
    def archived_models(self) -> int:
        return len(self.archived_rel_paths)


@dataclass(slots=True)
class ModelValidationRecord:
    """One model validation result stored in the model library."""

    model_path: str
    dataset_path: str
    checked_at: str
    map50: float = 0.0
    map5095: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    task_type: str = ""
    family: str = ""
    version: str = ""
    primary_metric_label: str = "mAP50"
    extra_metrics: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class UnifiedModelRecord:
    """A model entry inside the unified model directory."""

    relative_path: str
    absolute_path: str
    name: str
    size_bytes: int
    modified_at: float
    source_kind: str
    source_label: str
    is_current_prediction: bool = False
    is_current_training: bool = False
    status_labels: list[str] = field(default_factory=list)
    task_type: str = ""
    task_label: str = "未设置"
    tags: list[str] = field(default_factory=list)
    note: str = ""
    validation_history: list[ModelValidationRecord] = field(default_factory=list)
    latest_validation: ModelValidationRecord | None = None
    best_validation: ModelValidationRecord | None = None


@dataclass(slots=True)
class ArchivedModelGroup:
    """Archived training models grouped by training run."""

    group_key: str
    modified_at: float
    records: list[UnifiedModelRecord] = field(default_factory=list)
    protected: bool = False


def normalize_model_task_type(task_type: str | None) -> str:
    """Normalize the stored task type key for model metadata."""
    raw = str(task_type or "").strip()
    if not raw:
        return ""
    lowered = raw.lower().replace("-", "_").replace(" ", "_")
    return _MODEL_TASK_TYPE_ALIASES.get(lowered, _MODEL_TASK_TYPE_ALIASES.get(raw, ""))


def model_task_type_to_label(task_type: str | None) -> str:
    """Return a human-friendly Chinese label for a task type key."""
    normalized = normalize_model_task_type(task_type)
    return _MODEL_TASK_TYPE_LABELS.get(normalized, "未设置")


def list_supported_model_task_types() -> list[str]:
    """Return the supported internal task type keys in display order."""
    return list(_MODEL_TASK_TYPE_ORDER)


def normalize_model_tags(tags: str | list[str] | tuple[str, ...] | None) -> list[str]:
    """Normalize model tag input into a deduplicated tag list."""
    if tags is None:
        return []
    if isinstance(tags, str):
        raw_parts = _TAG_SPLIT_RE.split(tags)
    else:
        raw_parts = []
        for item in tags:
            raw_parts.extend(_TAG_SPLIT_RE.split(str(item)))

    normalized: list[str] = []
    for part in raw_parts:
        value = str(part or "").strip()
        if value and value not in normalized:
            normalized.append(value)
    return normalized


def _metric_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _normalize_metric_label(label: str | None) -> str:
    return str(label or "").strip().lower().replace("_", "").replace(" ", "")


def validation_record_primary_metric_value(record: ModelValidationRecord | None) -> float:
    if record is None:
        return 0.0
    label = _normalize_metric_label(record.primary_metric_label or "mAP50")
    if label in {"map50", "m_ap50"}:
        return float(record.map50)
    if label in {"map5095", "map50-95", "m_ap5095"}:
        return float(record.map5095)
    if label == "precision":
        return float(record.precision)
    if label == "recall":
        return float(record.recall)
    if label == "top1":
        return _metric_float(record.extra_metrics.get("Top1"), float(record.map50))
    if label == "top5":
        return _metric_float(record.extra_metrics.get("Top5"), float(record.map5095))
    if label == "box/map50":
        return _metric_float(record.extra_metrics.get("Box/mAP50"), float(record.map50))
    if label == "box/map50-95":
        return _metric_float(record.extra_metrics.get("Box/mAP50-95"), float(record.map5095))
    return _metric_float(record.extra_metrics.get(record.primary_metric_label), float(record.map50))


__all__ = [
    "ArchivedModelGroup",
    "HistoricalTrainingArchiveResult",
    "ModelValidationRecord",
    "TrainingArtifactSyncResult",
    "UnifiedModelRecord",
    "_BASE_MODEL_PREFIXES",
    "_MAX_VALIDATION_HISTORY",
    "_METADATA_UNSET",
    "_MODEL_LIBRARY_META_FILE",
    "_SAFE_NAME_RE",
    "_SUPPORTED_ROOT_MODEL_MIGRATION_EXTENSIONS",
    "_SUPPORTED_UNIFIED_MODEL_EXTENSIONS",
    "_metric_float",
    "list_supported_model_task_types",
    "model_task_type_to_label",
    "normalize_model_tags",
    "normalize_model_task_type",
    "validation_record_primary_metric_value",
]
