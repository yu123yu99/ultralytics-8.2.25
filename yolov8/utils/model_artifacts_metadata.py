#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Metadata and validation history helpers for unified model artifacts."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from yolov8.utils.model_artifacts_paths import (
    _normalize_rel_path,
    resolve_project_path,
    resolve_unified_model_dir,
    to_unified_relative_path,
)
from yolov8.utils.model_artifacts_records import (
    ModelValidationRecord,
    UnifiedModelRecord,
    _MAX_VALIDATION_HISTORY,
    _METADATA_UNSET,
    _MODEL_LIBRARY_META_FILE,
    _metric_float,
    normalize_model_tags,
    normalize_model_task_type,
    validation_record_primary_metric_value,
)
from yolov8.utils.yolo_family_adapter import (
    infer_model_family,
    infer_model_task_type,
    infer_model_version,
)


def _validation_record_to_dict(record: ModelValidationRecord) -> dict[str, object]:
    return {
        "model_path": _normalize_rel_path(record.model_path),
        "dataset_path": _normalize_rel_path(record.dataset_path),
        "checked_at": str(record.checked_at or ""),
        "map50": float(record.map50),
        "map5095": float(record.map5095),
        "precision": float(record.precision),
        "recall": float(record.recall),
        "task_type": normalize_model_task_type(record.task_type),
        "family": str(record.family or ""),
        "version": str(record.version or ""),
        "primary_metric_label": str(record.primary_metric_label or "mAP50"),
        "extra_metrics": {
            str(key): float(value)
            for key, value in dict(record.extra_metrics or {}).items()
            if isinstance(key, str)
        },
    }


def _normalize_validation_history(raw_history) -> list[ModelValidationRecord]:
    if not isinstance(raw_history, list):
        return []

    history: list[ModelValidationRecord] = []
    for item in raw_history:
        if isinstance(item, ModelValidationRecord):
            history.append(item)
            continue
        if not isinstance(item, dict):
            continue
        model_path = _normalize_rel_path(str(item.get("model_path", "") or ""))
        checked_at = str(item.get("checked_at", "") or "")
        if not model_path or not checked_at:
            continue
        history.append(
            ModelValidationRecord(
                model_path=model_path,
                dataset_path=_normalize_rel_path(str(item.get("dataset_path", "") or "")),
                checked_at=checked_at,
                map50=_metric_float(item.get("map50", item.get("mAP50", 0.0))),
                map5095=_metric_float(item.get("map5095", item.get("mAP50-95", 0.0))),
                precision=_metric_float(item.get("precision", item.get("Precision", 0.0))),
                recall=_metric_float(item.get("recall", item.get("Recall", 0.0))),
                task_type=normalize_model_task_type(item.get("task_type")),
                family=str(item.get("family", "") or ""),
                version=str(item.get("version", "") or ""),
                primary_metric_label=str(item.get("primary_metric_label", "mAP50") or "mAP50"),
                extra_metrics={
                    str(key): _metric_float(value)
                    for key, value in dict(item.get("extra_metrics", {}) or {}).items()
                    if str(key)
                },
            )
        )
    return history[:_MAX_VALIDATION_HISTORY]


def _best_validation_record(
    history: list[ModelValidationRecord],
) -> ModelValidationRecord | None:
    if not history:
        return None
    return max(
        history,
        key=lambda item: (
            validation_record_primary_metric_value(item),
            item.map5095,
            item.precision,
            item.recall,
            item.checked_at,
        ),
    )


def resolve_model_library_metadata_path(
    project_root: str | Path | None = None,
    *,
    create_parent: bool = False,
) -> Path:
    """Return the metadata file path stored alongside unified model files."""
    weights_dir = resolve_unified_model_dir(project_root, create=create_parent)
    return weights_dir / _MODEL_LIBRARY_META_FILE


def _load_model_library_metadata_map(
    project_root: str | Path | None = None,
) -> dict[str, dict[str, object]]:
    metadata_path = resolve_model_library_metadata_path(project_root, create_parent=False)
    if not metadata_path.is_file():
        return {}

    try:
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    except Exception:
        return {}

    raw_models = payload.get("models") if isinstance(payload, dict) else payload
    if not isinstance(raw_models, dict):
        return {}

    normalized: dict[str, dict[str, object]] = {}
    for rel_path, entry in raw_models.items():
        if not isinstance(entry, dict):
            continue
        normalized_rel_path = _normalize_rel_path(str(rel_path))
        if not normalized_rel_path:
            continue
        task_type = normalize_model_task_type(entry.get("task_type"))
        tags = normalize_model_tags(entry.get("tags"))
        note = str(entry.get("note", "") or "").strip()
        validation_history = _normalize_validation_history(entry.get("validation_history"))
        item: dict[str, object] = {}
        if task_type:
            item["task_type"] = task_type
        if tags:
            item["tags"] = tags
        if note:
            item["note"] = note
        if validation_history:
            item["validation_history"] = [
                _validation_record_to_dict(record)
                for record in validation_history[:_MAX_VALIDATION_HISTORY]
            ]
        if item:
            normalized[normalized_rel_path] = item
    return normalized


def _save_model_library_metadata_map(
    metadata: dict[str, dict[str, object]],
    project_root: str | Path | None = None,
) -> None:
    metadata_path = resolve_model_library_metadata_path(project_root, create_parent=True)
    payload = {"models": metadata}
    metadata_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )


def update_model_library_metadata(
    relative_path: str,
    *,
    task_type=_METADATA_UNSET,
    tags=_METADATA_UNSET,
    note=_METADATA_UNSET,
    project_root: str | Path | None = None,
) -> dict[str, object]:
    """Create or update metadata for a model entry in the unified model directory."""
    normalized_rel_path = _normalize_rel_path(relative_path)
    if not normalized_rel_path:
        raise ValueError("模型相对路径不能为空")

    metadata = _load_model_library_metadata_map(project_root)
    entry = dict(metadata.get(normalized_rel_path, {}))

    if task_type is not _METADATA_UNSET:
        normalized_task_type = normalize_model_task_type(task_type)
        if normalized_task_type:
            entry["task_type"] = normalized_task_type
        else:
            entry.pop("task_type", None)

    if tags is not _METADATA_UNSET:
        normalized_tags = normalize_model_tags(tags)
        if normalized_tags:
            entry["tags"] = normalized_tags
        else:
            entry.pop("tags", None)

    if note is not _METADATA_UNSET:
        normalized_note = str(note or "").strip()
        if normalized_note:
            entry["note"] = normalized_note
        else:
            entry.pop("note", None)

    if entry:
        metadata[normalized_rel_path] = entry
    else:
        metadata.pop(normalized_rel_path, None)

    _save_model_library_metadata_map(metadata, project_root)
    return dict(metadata.get(normalized_rel_path, {}))


def record_model_validation_result(
    model_path: str | Path,
    dataset_path: str | Path,
    metrics: dict[str, object],
    *,
    project_root: str | Path | None = None,
    checked_at: datetime | None = None,
) -> ModelValidationRecord:
    """Append one validation result to the model library metadata."""
    if not model_path:
        raise ValueError("模型路径不能为空")

    resolved_model_path = resolve_project_path(model_path, project_root)
    rel_path = to_unified_relative_path(resolved_model_path, project_root)
    checked_time = checked_at or datetime.now()
    task_type = normalize_model_task_type(metrics.get("task_type")) or infer_model_task_type(rel_path)
    family = str(metrics.get("family", "") or infer_model_family(rel_path))
    version = str(metrics.get("version", "") or infer_model_version(rel_path))
    primary_metric_label = str(metrics.get("primary_metric_label", "mAP50") or "mAP50")
    excluded_metric_keys = {
        "task_type",
        "task_label",
        "family",
        "version",
        "primary_metric_label",
        "primary_metric_value",
        "display_metrics",
        "model_loader",
        "mAP50",
        "mAP50-95",
        "map50",
        "map5095",
        "Precision",
        "Recall",
        "precision",
        "recall",
    }
    record = ModelValidationRecord(
        model_path=rel_path,
        dataset_path=_normalize_rel_path(str(dataset_path or "")),
        checked_at=checked_time.strftime("%Y-%m-%d %H:%M:%S"),
        map50=_metric_float(metrics.get("mAP50", metrics.get("map50", 0.0))),
        map5095=_metric_float(metrics.get("mAP50-95", metrics.get("map5095", 0.0))),
        precision=_metric_float(metrics.get("Precision", metrics.get("precision", 0.0))),
        recall=_metric_float(metrics.get("Recall", metrics.get("recall", 0.0))),
        task_type=task_type,
        family=family,
        version=version,
        primary_metric_label=primary_metric_label,
        extra_metrics={
            str(key): _metric_float(value)
            for key, value in dict(metrics or {}).items()
            if isinstance(key, str)
            and key not in excluded_metric_keys
            and not isinstance(value, (dict, list, tuple))
        },
    )

    metadata = _load_model_library_metadata_map(project_root)
    entry = dict(metadata.get(rel_path, {}))
    history = _normalize_validation_history(entry.get("validation_history"))
    history.insert(0, record)
    if task_type:
        entry["task_type"] = task_type
    entry["validation_history"] = [
        _validation_record_to_dict(item)
        for item in history[:_MAX_VALIDATION_HISTORY]
    ]
    metadata[rel_path] = entry
    _save_model_library_metadata_map(metadata, project_root)
    return record


def list_model_validation_history(
    model_path: str | Path,
    *,
    project_root: str | Path | None = None,
) -> list[ModelValidationRecord]:
    """Return validation history for one model path."""
    if not model_path:
        return []
    rel_path = to_unified_relative_path(resolve_project_path(model_path, project_root), project_root)
    metadata = _load_model_library_metadata_map(project_root)
    return _normalize_validation_history(metadata.get(rel_path, {}).get("validation_history"))


def rank_model_validation_records(
    records: list[UnifiedModelRecord],
) -> list[UnifiedModelRecord]:
    """Return models that have validation records, sorted by their primary metric."""
    return sorted(
        [record for record in records if record.best_validation is not None],
        key=lambda record: (
            -validation_record_primary_metric_value(record.best_validation),
            -(record.best_validation.map5095 if record.best_validation else 0.0),
            record.name.lower(),
        ),
    )


def remove_model_library_metadata(
    relative_path: str,
    *,
    project_root: str | Path | None = None,
) -> None:
    """Remove metadata for a deleted or reset model entry."""
    normalized_rel_path = _normalize_rel_path(relative_path)
    if not normalized_rel_path:
        return

    metadata = _load_model_library_metadata_map(project_root)
    if normalized_rel_path not in metadata:
        return

    metadata.pop(normalized_rel_path, None)
    _save_model_library_metadata_map(metadata, project_root)


__all__ = [
    "_best_validation_record",
    "_load_model_library_metadata_map",
    "_normalize_validation_history",
    "_save_model_library_metadata_map",
    "_validation_record_to_dict",
    "list_model_validation_history",
    "rank_model_validation_records",
    "record_model_validation_result",
    "remove_model_library_metadata",
    "resolve_model_library_metadata_path",
    "update_model_library_metadata",
]
