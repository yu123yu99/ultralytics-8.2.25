#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""训练产物与统一模型目录辅助工具。"""
from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from yolov8.utils.model_artifacts_metadata import (
    _best_validation_record,
    _load_model_library_metadata_map,
    _normalize_validation_history,
    list_model_validation_history,
    rank_model_validation_records,
    record_model_validation_result,
    remove_model_library_metadata,
    resolve_model_library_metadata_path,
    update_model_library_metadata,
)
from yolov8.utils.model_artifacts_paths import (
    _choose_sync_target,
    _classify_unified_model_source,
    _find_training_artifact,
    _get_prediction_model_path,
    _get_project_root,
    _get_training_model_path,
    _iter_unified_model_files,
    _normalize_rel_path,
    normalize_root_level_model_files,
    resolve_project_path,
    resolve_unified_model_dir,
    sanitize_artifact_prefix,
    to_unified_relative_path,
)
from yolov8.utils.model_artifacts_records import (
    ArchivedModelGroup,
    HistoricalTrainingArchiveResult,
    ModelValidationRecord,
    TrainingArtifactSyncResult,
    UnifiedModelRecord,
    _SUPPORTED_UNIFIED_MODEL_EXTENSIONS,
    list_supported_model_task_types,
    model_task_type_to_label,
    normalize_model_tags,
    normalize_model_task_type,
    validation_record_primary_metric_value as validation_record_primary_metric_value,
)
from yolov8.utils.yolo_family_adapter import (
    infer_model_family,
    infer_model_task_type,
)


@dataclass(frozen=True)
class ModelPathValidationResult:
    ok: bool
    model_path: str
    resolved_path: Path | None = None
    error: str = ""


def _infer_model_task_type_from_name(model_name: str) -> str:
    lowered = Path(model_name).stem.lower()
    if lowered.startswith("detect_"):
        return "detect"
    inferred = normalize_model_task_type(infer_model_task_type(model_name))
    family = infer_model_family(model_name)
    if family == "generic" and inferred == "detect":
        return "track" if "track" in lowered else ""
    return inferred


def _infer_model_task_type_from_run_dir(
    save_dir_path: Path,
    project_root: str | Path | None = None,
) -> str:
    try:
        runs_root = (_get_project_root(project_root) / "runs").resolve()
        relative = save_dir_path.resolve().relative_to(runs_root)
    except Exception:
        return ""

    if not relative.parts:
        return ""
    return normalize_model_task_type(relative.parts[0])


def _ensure_model_task_type_metadata(
    relative_path: str,
    task_type: str,
    *,
    project_root: str | Path | None = None,
) -> None:
    normalized_task_type = normalize_model_task_type(task_type)
    if not normalized_task_type:
        return
    existing = _load_model_library_metadata_map(project_root).get(_normalize_rel_path(relative_path), {})
    if existing.get("task_type"):
        return
    update_model_library_metadata(
        relative_path,
        task_type=normalized_task_type,
        project_root=project_root,
    )


def sync_training_run_models(
    save_dir: str | Path | None,
    *,
    project_root: str | Path | None = None,
) -> TrainingArtifactSyncResult:
    """将训练输出目录中的 best.pt / last.pt 同步到统一模型目录。"""
    if not save_dir:
        return TrainingArtifactSyncResult()

    save_dir_path = Path(save_dir)
    weights_dir = save_dir_path / "weights"
    if not weights_dir.is_dir():
        return TrainingArtifactSyncResult(save_dir=str(save_dir_path))

    copied_rel_paths: list[str] = []
    primary_rel_path = ""
    inferred_task_type = _infer_model_task_type_from_run_dir(save_dir_path, project_root)
    for artifact_base in ("best", "last"):
        source = _find_training_artifact(weights_dir, artifact_base)
        if source is None:
            continue

        artifact_name = source.name
        target = _choose_sync_target(
            source,
            save_dir_path,
            artifact_name,
            project_root=project_root,
        )
        if source.resolve() != target.resolve():
            shutil.copy2(source, target)

        rel_path = to_unified_relative_path(target, project_root)
        copied_rel_paths.append(rel_path)
        _ensure_model_task_type_metadata(
            rel_path,
            inferred_task_type,
            project_root=project_root,
        )
        if artifact_base == "best":
            primary_rel_path = rel_path

    if not primary_rel_path and copied_rel_paths:
        primary_rel_path = copied_rel_paths[0]

    return TrainingArtifactSyncResult(
        save_dir=str(save_dir_path),
        primary_rel_path=primary_rel_path,
        copied_rel_paths=copied_rel_paths,
    )


def find_preferred_trained_model(
    config=None,
    *,
    project_root: str | Path | None = None,
) -> str:
    """优先返回最近一次训练后的最佳模型路径。"""
    if config is not None:
        candidate = str(config.get("training.model_path", "") or "").strip()
        if candidate:
            resolved = resolve_project_path(candidate, project_root)
            if resolved.exists():
                return candidate.replace("\\", "/")

    unified_dir = resolve_unified_model_dir(project_root, create=False)
    if not unified_dir.is_dir():
        return ""

    candidates = [
        path
        for path in _iter_unified_model_files(unified_dir)
        if any(path.name.lower().endswith(f"_best{ext}") for ext in _SUPPORTED_UNIFIED_MODEL_EXTENSIONS)
    ]
    if not candidates:
        return ""
    return to_unified_relative_path(candidates[0], project_root)


def resolve_available_model_path(
    config=None,
    *,
    project_root: str | Path | None = None,
    preferred_model_path: str | Path | None = None,
) -> str:
    """Return an existing preferred model path, or fall back to the newest unified model."""
    candidates = []
    if preferred_model_path not in (None, ""):
        candidates.append(_normalize_rel_path(str(preferred_model_path)))
    prediction_model = _get_prediction_model_path(config)
    if prediction_model:
        candidates.append(prediction_model)

    for candidate in dict.fromkeys(candidates):
        if candidate and resolve_project_path(candidate, project_root).exists():
            return candidate

    unified_dir = resolve_unified_model_dir(project_root, create=False)
    if unified_dir.is_dir():
        unified_models = _iter_unified_model_files(unified_dir)
        if unified_models:
            return to_unified_relative_path(unified_models[0], project_root)

    return candidates[0] if candidates else ""


def validate_unified_model_path(
    model_path: str | Path,
    *,
    project_root: str | Path | None = None,
) -> ModelPathValidationResult:
    """Validate that a model path points to a supported, existing model artifact."""
    requested = str(model_path or "").strip()
    if not requested:
        return ModelPathValidationResult(False, "", None, "模型路径为空")

    resolved_path = resolve_project_path(requested, project_root).resolve()
    suffix = resolved_path.suffix.lower()
    if suffix not in _SUPPORTED_UNIFIED_MODEL_EXTENSIONS:
        supported = ", ".join(_SUPPORTED_UNIFIED_MODEL_EXTENSIONS)
        return ModelPathValidationResult(
            False,
            requested,
            resolved_path,
            f"不支持的模型格式: {suffix or '无扩展名'}，支持: {supported}",
        )

    if not resolved_path.exists():
        return ModelPathValidationResult(
            False,
            requested,
            resolved_path,
            f"模型文件不存在: {resolved_path}",
        )

    if not resolved_path.is_file():
        return ModelPathValidationResult(
            False,
            requested,
            resolved_path,
            f"模型路径不是文件: {resolved_path}",
        )

    return ModelPathValidationResult(
        True,
        to_unified_relative_path(resolved_path, project_root),
        resolved_path,
        "",
    )


def iter_historical_training_run_dirs(
    project_root: str | Path | None = None,
) -> list[Path]:
    """枚举项目 runs 目录下包含 best.pt/last.pt 的训练运行目录。"""
    root = _get_project_root(project_root)
    runs_root = root / "runs"
    if not runs_root.is_dir():
        return []

    run_dirs: dict[str, Path] = {}
    for weights_dir in runs_root.rglob("weights"):
        if not weights_dir.is_dir():
            continue
        if _find_training_artifact(weights_dir, "best") is None and _find_training_artifact(weights_dir, "last") is None:
            continue
        save_dir = weights_dir.parent.resolve()
        run_dirs[str(save_dir)] = save_dir

    def _mtime(save_dir: Path) -> float:
        weights_dir = save_dir / "weights"
        mtimes = [
            artifact.stat().st_mtime
            for artifact in (
                _find_training_artifact(weights_dir, "best"),
                _find_training_artifact(weights_dir, "last"),
            )
            if artifact is not None
        ]
        return max(mtimes) if mtimes else 0.0

    return sorted(run_dirs.values(), key=_mtime, reverse=True)


def archive_historical_training_models(
    project_root: str | Path | None = None,
) -> HistoricalTrainingArchiveResult:
    """将 runs 目录中的历史训练模型批量归档到统一模型目录。"""
    run_dirs = iter_historical_training_run_dirs(project_root)
    result = HistoricalTrainingArchiveResult(discovered_runs=len(run_dirs))

    for save_dir in run_dirs:
        sync_result = sync_training_run_models(save_dir, project_root=project_root)
        if not sync_result.has_models:
            result.skipped_runs += 1
            continue

        result.archived_runs += 1
        result.archived_rel_paths.extend(sync_result.copied_rel_paths)
        if sync_result.primary_rel_path:
            result.primary_rel_paths.append(sync_result.primary_rel_path)

    result.archived_rel_paths = list(dict.fromkeys(result.archived_rel_paths))
    result.primary_rel_paths = list(dict.fromkeys(result.primary_rel_paths))
    return result


def list_unified_models(
    config=None,
    *,
    project_root: str | Path | None = None,
) -> list[UnifiedModelRecord]:
    """列出统一模型目录中的可管理模型。"""
    normalize_root_level_model_files(project_root)
    unified_dir = resolve_unified_model_dir(project_root, create=False)
    if not unified_dir.is_dir():
        return []

    prediction_model = _get_prediction_model_path(config)
    training_model = _get_training_model_path(config)
    metadata_map = _load_model_library_metadata_map(project_root)
    records: list[UnifiedModelRecord] = []

    for model_path in _iter_unified_model_files(unified_dir):
        rel_path = to_unified_relative_path(model_path, project_root)
        source_kind, source_label = _classify_unified_model_source(model_path)
        metadata = metadata_map.get(rel_path, {})
        task_type = normalize_model_task_type(metadata.get("task_type")) or _infer_model_task_type_from_name(
            model_path.name
        )
        tags = normalize_model_tags(metadata.get("tags"))
        note = str(metadata.get("note", "") or "").strip()
        validation_history = _normalize_validation_history(metadata.get("validation_history"))
        latest_validation = validation_history[0] if validation_history else None
        best_validation = _best_validation_record(validation_history)
        is_current_prediction = rel_path == prediction_model
        is_current_training = rel_path == training_model
        status_labels: list[str] = []
        if is_current_prediction:
            status_labels.append("推理默认")
        if is_current_training:
            status_labels.append("训练默认")

        stat = model_path.stat()
        records.append(
            UnifiedModelRecord(
                relative_path=rel_path,
                absolute_path=str(model_path.resolve()),
                name=model_path.name,
                size_bytes=stat.st_size,
                modified_at=stat.st_mtime,
                source_kind=source_kind,
                source_label=source_label,
                is_current_prediction=is_current_prediction,
                is_current_training=is_current_training,
                status_labels=status_labels,
                task_type=task_type,
                task_label=model_task_type_to_label(task_type),
                tags=tags,
                note=note,
                validation_history=validation_history,
                latest_validation=latest_validation,
                best_validation=best_validation,
            )
        )

    return records


def get_archived_model_group_key(model_name: str) -> str:
    """根据归档文件名提取训练运行分组键。"""
    lowered = model_name.lower()
    suffixes = [
        f"_{base}{extension}"
        for base in ("best", "last")
        for extension in _SUPPORTED_UNIFIED_MODEL_EXTENSIONS
    ]
    for suffix in suffixes:
        if lowered.endswith(suffix):
            return model_name[: -len(suffix)]
    return Path(model_name).stem


def group_archived_model_records(
    records: list[UnifiedModelRecord],
) -> list[ArchivedModelGroup]:
    """将训练归档模型按运行分组，并标记受保护组。"""
    groups: dict[str, ArchivedModelGroup] = {}
    for record in records:
        if record.source_kind != "archived_training":
            continue
        group_key = get_archived_model_group_key(record.name)
        group = groups.get(group_key)
        if group is None:
            group = ArchivedModelGroup(group_key=group_key, modified_at=record.modified_at)
            groups[group_key] = group
        group.records.append(record)
        group.modified_at = max(group.modified_at, record.modified_at)
        if record.is_current_prediction or record.is_current_training:
            group.protected = True

    return sorted(
        groups.values(),
        key=lambda group: (-group.modified_at, group.group_key.lower()),
    )


def select_archived_model_cleanup_records(
    records: list[UnifiedModelRecord],
    *,
    keep_latest_groups: int = 5,
) -> list[UnifiedModelRecord]:
    """选择可安全清理的旧归档模型记录。"""
    keep_latest_groups = max(int(keep_latest_groups), 0)
    cleanup_records: list[UnifiedModelRecord] = []
    kept_groups = 0
    for group in group_archived_model_records(records):
        if group.protected:
            continue
        if kept_groups < keep_latest_groups:
            kept_groups += 1
            continue
        cleanup_records.extend(group.records)
    return cleanup_records


def delete_unified_model(
    model_path: str | Path,
    *,
    config=None,
    project_root: str | Path | None = None,
) -> str:
    """安全删除统一模型目录中的单个模型文件。"""
    resolved_path = resolve_project_path(model_path, project_root).resolve()
    unified_dir = resolve_unified_model_dir(project_root, create=False).resolve()
    try:
        resolved_path.relative_to(unified_dir)
    except Exception as exc:
        raise ValueError("只允许删除统一模型目录中的模型文件") from exc

    if not resolved_path.is_file():
        raise FileNotFoundError(f"模型文件不存在: {resolved_path}")

    rel_path = to_unified_relative_path(resolved_path, project_root)
    protected: list[str] = []
    if rel_path == _get_prediction_model_path(config):
        protected.append("推理默认")
    if rel_path == _get_training_model_path(config):
        protected.append("训练默认")
    if protected:
        raise ValueError(f"当前{'/'.join(protected)}模型不可删除，请先切换默认模型")

    resolved_path.unlink()
    remove_model_library_metadata(rel_path, project_root=project_root)
    return rel_path


__all__ = [
    "HistoricalTrainingArchiveResult",
    "ArchivedModelGroup",
    "ModelPathValidationResult",
    "ModelValidationRecord",
    "TrainingArtifactSyncResult",
    "UnifiedModelRecord",
    "archive_historical_training_models",
    "delete_unified_model",
    "find_preferred_trained_model",
    "get_archived_model_group_key",
    "group_archived_model_records",
    "iter_historical_training_run_dirs",
    "list_model_validation_history",
    "list_unified_models",
    "list_supported_model_task_types",
    "model_task_type_to_label",
    "normalize_model_tags",
    "normalize_model_task_type",
    "remove_model_library_metadata",
    "rank_model_validation_records",
    "record_model_validation_result",
    "resolve_available_model_path",
    "resolve_project_path",
    "resolve_model_library_metadata_path",
    "resolve_unified_model_dir",
    "sanitize_artifact_prefix",
    "select_archived_model_cleanup_records",
    "sync_training_run_models",
    "to_unified_relative_path",
    "update_model_library_metadata",
    "validate_unified_model_path",
    "validation_record_primary_metric_value",
]
