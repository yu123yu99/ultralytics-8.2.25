#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Path and file selection helpers for unified model artifacts."""
from __future__ import annotations

import shutil
from pathlib import Path

from yolov8.utils.common.hashing import hash_file
from yolov8.utils.common.runtime_paths import (
    is_source_checkout,
    resolve_runtime_path,
)
from yolov8.utils.model_artifacts_records import (
    _BASE_MODEL_PREFIXES,
    _SAFE_NAME_RE,
    _SUPPORTED_ROOT_MODEL_MIGRATION_EXTENSIONS,
    _SUPPORTED_UNIFIED_MODEL_EXTENSIONS,
)


def _get_project_root(project_root: str | Path | None = None) -> Path:
    if project_root is not None:
        return Path(project_root)

    from yolov8.utils.common.path import get_path_helper

    return get_path_helper().project_root


def resolve_unified_model_dir(
    project_root: str | Path | None = None,
    *,
    create: bool = False,
) -> Path:
    """返回统一模型目录 yolov8/weights。"""
    root = _get_project_root(project_root)
    weights_dir = root / "yolov8" / "weights"
    if create:
        weights_dir.mkdir(parents=True, exist_ok=True)
    return weights_dir


def _sha1_file(path: Path) -> str:
    """Return a legacy SHA-1 digest for compatibility callers only."""
    return hash_file(path, "sha1", used_for_security=False)


def _sha256_file(path: Path) -> str:
    return hash_file(path)


def _build_conflict_free_unified_name(target_dir: Path, source_name: str) -> Path:
    source_path = Path(source_name)
    stem = source_path.stem
    suffix = source_path.suffix
    index = 1
    while True:
        candidate = target_dir / f"{stem}_root_{index}{suffix}"
        if not candidate.exists():
            return candidate
        index += 1


def normalize_root_level_model_files(
    project_root: str | Path | None = None,
) -> list[str]:
    """将项目根目录中散落的模型/导出产物迁回统一模型目录。"""
    root = _get_project_root(project_root).resolve()
    if not root.is_dir():
        return []
    candidates = [
        path
        for path in root.iterdir()
        if path.is_file() and path.suffix.lower() in _SUPPORTED_ROOT_MODEL_MIGRATION_EXTENSIONS
    ]
    if not candidates:
        return []

    unified_dir = resolve_unified_model_dir(root, create=True)
    moved_rel_paths: list[str] = []
    for source_path in sorted(candidates, key=lambda item: item.name.lower()):
        target_path = unified_dir / source_path.name
        if target_path.exists():
            same_size = source_path.stat().st_size == target_path.stat().st_size
            if same_size and _sha256_file(source_path) == _sha256_file(target_path):
                source_path.unlink()
                moved_rel_paths.append(to_unified_relative_path(target_path, root))
                continue
            target_path = _build_conflict_free_unified_name(unified_dir, source_path.name)
        shutil.move(str(source_path), str(target_path))
        moved_rel_paths.append(to_unified_relative_path(target_path, root))
    return moved_rel_paths


def resolve_project_path(path: str | Path, project_root: str | Path | None = None) -> Path:
    """将相对路径按项目根目录解析为绝对路径。"""
    return resolve_runtime_path(
        path,
        runtime_root=_get_project_root(project_root),
        package_fallback=not is_source_checkout(),
    )


def to_unified_relative_path(path: str | Path, project_root: str | Path | None = None) -> str:
    """将统一模型目录中的文件转换为 yolov8/weights/... 相对路径。"""
    path_obj = Path(path)
    weights_dir = resolve_unified_model_dir(project_root, create=False).resolve()
    try:
        relative = path_obj.resolve().relative_to(weights_dir)
    except Exception:
        return str(path_obj).replace("\\", "/")
    return f"yolov8/weights/{relative.as_posix()}"


def sanitize_artifact_prefix(name: str) -> str:
    """清理训练运行名，生成适合保存为文件名前缀的文本。"""
    clean = _SAFE_NAME_RE.sub("_", (name or "").strip()).strip("._-")
    return clean or "train"


def _artifact_prefix_candidates(
    save_dir_path: Path,
    project_root: str | Path | None = None,
) -> list[str]:
    """为训练产物生成一组可回退的归档前缀。"""
    candidates: list[str] = []

    def _append(raw: str) -> None:
        prefix = sanitize_artifact_prefix(raw)
        if prefix and prefix not in candidates:
            candidates.append(prefix)

    _append(save_dir_path.name)
    _append(f"{save_dir_path.parent.name}_{save_dir_path.name}")

    relative = None
    try:
        runs_root = (_get_project_root(project_root) / "runs").resolve()
        relative = save_dir_path.resolve().relative_to(runs_root)
    except (OSError, ValueError):
        relative = None
    if relative is not None:
        _append("_".join(relative.parts))

    return candidates or ["train"]


def _sha256(path: Path) -> str:
    return hash_file(path)


def _files_match(source: Path, target: Path) -> bool:
    """判断两个文件是否可视为同一模型文件。"""
    if not target.exists():
        return False
    try:
        same_path = source.resolve() == target.resolve()
    except OSError:
        same_path = False
    if same_path:
        return True

    if source.stat().st_size != target.stat().st_size:
        return False
    return _sha256(source) == _sha256(target)


def _choose_sync_target(
    source: Path,
    save_dir_path: Path,
    artifact_name: str,
    *,
    project_root: str | Path | None = None,
) -> Path:
    """为单个训练产物选择稳定且不冲突的归档路径。"""
    unified_dir = resolve_unified_model_dir(project_root, create=True)
    prefixes = _artifact_prefix_candidates(save_dir_path, project_root)

    for prefix in prefixes:
        candidate = unified_dir / f"{prefix}_{artifact_name}"
        if not candidate.exists() or _files_match(source, candidate):
            return candidate

    base_prefix = prefixes[-1]
    suffix = 2
    while True:
        candidate = unified_dir / f"{base_prefix}_{suffix}_{artifact_name}"
        if not candidate.exists() or _files_match(source, candidate):
            return candidate
        suffix += 1


def _normalize_rel_path(path: str) -> str:
    return (path or "").replace("\\", "/").strip()


def _iter_unified_model_files(unified_dir: Path):
    return sorted(
        [
            path
            for path in unified_dir.iterdir()
            if path.is_file() and path.suffix.lower() in _SUPPORTED_UNIFIED_MODEL_EXTENSIONS
        ],
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )


def _find_training_artifact(weights_dir: Path, base_name: str) -> Path | None:
    for extension in _SUPPORTED_UNIFIED_MODEL_EXTENSIONS:
        candidate = weights_dir / f"{base_name}{extension}"
        if candidate.is_file():
            return candidate
    return None


def _get_prediction_model_path(config) -> str:
    if config is None:
        return ""
    getter = getattr(config, "get_model_path", None)
    if callable(getter):
        return _normalize_rel_path(str(getter("") or ""))
    getter = getattr(config, "get", None)
    if callable(getter):
        return _normalize_rel_path(str(getter("prediction.model_path", "") or ""))
    return ""


def _get_training_model_path(config) -> str:
    if config is None:
        return ""
    getter = getattr(config, "get", None)
    if callable(getter):
        explicit_value = getter("training.model_path", "")
        if explicit_value not in (None, ""):
            return _normalize_rel_path(str(explicit_value))
    getter = getattr(config, "get_training_model_path", None)
    if callable(getter):
        return _normalize_rel_path(str(getter("") or ""))
    return ""


def _classify_unified_model_source(path: Path) -> tuple[str, str]:
    name = path.name.lower()
    if any(name.endswith(f"_best{ext}") or name.endswith(f"_last{ext}") for ext in _SUPPORTED_UNIFIED_MODEL_EXTENSIONS):
        return "archived_training", "训练归档"
    if name.startswith(_BASE_MODEL_PREFIXES):
        return "base_model", "基础模型"
    return "manual", "手动入库"


__all__ = [
    "_artifact_prefix_candidates",
    "_choose_sync_target",
    "_classify_unified_model_source",
    "_files_match",
    "_find_training_artifact",
    "_get_prediction_model_path",
    "_get_project_root",
    "_get_training_model_path",
    "_iter_unified_model_files",
    "_normalize_rel_path",
    "_sha1_file",
    "_sha256_file",
    "_sha256",
    "normalize_root_level_model_files",
    "resolve_project_path",
    "resolve_unified_model_dir",
    "sanitize_artifact_prefix",
    "to_unified_relative_path",
]
