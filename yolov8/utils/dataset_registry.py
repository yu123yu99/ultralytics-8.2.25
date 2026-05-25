#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generic dataset registry and active dataset selection helpers."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


DATASET_REGISTRY_ENV = "YOLO_DATASET_REGISTRY_PATH"
DATASET_REGISTRY_CONFIG_KEY = "data.registry_path"
DEFAULT_DATASET_REGISTRY_PATH = "yolov8/config/datasets/registry.yaml"
ACTIVE_DATASET_CONFIG_KEYS = (
    "paths.data_config",
    "training.data_config",
    "data.dataset_path",
)


@dataclass(slots=True)
class DatasetValidationResult:
    """Validation summary for a YOLO dataset config or dataset directory."""

    data_config: str
    exists: bool
    is_yaml: bool
    train_exists: bool = False
    val_exists: bool = False
    class_count: int = 0
    names: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)

    @property
    def usable(self) -> bool:
        if not self.exists:
            return False
        if not self.is_yaml:
            return True
        return self.train_exists and self.val_exists and not self.issues


@dataclass(slots=True)
class DatasetRegistryRecord:
    """A reusable dataset entry that can be activated by GUI or services."""

    name: str
    data_config: str
    task_type: str = "detect"
    description: str = ""
    enabled: bool = True
    valid: bool = False
    class_count: int = 0
    last_checked_at: str = ""
    issues: list[str] = field(default_factory=list)


def _project_root(project_root: str | Path | None = None) -> Path:
    return Path(project_root).resolve() if project_root is not None else Path(__file__).resolve().parents[2]


def _config_get(config: Any, key: str, default: Any = None) -> Any:
    if config is None or not hasattr(config, "get"):
        return default
    try:
        return config.get(key, default)
    except TypeError:
        return config.get(key) or default


def _config_set(config: Any, key: str, value: Any) -> None:
    if config is not None and hasattr(config, "set"):
        config.set(key, value)


def _config_save(config: Any) -> None:
    if config is not None and hasattr(config, "save"):
        config.save()


def _resolve_path(root: Path, raw_path: str | Path) -> Path:
    path = Path(os.path.expandvars(str(raw_path or "")).strip())
    if path.is_absolute():
        return path
    return (root / path).resolve()


def _to_config_path(root: Path, path: str | Path) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        return str(resolved)


def resolve_dataset_registry_path(
    *,
    config: Any = None,
    project_root: str | Path | None = None,
) -> Path:
    """Resolve the registry path from env/config, then the project default."""

    root = _project_root(project_root)
    configured = str(os.environ.get(DATASET_REGISTRY_ENV, "") or "").strip()
    if not configured:
        configured = str(_config_get(config, DATASET_REGISTRY_CONFIG_KEY, "") or "").strip()
    if not configured:
        configured = DEFAULT_DATASET_REGISTRY_PATH
    return _resolve_path(root, configured)


def _empty_registry_payload() -> dict[str, Any]:
    return {"active": "", "datasets": []}


def load_dataset_registry_payload(
    *,
    config: Any = None,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    path = resolve_dataset_registry_path(config=config, project_root=project_root)
    if not path.is_file():
        return _empty_registry_payload()
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        return _empty_registry_payload()
    payload.setdefault("active", "")
    payload.setdefault("datasets", [])
    if not isinstance(payload["datasets"], list):
        payload["datasets"] = []
    return payload


def save_dataset_registry_payload(
    payload: dict[str, Any],
    *,
    config: Any = None,
    project_root: str | Path | None = None,
) -> Path:
    path = resolve_dataset_registry_path(config=config, project_root=project_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    safe_payload = {
        "active": str(payload.get("active", "") or ""),
        "datasets": list(payload.get("datasets", []) or []),
    }
    path.write_text(yaml.safe_dump(safe_payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def list_dataset_registry(
    *,
    config: Any = None,
    project_root: str | Path | None = None,
) -> list[DatasetRegistryRecord]:
    payload = load_dataset_registry_payload(config=config, project_root=project_root)
    records: list[DatasetRegistryRecord] = []
    for item in payload.get("datasets", []):
        if not isinstance(item, dict):
            continue
        try:
            records.append(DatasetRegistryRecord(**item))
        except TypeError:
            records.append(
                DatasetRegistryRecord(
                    name=str(item.get("name", "") or Path(str(item.get("data_config", ""))).stem),
                    data_config=str(item.get("data_config", "") or ""),
                    task_type=str(item.get("task_type", "detect") or "detect"),
                    description=str(item.get("description", "") or ""),
                    enabled=bool(item.get("enabled", True)),
                )
            )
    return records


def _dataset_yaml_root(yaml_path: Path, payload: dict[str, Any]) -> Path:
    raw_root = str(payload.get("path", "") or "").strip()
    if raw_root:
        return _resolve_path(yaml_path.parent, raw_root)
    return yaml_path.parent


def _resolve_dataset_split(yaml_path: Path, payload: dict[str, Any], key: str) -> Path:
    raw_value = str(payload.get(key, "") or "").strip()
    if not raw_value:
        return yaml_path.parent / "__missing__"
    path = Path(os.path.expandvars(raw_value))
    if path.is_absolute():
        return path
    return (_dataset_yaml_root(yaml_path, payload) / path).resolve()


def _names_from_payload(payload: dict[str, Any]) -> list[str]:
    names = payload.get("names", [])
    if isinstance(names, dict):
        return [str(names[key]) for key in sorted(names)]
    if isinstance(names, list):
        return [str(item) for item in names]
    return []


def validate_dataset_config(
    data_config: str | Path,
    *,
    project_root: str | Path | None = None,
) -> DatasetValidationResult:
    """Validate a generic YOLO data.yaml or a task-specific dataset directory."""

    root = _project_root(project_root)
    resolved = _resolve_path(root, data_config)
    exists = resolved.exists()
    is_yaml = resolved.suffix.lower() in {".yaml", ".yml"}
    result = DatasetValidationResult(data_config=_to_config_path(root, resolved), exists=exists, is_yaml=is_yaml)
    if not exists:
        result.issues.append("路径不存在")
        return result
    if not is_yaml:
        return result

    try:
        payload = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    except Exception as exc:
        result.issues.append(f"YAML 解析失败：{exc}")
        return result
    if not isinstance(payload, dict):
        result.issues.append("data.yaml 顶层结构必须是字典")
        return result

    names = _names_from_payload(payload)
    result.names = names
    result.class_count = len(names) or int(payload.get("nc", 0) or 0)
    train_path = _resolve_dataset_split(resolved, payload, "train")
    val_path = _resolve_dataset_split(resolved, payload, "val")
    result.train_exists = train_path.exists()
    result.val_exists = val_path.exists()
    if "train" not in payload:
        result.issues.append("缺少 train 字段")
    if "val" not in payload:
        result.issues.append("缺少 val 字段")
    if not result.train_exists:
        result.issues.append(f"train 路径不存在：{train_path}")
    if not result.val_exists:
        result.issues.append(f"val 路径不存在：{val_path}")
    if result.class_count <= 0:
        result.issues.append("缺少有效类别信息")
    return result


def _record_from_validation(
    *,
    name: str,
    task_type: str,
    description: str,
    validation: DatasetValidationResult,
) -> DatasetRegistryRecord:
    return DatasetRegistryRecord(
        name=name,
        data_config=validation.data_config,
        task_type=task_type or "detect",
        description=description,
        valid=validation.usable,
        class_count=validation.class_count,
        last_checked_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        issues=list(validation.issues),
    )


def register_dataset(
    *,
    name: str,
    data_config: str | Path,
    task_type: str = "detect",
    description: str = "",
    config: Any = None,
    project_root: str | Path | None = None,
    set_active: bool = False,
) -> DatasetRegistryRecord:
    """Upsert a generic dataset entry and optionally make it the active dataset."""

    root = _project_root(project_root)
    validation = validate_dataset_config(data_config, project_root=root)
    record_name = str(name or Path(str(data_config)).stem or "dataset").strip()
    record = _record_from_validation(
        name=record_name,
        task_type=task_type,
        description=description,
        validation=validation,
    )
    payload = load_dataset_registry_payload(config=config, project_root=root)
    records = [item for item in payload.get("datasets", []) if not isinstance(item, dict) or item.get("name") != record.name]
    records.append(asdict(record))
    payload["datasets"] = sorted(records, key=lambda item: str(item.get("name", "") if isinstance(item, dict) else ""))
    if set_active and record.valid:
        payload["active"] = record.name
    save_dataset_registry_payload(payload, config=config, project_root=root)
    if set_active and record.valid:
        set_active_dataset(record.data_config, name=record.name, config=config, project_root=root)
    return record


def set_active_dataset(
    data_config: str | Path,
    *,
    name: str = "",
    config: Any = None,
    project_root: str | Path | None = None,
) -> str:
    """Persist the selected dataset to all canonical training/validation keys."""

    root = _project_root(project_root)
    stored_path = _to_config_path(root, _resolve_path(root, data_config))
    if config is None:
        from yolov8.utils.config import get_config_manager

        config = get_config_manager()
    for key in ACTIVE_DATASET_CONFIG_KEYS:
        _config_set(config, key, stored_path)
    _config_set(config, "data.active_dataset", str(name or ""))
    _config_save(config)

    payload = load_dataset_registry_payload(config=config, project_root=root)
    if name:
        payload["active"] = name
    save_dataset_registry_payload(payload, config=config, project_root=root)
    return stored_path


def resolve_active_dataset_config(
    *,
    config: Any = None,
    project_root: str | Path | None = None,
) -> str:
    """Return the active dataset config from canonical config keys or registry."""

    root = _project_root(project_root)
    for key in ACTIVE_DATASET_CONFIG_KEYS:
        value = str(_config_get(config, key, "") or "").strip()
        if value and value.lower() != "null":
            return value

    payload = load_dataset_registry_payload(config=config, project_root=root)
    active_name = str(payload.get("active", "") or "").strip()
    if not active_name:
        return ""
    for record in list_dataset_registry(config=config, project_root=root):
        if record.name == active_name and record.enabled:
            return record.data_config
    return ""


__all__ = [
    "ACTIVE_DATASET_CONFIG_KEYS",
    "DATASET_REGISTRY_CONFIG_KEY",
    "DATASET_REGISTRY_ENV",
    "DatasetRegistryRecord",
    "DatasetValidationResult",
    "list_dataset_registry",
    "load_dataset_registry_payload",
    "register_dataset",
    "resolve_active_dataset_config",
    "resolve_dataset_registry_path",
    "save_dataset_registry_payload",
    "set_active_dataset",
    "validate_dataset_config",
]
