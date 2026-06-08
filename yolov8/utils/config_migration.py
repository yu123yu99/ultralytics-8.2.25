"""Utilities for normalizing legacy configuration keys into a preferred schema."""

from __future__ import annotations

from typing import Any, Dict, List

def fast_deepcopy(obj):
    """超轻量无循环引用的深拷贝，比 copy.deepcopy 快上百倍"""
    if isinstance(obj, dict):
        return {k: fast_deepcopy(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [fast_deepcopy(x) for x in obj]
    elif isinstance(obj, (set, tuple)):
        return type(obj)(fast_deepcopy(x) for x in obj)
    else:
        return obj


MIGRATION_RULES = [
    {
        "canonical": "prediction.conf",
        "read_from": [
            "prediction.conf",
            "inference.conf_threshold",
            "inference.confidence_threshold",
            "detection.confidence_threshold",
            "model.conf",
            "video.conf",
        ],
        "mirror_to": [
            "inference.conf_threshold",
            "inference.confidence_threshold",
            "detection.confidence_threshold",
            "model.conf",
            "video.conf",
        ],
    },
    {
        "canonical": "prediction.iou",
        "read_from": [
            "prediction.iou",
            "inference.iou_threshold",
            "detection.iou_threshold",
            "model.iou",
            "video.iou",
        ],
        "mirror_to": [
            "inference.iou_threshold",
            "detection.iou_threshold",
            "model.iou",
            "video.iou",
        ],
    },
    {
        "canonical": "prediction.max_det",
        "read_from": [
            "prediction.max_det",
            "detection.max_detections",
        ],
        "mirror_to": [
            "detection.max_detections",
        ],
    },
    {
        "canonical": "prediction.imgsz",
        "read_from": [
            "prediction.imgsz",
            "inference.img_size",
            "inference.imgsz",
            "detection.image_size",
            "model.imgsz",
        ],
        "mirror_to": [
            "inference.img_size",
            "inference.imgsz",
            "detection.image_size",
            "model.imgsz",
        ],
    },
    {
        "canonical": "prediction.device",
        "read_from": [
            "prediction.device",
            "inference.device",
            "model.device",
        ],
        "mirror_to": [
            "inference.device",
            "model.device",
        ],
    },
    {
        "canonical": "prediction.half_precision",
        "read_from": [
            "prediction.half_precision",
            "inference.half_precision",
            "model.half",
        ],
        "mirror_to": [
            "inference.half_precision",
            "model.half",
        ],
    },
    {
        "canonical": "prediction.output_dir",
        "read_from": [
            "prediction.output_dir",
            "inference.output_dir",
        ],
        "mirror_to": [
            "inference.output_dir",
        ],
    },
    {
        "canonical": "prediction.model_path",
        "read_from": [
            "prediction.model_path",
            "model.weights_path",
            "model.paths.predict",
            "model.path",
            "model.type",
        ],
        "mirror_to": [
            "model.weights_path",
            "model.paths.predict",
            "model.path",
            "model.type",
        ],
    },
    {
        "canonical": "inference.source",
        "read_from": [
            "inference.source",
            "video.default_source",
        ],
        "mirror_to": [],
    },
    # ── training 命名空间规范化规则 ────────────────────────────────────────
    # training.batch_size 是 GUI 层权威键名，training.batch 是 YOLO 原生别名
    # 两者共存时以 batch_size 为准，并同步 mirror 到 batch 供 YOLO model.train() 使用
    {
        "canonical": "training.batch_size",
        "read_from": [
            "training.batch_size",
            "training.batch",
        ],
        "mirror_to": [
            "training.batch",
        ],
    },
    # training.learning_rate 是 GUI 权威键名，training.lr0 是 YOLO 原生超参
    # 两者共存时以 learning_rate 为准，mirror 到 lr0 供 YOLO 实际训练使用
    {
        "canonical": "training.learning_rate",
        "read_from": [
            "training.learning_rate",
            "training.lr0",
        ],
        "mirror_to": [
            "training.lr0",
        ],
    },
    # training.model_path 统一权威，兼容旧字段 model.paths.train
    {
        "canonical": "training.model_path",
        "read_from": [
            "training.model_path",
            "model.paths.train",
        ],
        "mirror_to": [
            "model.paths.train",
        ],
    },
]

DEVICE_VALUE_PATHS = (
    "model.device",
    "prediction.device",
    "training.device",
    "validation.device",
    "inference.device",
)


ALIAS_TO_CANONICAL = {}
for rule in MIGRATION_RULES:
    for alias in rule["read_from"][1:]:
        ALIAS_TO_CANONICAL[alias] = rule["canonical"]


def _get_nested(data: Dict[str, Any], path: str) -> Any:
    current: Any = data
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _set_nested(data: Dict[str, Any], path: str, value: Any) -> None:
    current = data
    parts = path.split(".")
    for part in parts[:-1]:
        current = current.setdefault(part, {})
    current[parts[-1]] = fast_deepcopy(value)


def _delete_nested(data: Dict[str, Any], path: str) -> None:
    current = data
    parts = path.split(".")
    parents: List[tuple[Dict[str, Any], str]] = []
    for part in parts[:-1]:
        if not isinstance(current, dict) or part not in current:
            return
        parents.append((current, part))
        current = current[part]
    if isinstance(current, dict):
        current.pop(parts[-1], None)

    for parent, key in reversed(parents):
        child = parent.get(key)
        if isinstance(child, dict) and not child:
            parent.pop(key, None)


def _coerce_device_values(data: Dict[str, Any]) -> None:
    for path in DEVICE_VALUE_PATHS:
        value = _get_nested(data, path)
        if isinstance(value, int):
            _set_nested(data, path, str(value))


def canonicalize_config_key(key: str) -> str:
    return ALIAS_TO_CANONICAL.get(key, key)


def migrate_config_dict(
    data: Dict[str, Any],
    *,
    include_aliases: bool = True,
    drop_aliases: bool = False,
) -> Dict[str, Any]:
    migrated = fast_deepcopy(data)

    if drop_aliases:
        for rule in MIGRATION_RULES:
            for alias in rule["read_from"][1:] + rule["mirror_to"]:
                _delete_nested(migrated, alias)

    for rule in MIGRATION_RULES:
        resolved = None
        for candidate in rule["read_from"]:
            resolved = _get_nested(data, candidate)
            if resolved not in (None, ""):
                break
        if resolved in (None, ""):
            continue

        _set_nested(migrated, rule["canonical"], resolved)
        if include_aliases:
            for alias in rule["mirror_to"]:
                _set_nested(migrated, alias, resolved)

    _coerce_device_values(migrated)
    return migrated
