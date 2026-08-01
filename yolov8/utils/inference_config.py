#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Helpers for resolving inference-related configuration across legacy keys."""

from typing import Any, Dict, Optional

from yolov8.utils.common.runtime_paths import (
    CONFIG_PATH_ATTRS,
    is_source_checkout,
    resolve_configured_path,
    resolve_runtime_path,
)
from yolov8.utils.config_migration import migrate_config_dict


DEFAULT_MODEL_PATH = "yolov8/weights/yolov8n.pt"


def _get_nested_value(data: Dict[str, Any], key: str) -> Any:
    value: Any = data
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _get_mapping(cfg: Any) -> Optional[Dict[str, Any]]:
    if isinstance(cfg, dict):
        return cfg

    for attr_name in ("data", "config"):
        mapping = getattr(cfg, attr_name, None)
        if isinstance(mapping, dict):
            return mapping

    return None


def _first_config_value(cfg: Any, *keys: str, default: Any = None) -> Any:
    for key in keys:
        if hasattr(cfg, "get"):
            try:
                value = cfg.get(key, None)
            except TypeError:
                value = None
            if value not in (None, ""):
                return value

    mapping = _get_mapping(cfg)
    if isinstance(mapping, dict):
        migrated = migrate_config_dict(mapping, include_aliases=False)
        for key in keys:
            value = _get_nested_value(migrated, key)
            if value not in (None, ""):
                return value

    return default


def _has_config_path(cfg: Any) -> bool:
    """Return whether a config object exposes a concrete source path."""
    for attr_name in CONFIG_PATH_ATTRS:
        value = getattr(cfg, attr_name, None)
        if value and not callable(value):
            return True
    return False


def get_inference_model_path(cfg: Any, default: str = DEFAULT_MODEL_PATH) -> str:
    configured = str(
        _first_config_value(
            cfg,
            "prediction.model_path",
            "model.weights_path",
            "model.path",
            "model.paths.predict",
            "model.paths.default",
            "model.paths.webcam",
            "model.paths.video",
            "model.paths.train",
            "training.model_path",
            "model.type",
            default=default,
        )
    )
    if _has_config_path(cfg):
        return str(resolve_configured_path(configured, config=cfg))
    if is_source_checkout():
        return configured

    resolved = resolve_runtime_path(configured)
    return str(resolved) if resolved.exists() else configured


def get_inference_output_dir(cfg: Any, default: str = "runs/predict") -> str:
    configured = str(
        _first_config_value(
            cfg,
            "prediction.output_dir",
            "paths.output",
            default=default,
        )
    )
    if _has_config_path(cfg):
        return str(resolve_configured_path(configured, config=cfg))
    return configured


def build_inference_params(
    cfg: Any,
    *,
    conf: Optional[float] = None,
    iou: Optional[float] = None,
    device: Optional[Any] = None,
    imgsz: Optional[int] = None,
    half: Optional[bool] = None,
) -> Dict[str, Any]:
    return {
        "conf": conf if conf is not None else _first_config_value(
            cfg,
            "prediction.conf",
            "inference.conf_threshold",
            default=0.25,
        ),
        "iou": iou if iou is not None else _first_config_value(
            cfg,
            "prediction.iou",
            "inference.iou_threshold",
            default=0.45,
        ),
        "device": device if device is not None else _first_config_value(
            cfg,
            "prediction.device",
            "inference.device",
            default="auto",
        ),
        "imgsz": imgsz if imgsz is not None else _first_config_value(
            cfg,
            "prediction.imgsz",
            "inference.img_size",
            default=640,
        ),
        "half": half if half is not None else _first_config_value(
            cfg,
            "prediction.half_precision",
            "inference.half_precision",
            default=False,
        ),
    }
