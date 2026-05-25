#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Common helpers for legacy YOLO runtime bridges."""
from __future__ import annotations

from pathlib import Path

def _config_get(config, key: str, default: str = "") -> str:
    if config is None:
        return default
    getter = getattr(config, "get", None)
    if callable(getter):
        value = getter(key, default)
        return default if value in (None, "") else str(value)
    return default



def _project_root(project_root: str | Path | None = None) -> Path:
    return Path(project_root or Path.cwd()).resolve()


def _default_install_root(project_root: str | Path | None = None) -> Path:
    return _project_root(project_root) / "legacy_runtimes"


def _normalize_legacy_task(task_type: str | None) -> str:
    normalized = str(task_type or "").strip().lower().replace("-", "_")
    return normalized if normalized in {"detect", "classify", "segment"} else "detect"


def _infer_legacy_task_type(weights: str | Path) -> str:
    stem = Path(str(weights or "")).stem.lower()
    if stem.endswith(("_cls", "-cls")) or "classify" in stem:
        return "classify"
    if stem.endswith(("_seg", "-seg")) or "segment" in stem:
        return "segment"
    return "detect"



__all__ = [
    "_config_get",
    "_default_install_root",
    "_infer_legacy_task_type",
    "_normalize_legacy_task",
    "_project_root",
]
