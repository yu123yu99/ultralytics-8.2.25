#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Legacy YOLO runtime discovery helpers."""
from __future__ import annotations

from pathlib import Path
import os

from yolov8.utils.common.runtime_paths import (
    build_runtime_root_candidates,
    resolve_configured_path,
    unique_paths,
)
from yolov8.utils.yolo_legacy_runtime_common import _config_get
from yolov8.utils.yolo_legacy_runtime_constants import (
    LEGACY_YOLO_FAMILIES,
    _CONFIG_KEY_MAP,
    _DISPLAY_NAME_MAP,
    _ENV_KEY_MAP,
    _SCRIPT_CANDIDATES,
)
from yolov8.utils.yolo_legacy_runtime_results import LegacyRuntimeInfo


def _candidate_roots(family: str, config=None, project_root: str | Path | None = None) -> list[Path]:
    candidates: list[Path] = []
    env_value = os.environ.get(_ENV_KEY_MAP[family], "").strip()
    cfg_value = _config_get(config, _CONFIG_KEY_MAP[family], "").strip()
    for raw in (cfg_value, env_value):
        if raw:
            candidates.append(resolve_configured_path(raw, config=config, project_root=project_root))

    family_token = family.replace("v", "")
    aliases = (family_token,) if family_token != family else ()
    candidates.extend(
        build_runtime_root_candidates(
            family,
            config=config,
            config_search_key="legacy_runtime.search_roots",
            env_search_key="YOLO_LEGACY_RUNTIME_SEARCH_ROOTS",
            default_parent_dirs=("legacy_runtimes",),
            aliases=aliases,
            project_root=project_root,
        )
    )
    return unique_paths(candidates)


def discover_legacy_runtime(
    family: str,
    config=None,
    project_root: str | Path | None = None,
) -> LegacyRuntimeInfo:
    family = str(family or "").strip().lower()
    if family not in LEGACY_YOLO_FAMILIES:
        raise ValueError(f"不支持的 legacy 家族：{family}")

    display_name = _DISPLAY_NAME_MAP[family]
    for root in _candidate_roots(family, config=config, project_root=project_root):
        if not root.exists() or not root.is_dir():
            continue
        train_script = ""
        val_script = ""
        for relative in _SCRIPT_CANDIDATES[family]["train"]:
            candidate = root / relative
            if candidate.exists():
                train_script = str(candidate)
                break
        for relative in _SCRIPT_CANDIDATES[family]["val"]:
            candidate = root / relative
            if candidate.exists():
                val_script = str(candidate)
                break
        if train_script or val_script:
            notes = []
            if not train_script:
                notes.append("未找到训练脚本")
            if not val_script:
                notes.append("未找到验证脚本")
            return LegacyRuntimeInfo(
                family=family,
                display_name=display_name,
                root_dir=str(root),
                train_script=train_script,
                val_script=val_script,
                available=True,
                discovery_notes=notes,
            )

    cfg_hint = _config_get(config, _CONFIG_KEY_MAP[family], "").strip()
    env_hint = os.environ.get(_ENV_KEY_MAP[family], "").strip()
    hint_parts = []
    if cfg_hint:
        hint_parts.append(f"设置页已配置：{cfg_hint}")
    if env_hint:
        hint_parts.append(f"环境变量 {_ENV_KEY_MAP[family]}={env_hint}")
    extra_hint = "；".join(hint_parts)
    message = f"未找到 {display_name} legacy runtime。" "请在设置页填写该版本源码目录，或配置对应环境变量后重试。"
    if extra_hint:
        message = f"{message} 当前线索：{extra_hint}"
    return LegacyRuntimeInfo(
        family=family,
        display_name=display_name,
        missing_reason=message,
    )


def list_legacy_runtimes(
    config=None,
    project_root: str | Path | None = None,
) -> list[LegacyRuntimeInfo]:
    return [
        discover_legacy_runtime(family, config=config, project_root=project_root)
        for family in LEGACY_YOLO_FAMILIES
    ]
