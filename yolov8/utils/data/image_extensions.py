#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared image extension helpers backed by config and environment."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Callable, Optional

import yaml


IMAGE_EXTENSIONS_CONFIG_KEY = "data_pipeline.image.extensions"
IMAGE_EXTENSIONS_ENV = "YOLOV8_IMAGE_EXTENSIONS"


def normalize_image_extensions(value: Any) -> tuple[str, ...]:
    """Normalize configured image extensions to lowercase dot-prefixed values."""
    if value is None:
        return ()

    if isinstance(value, str):
        raw_items = re.split(r"[,;\s]+", value)
    elif isinstance(value, Sequence):
        raw_items = value
    else:
        return ()

    extensions: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        extension = str(item).strip().lower()
        if not extension:
            continue
        if not extension.startswith("."):
            extension = f".{extension}"
        if extension not in seen:
            extensions.append(extension)
            seen.add(extension)
    return tuple(extensions)


def get_configured_image_extensions(config: Optional[Any] = None) -> tuple[str, ...]:
    """Read supported image extensions from env, config manager, or config files."""
    env_extensions = normalize_image_extensions(os.getenv(IMAGE_EXTENSIONS_ENV))
    if env_extensions:
        return env_extensions

    config_extensions = normalize_image_extensions(_read_from_config(config))
    if config_extensions:
        return config_extensions

    manager_extensions = normalize_image_extensions(_read_from_config_manager())
    if manager_extensions:
        return manager_extensions

    return normalize_image_extensions(_read_from_config_files())


def iter_image_files(
    directory: str | Path,
    recursive: bool = False,
    config: Optional[Any] = None,
    *,
    should_cancel: Callable[[], bool] | None = None,
) -> list[Path]:
    """Return configured image files in a deterministic order."""
    root = Path(directory)
    extensions = set(get_configured_image_extensions(config))
    if not extensions or not root.exists():
        return []
    if root.is_file():
        return [root] if root.suffix.lower() in extensions else []

    pattern = "**/*" if recursive else "*"
    image_files: list[Path] = []
    for path in root.glob(pattern):
        if should_cancel is not None and should_cancel():
            raise RuntimeError("Dataset operation was cancelled")
        if path.is_file() and path.suffix.lower() in extensions:
            image_files.append(path)
    return sorted(image_files)


def index_image_files_by_stem(
    directory: str | Path,
    recursive: bool = False,
    config: Optional[Any] = None,
) -> dict[str, Path]:
    """Index configured image files by filename stem."""
    image_files: dict[str, Path] = {}
    for image_file in iter_image_files(directory, recursive=recursive, config=config):
        image_files.setdefault(image_file.stem, image_file)
    return image_files


def find_image_for_stem(
    directory: str | Path,
    stem: str,
    recursive: bool = False,
    config: Optional[Any] = None,
) -> Optional[Path]:
    """Find the configured image file matching a label stem."""
    return index_image_files_by_stem(directory, recursive=recursive, config=config).get(stem)


def _read_from_config(config: Optional[Any]) -> Any:
    if config is None:
        return None
    if isinstance(config, Mapping):
        return _read_nested_mapping(config, IMAGE_EXTENSIONS_CONFIG_KEY)
    if not hasattr(config, "get"):
        return None
    try:
        return config.get(IMAGE_EXTENSIONS_CONFIG_KEY, None)
    except TypeError:
        return config.get(IMAGE_EXTENSIONS_CONFIG_KEY)


def _read_from_config_manager() -> Any:
    try:
        from yolov8.utils.config import get_config_manager

        return get_config_manager().get(IMAGE_EXTENSIONS_CONFIG_KEY, None)
    except Exception:
        return None


def _read_from_config_files() -> Any:
    package_root = Path(__file__).resolve().parents[2]
    candidates = (
        Path.cwd() / "config.yaml",
        package_root / "config.yaml",
        package_root / "config" / "default_config.yaml",
    )
    for candidate in candidates:
        data = _read_yaml_mapping(candidate)
        configured = _read_nested_mapping(data, IMAGE_EXTENSIONS_CONFIG_KEY)
        if configured:
            return configured
    return None


def _read_yaml_mapping(path: Path) -> Mapping[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as file:
            data = yaml.safe_load(file) or {}
    except Exception:
        return {}
    return data if isinstance(data, Mapping) else {}


def _read_nested_mapping(data: Mapping[str, Any], key: str) -> Any:
    current: Any = data
    for part in key.split("."):
        if not isinstance(current, Mapping):
            return None
        current = current.get(part)
    return current
