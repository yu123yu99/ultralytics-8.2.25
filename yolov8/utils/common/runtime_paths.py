#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Runtime path helpers shared by source and installed distributions."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = PACKAGE_ROOT.parent
CONFIG_PATH_ATTRS = ("_config_file", "config_path", "_path", "path")
GLOBAL_RUNTIME_SEARCH_ROOT_KEY = "runtime_discovery.search_roots"
GLOBAL_RUNTIME_SEARCH_ROOT_ENV = "YOLO_RUNTIME_SEARCH_ROOTS"
PROJECT_ROOT_ENV = "YOLOV8_PROJECT_ROOT"
RUNTIME_HOME_ENV = "YOLOV8_HOME"


def get_project_root(project_root: str | Path | None = None) -> Path:
    """Return an explicit root or the active writable runtime root."""
    if project_root is not None:
        return Path(project_root).expanduser().resolve()
    return get_runtime_root()


def get_package_root() -> Path:
    """Return the directory containing the installed ``yolov8`` package."""
    return PACKAGE_ROOT.resolve()


def is_source_checkout(project_root: str | Path | None = None) -> bool:
    """Return whether the package is running from a source checkout."""
    root = (
        Path(project_root).expanduser().resolve()
        if project_root is not None
        else get_package_root().parent
    )
    return (
        (root / "pyproject.toml").is_file()
        and (root / "yolov8" / "__init__.py").is_file()
    )


def get_runtime_root() -> Path:
    """Return the writable root used for config, logs, data, and outputs."""
    explicit_project_root = os.environ.get(PROJECT_ROOT_ENV, "").strip()
    if explicit_project_root:
        return Path(explicit_project_root).expanduser().resolve()

    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent

    explicit_home = os.environ.get(RUNTIME_HOME_ENV, "").strip()
    if explicit_home:
        return Path(explicit_home).expanduser().resolve()

    source_root = get_package_root().parent
    if is_source_checkout(source_root):
        return source_root

    return (Path.home() / ".yolov8").resolve()


def resolve_runtime_path(
    path_like: str | Path,
    *,
    runtime_root: str | Path | None = None,
    package_fallback: bool = True,
) -> Path:
    """Resolve a relative runtime path, with read-only package asset fallback."""
    path = Path(path_like).expanduser()
    if path.is_absolute():
        return path

    root = (
        Path(runtime_root).expanduser().resolve()
        if runtime_root is not None
        else get_runtime_root()
    )
    runtime_candidate = (root / path).resolve()
    if runtime_candidate.exists() or not package_fallback:
        return runtime_candidate

    parts = path.parts
    if parts and parts[0].casefold() == "yolov8":
        package_candidate = get_package_root().joinpath(*parts[1:]).resolve()
        if package_candidate.exists():
            return package_candidate

    return runtime_candidate


def resolve_configured_path(
    raw_path: str | Path,
    *,
    config: Any = None,
    project_root: str | Path | None = None,
) -> Path:
    """Resolve a configured path.

    Absolute paths are kept as-is. Relative paths are resolved against the
    config file directory when available, otherwise against the project root.
    """
    path = Path(raw_path).expanduser()
    if path.is_absolute():
        return path
    base_dir = _config_base_dir(config)
    return resolve_runtime_path(
        path,
        runtime_root=base_dir or get_project_root(project_root),
    )


def to_project_config_path(path_like: str | Path, *, project_root: str | Path | None = None) -> str:
    """Store paths relative to the project root when possible."""
    path = Path(path_like).expanduser().resolve()
    root = get_project_root(project_root)
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def split_config_path_list(value: Any) -> list[str]:
    """Normalize config/env path-list values into individual path strings."""
    if value in (None, ""):
        return []
    if isinstance(value, (list, tuple, set)):
        raw_items = value
    else:
        raw_items = str(value).split(os.pathsep)
    items: list[str] = []
    for raw_item in raw_items:
        for item in str(raw_item).split(","):
            stripped = item.strip()
            if stripped:
                items.append(stripped)
    return items


def build_runtime_root_candidates(
    family: str,
    *,
    config: Any = None,
    config_search_key: str = "",
    env_search_key: str = "",
    default_parent_dirs: tuple[str, ...] = (),
    aliases: tuple[str, ...] = (),
    project_root: str | Path | None = None,
) -> list[Path]:
    """Build generic runtime root candidates without hardcoded machine paths.

    Search roots can come from:
      - runtime_discovery.search_roots / YOLO_RUNTIME_SEARCH_ROOTS
      - a family group key such as legacy_runtime.search_roots
      - local project conventions such as legacy_runtimes/<family>
    """
    names = _unique_names((family, *aliases))
    configured_roots = _configured_search_root_values(
        config,
        config_search_key=config_search_key,
        env_search_key=env_search_key,
    )
    roots: list[Path] = []
    for raw in configured_roots:
        roots.append(resolve_configured_path(raw, config=config, project_root=project_root))

    cwd = Path.cwd()
    default_root = get_project_root(project_root) if project_root is not None else cwd
    for dirname in default_parent_dirs:
        roots.append(default_root / dirname)
    roots.extend([default_root, default_root.parent])

    candidates: list[Path] = []
    configured_root_count = len(configured_roots)
    for index, root in enumerate(roots):
        if index < configured_root_count:
            candidates.append(root)
        for name in names:
            candidates.append(root / name)
    return unique_paths(candidates)


def unique_paths(paths: list[Path]) -> list[Path]:
    """Return paths in order while removing duplicates."""
    seen: set[str] = set()
    unique: list[Path] = []
    for path in paths:
        key = str(path.resolve()) if path.exists() else str(path)
        if key in seen:
            continue
        seen.add(key)
        unique.append(path)
    return unique


def _config_base_dir(config: Any = None) -> Path | None:
    if config is None:
        return None
    for attr in CONFIG_PATH_ATTRS:
        value = getattr(config, attr, None)
        if not value or callable(value):
            continue
        path = Path(value).expanduser()
        return path.parent.resolve() if path.suffix else path.resolve()
    return None


def _configured_search_root_values(
    config: Any = None,
    *,
    config_search_key: str = "",
    env_search_key: str = "",
) -> list[str]:
    values: list[str] = []
    for key in (GLOBAL_RUNTIME_SEARCH_ROOT_KEY, config_search_key):
        if key:
            values.extend(split_config_path_list(_config_get(config, key)))
    for key in (GLOBAL_RUNTIME_SEARCH_ROOT_ENV, env_search_key):
        if key:
            values.extend(split_config_path_list(os.environ.get(key)))
    return values


def _config_get(config: Any = None, key: str = "") -> Any:
    if config is None or not key:
        return None
    getter = getattr(config, "get", None)
    if not callable(getter):
        return None
    try:
        return getter(key, None)
    except TypeError:
        return getter(key)


def _unique_names(names: tuple[str, ...]) -> list[str]:
    unique: list[str] = []
    for name in names:
        normalized = str(name or "").strip()
        if normalized and normalized not in unique:
            unique.append(normalized)
    return unique


__all__ = [
    "CONFIG_PATH_ATTRS",
    "GLOBAL_RUNTIME_SEARCH_ROOT_ENV",
    "GLOBAL_RUNTIME_SEARCH_ROOT_KEY",
    "PACKAGE_ROOT",
    "PROJECT_ROOT",
    "PROJECT_ROOT_ENV",
    "RUNTIME_HOME_ENV",
    "build_runtime_root_candidates",
    "get_package_root",
    "get_project_root",
    "get_runtime_root",
    "is_source_checkout",
    "resolve_configured_path",
    "resolve_runtime_path",
    "split_config_path_list",
    "to_project_config_path",
    "unique_paths",
]
