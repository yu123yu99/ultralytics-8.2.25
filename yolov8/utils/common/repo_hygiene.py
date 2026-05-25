#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Helpers for excluding non-runtime repository cargo from scans and exports."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import yaml

_NOISE_PARTS = {
    ".git",
    ".github",
    ".idea",
    ".kiro",
    ".pytest_cache",
    ".vscode",
    "__pycache__",
}
_NOISE_FILES = {
    "ops_feature_hub.bootstrap.bak.py",
}
_PACKAGE_NOISE_SUBTREES = (
    ("yolov8", "blackbox_records"),
    ("yolov8", "deployed_models"),
    ("yolov8", "logs"),
    ("yolov8", "mined_samples"),
    ("yolov8", "runs"),
    ("yolov8", "temp"),
    ("yolov8", "test_assets"),
    ("yolov8", "test_data"),
    ("yolov8", "tests"),
    ("yolov8", "weights", "hub"),
)
_TEXT_SUFFIXES = {
    ".cfg",
    ".ini",
    ".json",
    ".md",
    ".py",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}


@dataclass(frozen=True)
class HardcodedPathMatch:
    """A forbidden machine-local path found in a repository text file."""

    path: Path
    line_number: int
    fragment: str
    line: str


def _contains_subtree(parts: tuple[str, ...], subtree: tuple[str, ...]) -> bool:
    if len(parts) < len(subtree):
        return False
    for index in range(len(parts) - len(subtree) + 1):
        if parts[index : index + len(subtree)] == subtree:
            return True
    return False


def is_runtime_noise_path(path_like: str | Path) -> bool:
    """Return True when the path points at non-runtime package cargo."""
    path = Path(path_like)
    lowered_parts = tuple(part.lower() for part in path.parts)

    if any(part in _NOISE_PARTS for part in lowered_parts):
        return True
    if path.name.lower() in _NOISE_FILES:
        return True
    return any(_contains_subtree(lowered_parts, subtree) for subtree in _PACKAGE_NOISE_SUBTREES)


def iter_runtime_python_files(root: str | Path) -> Iterator[Path]:
    """Yield Python files below *root* while skipping repository cargo."""
    root_path = Path(root)
    for py_file in root_path.rglob("*.py"):
        if py_file.name.startswith("__") and py_file.name != "__init__.py":
            continue
        if is_runtime_noise_path(py_file):
            continue
        yield py_file


def load_hardcoded_path_guard_config(config_path: str | Path) -> dict[str, Any]:
    """Load the hardcoded path guard section from repo hygiene config."""
    data = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    return dict(data.get("hardcoded_path_guard") or {})


def iter_hardcoded_path_matches(root: str | Path, guard_config: dict[str, Any]) -> Iterator[HardcodedPathMatch]:
    """Yield forbidden project-local path fragments found outside allowed files."""
    root_path = Path(root).resolve()
    forbidden_fragments = [str(item) for item in guard_config.get("forbidden_fragments", []) if str(item)]
    if not forbidden_fragments:
        return

    allowed_paths = _normalize_repo_paths(guard_config.get("allowed_paths", ()))
    scan_roots = guard_config.get("scan_roots") or ["."]
    for scan_root in scan_roots:
        start = (root_path / str(scan_root)).resolve()
        if not start.exists():
            continue
        candidates = [start] if start.is_file() else start.rglob("*")
        for candidate in candidates:
            if not candidate.is_file() or not _is_text_file(candidate):
                continue
            relative_path = _relative_repo_path(candidate, root_path)
            if relative_path in allowed_paths or is_runtime_noise_path(candidate):
                continue
            yield from _iter_file_hardcoded_path_matches(candidate, forbidden_fragments)


def _iter_file_hardcoded_path_matches(path: Path, forbidden_fragments: list[str]) -> Iterator[HardcodedPathMatch]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError:
        return
    for line_number, line in enumerate(lines, start=1):
        for fragment in forbidden_fragments:
            if fragment in line:
                yield HardcodedPathMatch(path=path, line_number=line_number, fragment=fragment, line=line.strip())


def _normalize_repo_paths(paths: Any) -> set[str]:
    return {Path(str(path)).as_posix().lower() for path in paths or ()}


def _relative_repo_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root).as_posix().lower()
    except ValueError:
        return path.as_posix().lower()


def _is_text_file(path: Path) -> bool:
    return path.suffix.lower() in _TEXT_SUFFIXES


def resolve_project_root(root: str | Path) -> Path:
    """Resolve the project root when analysis starts from the package directory."""
    root_path = Path(root)
    if root_path.name == "yolov8" and (root_path.parent / "pyproject.toml").exists():
        return root_path.parent
    return root_path


__all__ = [
    "HardcodedPathMatch",
    "is_runtime_noise_path",
    "iter_hardcoded_path_matches",
    "iter_runtime_python_files",
    "load_hardcoded_path_guard_config",
    "resolve_project_root",
]
