#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Helpers for excluding non-runtime repository cargo from scans and exports."""

from __future__ import annotations

import fnmatch
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import yaml

from yolov8.utils.common.process_utils import resolve_executable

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


@dataclass(frozen=True)
class TextEncodingIssue:
    """An invalid encoding or suspicious Unicode sequence in repository text."""

    path: Path
    kind: str
    line_number: int | None = None
    detail: str = ""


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
    return _load_repo_hygiene_section(config_path, "hardcoded_path_guard")


def load_text_encoding_guard_config(config_path: str | Path) -> dict[str, Any]:
    """Load the tracked-text encoding guard section from repo hygiene config."""
    return _load_repo_hygiene_section(config_path, "text_encoding_guard")


def iter_text_encoding_issues(root: str | Path, guard_config: dict[str, Any]) -> Iterator[TextEncodingIssue]:
    """Yield UTF-8, control-character, and known-mojibake issues in configured text files."""
    root_path = Path(root).resolve()
    known_tokens = tuple(str(item) for item in guard_config.get("known_mojibake_tokens", ()) if str(item))

    for path in _iter_guarded_text_files(root_path, guard_config):
        try:
            text = path.read_bytes().decode("utf-8")
        except UnicodeDecodeError as exc:
            yield TextEncodingIssue(path=path, kind="invalid_utf8", detail=f"byte_offset={exc.start}")
            continue

        # splitlines() consumes several C1 controls, including U+0085, before
        # the guard can report them. Repository line numbers only need LF here.
        for line_number, line in enumerate(text.split("\n"), start=1):
            if "\ufffd" in line:
                yield TextEncodingIssue(path=path, kind="replacement_character", line_number=line_number)
            if any(0xE000 <= ord(char) <= 0xF8FF for char in line):
                yield TextEncodingIssue(path=path, kind="private_use_character", line_number=line_number)
            if any(0x80 <= ord(char) <= 0x9F for char in line):
                yield TextEncodingIssue(path=path, kind="c1_control_character", line_number=line_number)

            matched_tokens = tuple(token for token in known_tokens if token in line)
            if matched_tokens:
                detail = ",".join(token.encode("unicode_escape").decode("ascii") for token in matched_tokens)
                yield TextEncodingIssue(
                    path=path,
                    kind="known_mojibake",
                    line_number=line_number,
                    detail=detail,
                )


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


def _load_repo_hygiene_section(config_path: str | Path, section: str) -> dict[str, Any]:
    data = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    return dict(data.get(section) or {})


def _iter_guarded_text_files(root: Path, guard_config: dict[str, Any]) -> Iterator[Path]:
    suffixes = {str(item).lower() for item in guard_config.get("text_suffixes", ())}
    filenames = {str(item).lower() for item in guard_config.get("text_filenames", ())}
    skipped_directories = {str(item).lower() for item in guard_config.get("skipped_directories", ())}
    excluded_paths = _normalize_repo_paths(guard_config.get("excluded_paths", ()))
    excluded_globs = tuple(str(item).lower() for item in guard_config.get("excluded_globs", ()) if str(item))

    for candidate in _iter_guard_candidates(root, guard_config):
        if not candidate.is_file():
            continue
        relative_path = _relative_repo_path(candidate, root)
        relative_parts = Path(relative_path).parts
        if any(part.lower() in skipped_directories for part in relative_parts[:-1]):
            continue
        if relative_path in excluded_paths or any(fnmatch.fnmatch(relative_path, pattern) for pattern in excluded_globs):
            continue
        if candidate.suffix.lower() not in suffixes and candidate.name.lower() not in filenames:
            continue
        yield candidate


def _iter_guard_candidates(root: Path, guard_config: dict[str, Any]) -> Iterator[Path]:
    if guard_config.get("tracked_only", False):
        git = resolve_executable("git")
        result = subprocess.run(  # noqa: S603 - resolved executable, fixed arguments
            [git, "-C", str(root), "ls-files", "-z"],
            capture_output=True,
            check=True,
        )
        for relative_path in result.stdout.decode("utf-8").split("\0"):
            if relative_path:
                yield root / relative_path
        return

    for scan_root in guard_config.get("scan_roots") or ["."]:
        start = (root / str(scan_root)).resolve()
        if not start.exists():
            continue
        if start.is_file():
            yield start
        else:
            yield from start.rglob("*")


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
    "TextEncodingIssue",
    "is_runtime_noise_path",
    "iter_hardcoded_path_matches",
    "iter_runtime_python_files",
    "iter_text_encoding_issues",
    "load_hardcoded_path_guard_config",
    "load_text_encoding_guard_config",
    "resolve_project_root",
]
