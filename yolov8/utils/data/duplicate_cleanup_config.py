"""Validated configuration for conservative utility-module cleanup."""

from __future__ import annotations

import string
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any


CONFIG_PREFIX = "duplicate_cleanup"
_MISSING = object()
_PROTECTED_SOURCES = frozenset({"__init__.py", "cleanup_duplicates.py"})


def _source(config: Any) -> Any:
    if config is not None:
        return config
    from yolov8.utils.config import get_config_manager

    return get_config_manager()


def _read(config: Any, name: str) -> Any:
    key = f"{CONFIG_PREFIX}.{name}"
    source = _source(config)
    if isinstance(source, Mapping):
        if key in source:
            value = source[key]
        else:
            value: Any = source
            for part in key.split("."):
                if not isinstance(value, Mapping) or part not in value:
                    value = _MISSING
                    break
                value = value[part]
    else:
        getter = getattr(source, "get", None)
        if not callable(getter):
            raise TypeError("Duplicate cleanup config must provide get()")
        try:
            value = getter(key, _MISSING)
        except TypeError:
            value = getter(key, default=_MISSING)
    if value is _MISSING or value is None:
        raise ValueError(f"Missing duplicate cleanup config: {key}")
    return value


def _string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _relative_path(
    value: Any,
    name: str,
    *,
    python_only: bool = False,
    allow_dot: bool = False,
) -> str:
    candidate = _string(value, name).replace("\\", "/")
    path = PurePosixPath(candidate)
    if (
        path.is_absolute()
        or ".." in path.parts
        or candidate == ".."
        or (candidate == "." and not allow_dot)
    ):
        raise ValueError(f"{name} must be a safe relative path")
    if python_only and path.suffix != ".py":
        raise ValueError(f"{name} must reference a Python module")
    return path.as_posix()


def _strings(value: Any, name: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be a string sequence")
    normalized = tuple(_string(item, name) for item in value)
    if not normalized or len(set(normalized)) != len(normalized):
        raise ValueError(f"{name} must contain unique values")
    return normalized


def _sha256(value: Any, name: str) -> str:
    digest = _string(value, name).casefold()
    if len(digest) != 64 or any(character not in string.hexdigits for character in digest):
        raise ValueError(f"{name} must be a 64-character hexadecimal SHA-256")
    return digest


@dataclass(frozen=True, slots=True)
class CleanupCandidate:
    group: str
    source: str
    replacement: str
    source_sha256: str


def _candidates(value: Any) -> tuple[CleanupCandidate, ...]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{CONFIG_PREFIX}.candidate_groups must be a mapping")
    candidates: list[CleanupCandidate] = []
    seen_sources: set[str] = set()
    for raw_group, records in value.items():
        group = _string(raw_group, f"{CONFIG_PREFIX}.candidate_groups group")
        if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
            raise ValueError(f"{CONFIG_PREFIX}.candidate_groups.{group} must be a list")
        for index, record in enumerate(records):
            name = f"{CONFIG_PREFIX}.candidate_groups.{group}[{index}]"
            if not isinstance(record, Mapping):
                raise ValueError(f"{name} must be a mapping")
            source = _relative_path(record.get("source"), f"{name}.source", python_only=True)
            replacement = _relative_path(
                record.get("replacement"),
                f"{name}.replacement",
                python_only=True,
            )
            if source in _PROTECTED_SOURCES or PurePosixPath(source).name in _PROTECTED_SOURCES:
                raise ValueError(f"{name}.source is protected")
            if source == replacement:
                raise ValueError(f"{name} source and replacement must differ")
            if source in seen_sources:
                raise ValueError(f"Duplicate cleanup source configured twice: {source}")
            seen_sources.add(source)
            candidates.append(
                CleanupCandidate(
                    group=group,
                    source=source,
                    replacement=replacement,
                    source_sha256=_sha256(
                        record.get("source_sha256"),
                        f"{name}.source_sha256",
                    ),
                )
            )
    return tuple(candidates)


@dataclass(frozen=True, slots=True)
class DuplicateCleanupSettings:
    project_root: str
    utils_dir: str
    backup_dir: str
    guide_path: str
    confirmation_token: str
    scan_roots: tuple[str, ...]
    excluded_directories: tuple[str, ...]
    candidates: tuple[CleanupCandidate, ...]

    @classmethod
    def from_config(cls, config: Any = None) -> "DuplicateCleanupSettings":
        source = _source(config)
        return cls(
            project_root=_relative_path(
                _read(source, "project_root"),
                f"{CONFIG_PREFIX}.project_root",
                allow_dot=True,
            ),
            utils_dir=_relative_path(
                _read(source, "utils_dir"),
                f"{CONFIG_PREFIX}.utils_dir",
            ),
            backup_dir=_relative_path(
                _read(source, "backup_dir"),
                f"{CONFIG_PREFIX}.backup_dir",
            ),
            guide_path=_relative_path(
                _read(source, "guide_path"),
                f"{CONFIG_PREFIX}.guide_path",
            ),
            confirmation_token=_string(
                _read(source, "confirmation_token"),
                f"{CONFIG_PREFIX}.confirmation_token",
            ),
            scan_roots=tuple(
                _relative_path(item, f"{CONFIG_PREFIX}.scan_roots")
                for item in _strings(
                    _read(source, "scan_roots"),
                    f"{CONFIG_PREFIX}.scan_roots",
                )
            ),
            excluded_directories=_strings(
                _read(source, "excluded_directories"),
                f"{CONFIG_PREFIX}.excluded_directories",
            ),
            candidates=_candidates(_read(source, "candidate_groups")),
        )


__all__ = [
    "CONFIG_PREFIX",
    "CleanupCandidate",
    "DuplicateCleanupSettings",
]
