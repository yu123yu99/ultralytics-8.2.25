"""Validated settings for deterministic codebase analysis."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any


CONFIG_PREFIX = "code_analyzer"
_MISSING = object()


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
            raise TypeError("Code analyzer config must provide get()")
        try:
            value = getter(key, _MISSING)
        except TypeError:
            value = getter(key, default=_MISSING)
    if value is _MISSING or value is None:
        raise ValueError(f"Missing code analyzer config: {key}")
    return value


def _path(value: Any, name: str) -> Path:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f"{name} must be a non-empty path")
    return Path(value)


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer")
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if (
        not math.isfinite(normalized)
        or normalized <= 0
        or not normalized.is_integer()
    ):
        raise ValueError(f"{name} must be a positive integer")
    return int(normalized)


def _non_negative_integer(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a non-negative integer")
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a non-negative integer") from exc
    if (
        not math.isfinite(normalized)
        or normalized < 0
        or not normalized.is_integer()
    ):
        raise ValueError(f"{name} must be a non-negative integer")
    return int(normalized)


def _ratio(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite ratio between 0 and 1")
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite ratio between 0 and 1") from exc
    if not math.isfinite(normalized) or not 0 <= normalized <= 1:
        raise ValueError(f"{name} must be a finite ratio between 0 and 1")
    return normalized


def _boolean(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


@dataclass(frozen=True, slots=True)
class CodeAnalyzerSettings:
    default_root: Path
    max_source_file_bytes: int
    minimum_test_files: int
    type_hint_target_ratio: float
    config_usage_target_ratio: float
    include_test_files: bool

    @classmethod
    def from_config(cls, config: Any = None) -> "CodeAnalyzerSettings":
        prefix = CONFIG_PREFIX
        return cls(
            default_root=_path(
                _read(config, "default_root"),
                f"{prefix}.default_root",
            ),
            max_source_file_bytes=_positive_integer(
                _read(config, "max_source_file_bytes"),
                f"{prefix}.max_source_file_bytes",
            ),
            minimum_test_files=_non_negative_integer(
                _read(config, "minimum_test_files"),
                f"{prefix}.minimum_test_files",
            ),
            type_hint_target_ratio=_ratio(
                _read(config, "type_hint_target_ratio"),
                f"{prefix}.type_hint_target_ratio",
            ),
            config_usage_target_ratio=_ratio(
                _read(config, "config_usage_target_ratio"),
                f"{prefix}.config_usage_target_ratio",
            ),
            include_test_files=_boolean(
                _read(config, "include_test_files"),
                f"{prefix}.include_test_files",
            ),
        )


__all__ = ["CONFIG_PREFIX", "CodeAnalyzerSettings"]
