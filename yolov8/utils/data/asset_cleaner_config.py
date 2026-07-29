"""Validated configuration for destructive asset cleanup operations."""

from __future__ import annotations

import math
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


CONFIG_PREFIX = "asset_cleaner"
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
            raise TypeError("Asset cleaner config must provide get()")
        try:
            value = getter(key, _MISSING)
        except TypeError:
            value = getter(key, default=_MISSING)
    if value is _MISSING or value is None:
        raise ValueError(f"Missing asset cleaner config: {key}")
    return value


def _optional_positive_number(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive finite number or null")
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a positive finite number or null") from exc
    if not math.isfinite(normalized) or normalized <= 0:
        raise ValueError(f"{name} must be a positive finite number or null")
    return normalized


def _optional_positive_integer(value: Any, name: str) -> int | None:
    normalized = _optional_positive_number(value, name)
    if normalized is None:
        return None
    if not normalized.is_integer():
        raise ValueError(f"{name} must be a positive integer or null")
    return int(normalized)


def _boolean(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in {0, 1}:
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
    raise ValueError(f"{name} must be boolean")


@dataclass(frozen=True, slots=True)
class ConfiguredCleanupRule:
    name: str
    path: str
    pattern: str
    max_age_days: float | None
    max_size_mb: float | None
    max_count: int | None

    @classmethod
    def from_mapping(cls, value: Any, index: int) -> "ConfiguredCleanupRule":
        if not isinstance(value, Mapping):
            raise ValueError(f"{CONFIG_PREFIX}.rules[{index}] must be a mapping")
        name = value.get("name")
        path_value = value.get("path")
        pattern = value.get("pattern")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{CONFIG_PREFIX}.rules[{index}].name must be non-empty")
        if not isinstance(path_value, str) or not path_value.strip():
            raise ValueError(f"{CONFIG_PREFIX}.rules[{index}].path must be non-empty")
        relative_path = Path(path_value.strip())
        if (
            relative_path == Path(".")
            or relative_path.is_absolute()
            or ".." in relative_path.parts
        ):
            raise ValueError(
                f"{CONFIG_PREFIX}.rules[{index}].path must stay relative to the project"
            )
        if not isinstance(pattern, str) or not pattern.strip():
            raise ValueError(f"{CONFIG_PREFIX}.rules[{index}].pattern must be non-empty")
        if ".." in Path(pattern.strip()).parts:
            raise ValueError(
                f"{CONFIG_PREFIX}.rules[{index}].pattern cannot traverse parents"
            )
        max_age_days = _optional_positive_number(
            value.get("max_age_days"),
            f"{CONFIG_PREFIX}.rules[{index}].max_age_days",
        )
        max_size_mb = _optional_positive_number(
            value.get("max_size_mb"),
            f"{CONFIG_PREFIX}.rules[{index}].max_size_mb",
        )
        max_count = _optional_positive_integer(
            value.get("max_count"),
            f"{CONFIG_PREFIX}.rules[{index}].max_count",
        )
        if max_age_days is None and max_size_mb is None and max_count is None:
            raise ValueError(
                f"{CONFIG_PREFIX}.rules[{index}] must define a cleanup limit"
            )
        return cls(
            name=name.strip(),
            path=str(relative_path),
            pattern=pattern.strip(),
            max_age_days=max_age_days,
            max_size_mb=max_size_mb,
            max_count=max_count,
        )


@dataclass(frozen=True, slots=True)
class AssetCleanerSettings:
    rules: tuple[ConfiguredCleanupRule, ...]
    allowed_archive_formats: tuple[str, ...]
    archive_overwrite: bool

    @classmethod
    def from_config(cls, config: Any = None) -> "AssetCleanerSettings":
        raw_rules = _read(config, "rules")
        if (
            isinstance(raw_rules, (str, bytes))
            or not isinstance(raw_rules, Sequence)
            or not raw_rules
        ):
            raise ValueError(f"{CONFIG_PREFIX}.rules must be a non-empty sequence")
        rules = tuple(
            ConfiguredCleanupRule.from_mapping(value, index)
            for index, value in enumerate(raw_rules)
        )
        names = [rule.name for rule in rules]
        if len(set(names)) != len(names):
            raise ValueError(f"{CONFIG_PREFIX}.rules names must be unique")

        raw_formats = _read(config, "allowed_archive_formats")
        if (
            isinstance(raw_formats, (str, bytes))
            or not isinstance(raw_formats, Sequence)
            or not raw_formats
        ):
            raise ValueError(
                f"{CONFIG_PREFIX}.allowed_archive_formats must be a non-empty sequence"
            )
        available_formats = {name for name, _description in shutil.get_archive_formats()}
        formats: list[str] = []
        for raw_format in raw_formats:
            normalized = str(raw_format).strip().lower()
            if not normalized or normalized not in available_formats:
                raise ValueError(
                    f"Unsupported asset cleaner archive format: {raw_format!r}"
                )
            if normalized not in formats:
                formats.append(normalized)

        return cls(
            rules=rules,
            allowed_archive_formats=tuple(formats),
            archive_overwrite=_boolean(
                _read(config, "archive_overwrite"),
                f"{CONFIG_PREFIX}.archive_overwrite",
            ),
        )


__all__ = [
    "CONFIG_PREFIX",
    "AssetCleanerSettings",
    "ConfiguredCleanupRule",
]
