"""Validated configuration for transactional paired-dataset merging."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

from yolov8.data.path_validation import validate_configured_filename


_MISSING = object()


def _lookup(config: Any, key: str) -> Any:
    if isinstance(config, Mapping):
        current: Any = config
        for part in key.split("."):
            if not isinstance(current, Mapping) or part not in current:
                return _MISSING
            current = current[part]
        return current
    getter = getattr(config, "get", None)
    if not callable(getter):
        return _MISSING
    try:
        return getter(key, default=_MISSING)
    except TypeError:
        return getter(key, _MISSING)


def _read(config: Any, defaults: Any, name: str) -> Any:
    key = f"data_merge.{name}"
    value = _lookup(config, key) if config is not None else _MISSING
    if value is _MISSING:
        value = _lookup(defaults, key)
    if value is _MISSING:
        raise ValueError(f"Missing required configuration: {key}")
    return value


def _boolean(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off"}:
            return False
    raise ValueError(f"data_merge.{name} must be a boolean")


def _integer(value: Any, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or (
        isinstance(value, float) and not value.is_integer()
    ):
        raise ValueError(f"data_merge.{name} must be an integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"data_merge.{name} must be an integer") from exc
    if not minimum <= parsed <= maximum:
        raise ValueError(
            f"data_merge.{name} must be between {minimum} and {maximum}"
        )
    return parsed


def _number(value: Any, name: str, minimum: float, maximum: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"data_merge.{name} must be numeric") from exc
    if not math.isfinite(parsed) or not minimum <= parsed <= maximum:
        raise ValueError(
            f"data_merge.{name} must be between {minimum} and {maximum}"
        )
    return parsed


def _filename(value: Any, name: str) -> str:
    return validate_configured_filename(value, f"data_merge.{name}")


def _extension(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("data_merge.label_extension must be a file extension")
    parsed = value.strip().casefold()
    if not parsed.startswith(".") or any(
        separator in parsed for separator in ("/", "\\")
    ):
        raise ValueError("data_merge.label_extension must be a file extension")
    return parsed


def _names(value: Any, name: str, *, exact_count: int | None = None) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"data_merge.{name} must be a list")
    names = tuple(_filename(item, name) for item in value)
    if exact_count is not None and len(names) != exact_count:
        raise ValueError(f"data_merge.{name} must contain {exact_count} values")
    if not names or len({item.casefold() for item in names}) != len(names):
        raise ValueError(f"data_merge.{name} must contain unique values")
    return names


@dataclass(frozen=True)
class DatasetMergeSettings:
    recursive: bool
    split_names: tuple[str, ...]
    source_aliases: tuple[str, str]
    label_extension: str
    data_yaml_filenames: tuple[str, ...]
    require_data_yaml: bool
    require_matching_classes: bool
    fail_on_unmatched: bool
    max_source_files: int
    overwrite: bool
    reuse_if_unchanged: bool
    use_hardlinks: bool
    hardlink_fallback_to_copy: bool
    manifest_filename: str
    report_filename: str
    data_yaml_filename: str
    progress_interval: int
    transaction_retry_attempts: int
    transaction_retry_delay_seconds: float

    @classmethod
    def from_config(cls, config: Any = None) -> "DatasetMergeSettings":
        from yolov8.utils.common.env_config import get_config_manager

        defaults = get_config_manager()
        settings = cls(
            recursive=_boolean(_read(config, defaults, "recursive"), "recursive"),
            split_names=_names(_read(config, defaults, "split_names"), "split_names"),
            source_aliases=_names(
                _read(config, defaults, "source_aliases"),
                "source_aliases",
                exact_count=2,
            ),
            label_extension=_extension(_read(config, defaults, "label_extension")),
            data_yaml_filenames=_names(
                _read(config, defaults, "data_yaml_filenames"),
                "data_yaml_filenames",
            ),
            require_data_yaml=_boolean(
                _read(config, defaults, "require_data_yaml"),
                "require_data_yaml",
            ),
            require_matching_classes=_boolean(
                _read(config, defaults, "require_matching_classes"),
                "require_matching_classes",
            ),
            fail_on_unmatched=_boolean(
                _read(config, defaults, "fail_on_unmatched"),
                "fail_on_unmatched",
            ),
            max_source_files=_integer(
                _read(config, defaults, "max_source_files"),
                "max_source_files",
                1,
                10_000_000,
            ),
            overwrite=_boolean(_read(config, defaults, "overwrite"), "overwrite"),
            reuse_if_unchanged=_boolean(
                _read(config, defaults, "reuse_if_unchanged"),
                "reuse_if_unchanged",
            ),
            use_hardlinks=_boolean(
                _read(config, defaults, "use_hardlinks"),
                "use_hardlinks",
            ),
            hardlink_fallback_to_copy=_boolean(
                _read(config, defaults, "hardlink_fallback_to_copy"),
                "hardlink_fallback_to_copy",
            ),
            manifest_filename=_filename(
                _read(config, defaults, "manifest_filename"),
                "manifest_filename",
            ),
            report_filename=_filename(
                _read(config, defaults, "report_filename"),
                "report_filename",
            ),
            data_yaml_filename=_filename(
                _read(config, defaults, "data_yaml_filename"),
                "data_yaml_filename",
            ),
            progress_interval=_integer(
                _read(config, defaults, "progress_interval"),
                "progress_interval",
                1,
                10_000_000,
            ),
            transaction_retry_attempts=_integer(
                _read(config, defaults, "transaction_retry_attempts"),
                "transaction_retry_attempts",
                1,
                100,
            ),
            transaction_retry_delay_seconds=_number(
                _read(config, defaults, "transaction_retry_delay_seconds"),
                "transaction_retry_delay_seconds",
                0.0,
                60.0,
            ),
        )
        metadata_names = {
            settings.manifest_filename.casefold(),
            settings.report_filename.casefold(),
            settings.data_yaml_filename.casefold(),
        }
        if len(metadata_names) != 3:
            raise ValueError("data_merge metadata filenames must differ")
        return settings


__all__ = ["DatasetMergeSettings"]
