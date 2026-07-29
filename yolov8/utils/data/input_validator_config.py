"""Validated configuration for input validation."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from yolov8.utils.data.image_extensions import (
    get_configured_image_extensions,
    normalize_image_extensions,
)


_MISSING = object()
_PREFIX = "data_pipeline.input_validation."


def _read(config: Any, key: str) -> Any:
    if isinstance(config, Mapping):
        if key in config:
            return config[key]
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


def _required_value(config: Any, fallback: Any, key: str) -> Any:
    value = _read(config, key)
    if value is not _MISSING and value is not None:
        return value
    value = _read(fallback, key)
    if value is _MISSING or value is None:
        raise KeyError(f"Missing required configuration: {key}")
    return value


def _boolean(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            number = float(value)
        except OverflowError as exc:
            raise ValueError(f"{name} must be a boolean") from exc
        if math.isfinite(number) and number in {0.0, 1.0}:
            return bool(number)
    text = str(value).strip().casefold()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean")


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if not math.isfinite(number) or not number.is_integer() or number <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(number)


def _non_empty_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _string_sequence(value: Any, name: str) -> tuple[str, ...]:
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be a sequence of strings")
    values: list[str] = []
    seen: set[str] = set()
    for item in value:
        normalized = _non_empty_string(item, name).casefold()
        if normalized not in seen:
            values.append(normalized)
            seen.add(normalized)
    if not values:
        raise ValueError(f"{name} must not be empty")
    return tuple(values)


def _extension_sequence(value: Any, name: str) -> tuple[str, ...]:
    extensions = normalize_image_extensions(value)
    if not extensions:
        raise ValueError(f"{name} must contain at least one extension")
    return extensions


def _channel_sequence(value: Any, name: str) -> tuple[int, ...]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be a sequence of positive integers")
    channels = tuple(dict.fromkeys(_positive_integer(item, name) for item in value))
    if not channels:
        raise ValueError(f"{name} must not be empty")
    return channels


@dataclass(frozen=True, slots=True)
class InputValidatorSettings:
    max_image_file_size_bytes: int
    max_video_file_size_bytes: int
    max_model_file_size_bytes: int
    max_image_dimension: int
    max_filename_length: int
    max_sanitize_depth: int
    mime_probe_bytes: int
    allowed_image_extensions: tuple[str, ...]
    allowed_video_extensions: tuple[str, ...]
    allowed_model_extensions: tuple[str, ...]
    allowed_image_mime_prefixes: tuple[str, ...]
    allowed_image_channels: tuple[int, ...]
    label_extension: str
    sanitized_filename_fallback: str
    sanitized_filename_replacement: str
    recursive_dataset_scan: bool
    require_non_empty_dataset: bool
    mime_detection_enabled: bool

    @classmethod
    def from_config(cls, config: Any = None) -> "InputValidatorSettings":
        from yolov8.utils.config import get_config_manager

        fallback = get_config_manager()
        source = fallback if config is None else config

        def value(name: str) -> Any:
            return _required_value(source, fallback, _PREFIX + name)

        image_extensions = get_configured_image_extensions(config)
        if not image_extensions:
            raise ValueError("data_pipeline.image.extensions must not be empty")

        label_extension = _extension_sequence(
            [value("label_extension")],
            _PREFIX + "label_extension",
        )[0]
        filename_fallback = _non_empty_string(
            value("sanitized_filename_fallback"),
            _PREFIX + "sanitized_filename_fallback",
        )
        filename_replacement = _non_empty_string(
            value("sanitized_filename_replacement"),
            _PREFIX + "sanitized_filename_replacement",
        )
        if any(char in filename_fallback for char in '/\\\x00\r\n'):
            raise ValueError(f"{_PREFIX}sanitized_filename_fallback contains unsafe characters")
        if any(char in filename_replacement for char in '/\\\x00\r\n'):
            raise ValueError(f"{_PREFIX}sanitized_filename_replacement contains unsafe characters")

        return cls(
            max_image_file_size_bytes=_positive_integer(
                value("max_image_file_size_bytes"),
                _PREFIX + "max_image_file_size_bytes",
            ),
            max_video_file_size_bytes=_positive_integer(
                value("max_video_file_size_bytes"),
                _PREFIX + "max_video_file_size_bytes",
            ),
            max_model_file_size_bytes=_positive_integer(
                value("max_model_file_size_bytes"),
                _PREFIX + "max_model_file_size_bytes",
            ),
            max_image_dimension=_positive_integer(
                value("max_image_dimension"),
                _PREFIX + "max_image_dimension",
            ),
            max_filename_length=_positive_integer(
                value("max_filename_length"),
                _PREFIX + "max_filename_length",
            ),
            max_sanitize_depth=_positive_integer(
                value("max_sanitize_depth"),
                _PREFIX + "max_sanitize_depth",
            ),
            mime_probe_bytes=_positive_integer(
                value("mime_probe_bytes"),
                _PREFIX + "mime_probe_bytes",
            ),
            allowed_image_extensions=tuple(image_extensions),
            allowed_video_extensions=_extension_sequence(
                value("allowed_video_extensions"),
                _PREFIX + "allowed_video_extensions",
            ),
            allowed_model_extensions=_extension_sequence(
                value("allowed_model_extensions"),
                _PREFIX + "allowed_model_extensions",
            ),
            allowed_image_mime_prefixes=_string_sequence(
                value("allowed_image_mime_prefixes"),
                _PREFIX + "allowed_image_mime_prefixes",
            ),
            allowed_image_channels=_channel_sequence(
                value("allowed_image_channels"),
                _PREFIX + "allowed_image_channels",
            ),
            label_extension=label_extension,
            sanitized_filename_fallback=filename_fallback,
            sanitized_filename_replacement=filename_replacement,
            recursive_dataset_scan=_boolean(
                value("recursive_dataset_scan"),
                _PREFIX + "recursive_dataset_scan",
            ),
            require_non_empty_dataset=_boolean(
                value("require_non_empty_dataset"),
                _PREFIX + "require_non_empty_dataset",
            ),
            mime_detection_enabled=_boolean(
                value("mime_detection_enabled"),
                _PREFIX + "mime_detection_enabled",
            ),
        )


__all__ = ["InputValidatorSettings"]
