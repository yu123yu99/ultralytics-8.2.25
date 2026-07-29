"""Validated settings for dataset duplicate detection and quarantine."""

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
    key = f"data.deduplicate.{name}"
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
    raise ValueError(f"data.deduplicate.{name} must be a boolean")


def _integer(value: Any, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or (
        isinstance(value, float) and not value.is_integer()
    ):
        raise ValueError(f"data.deduplicate.{name} must be an integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"data.deduplicate.{name} must be an integer") from exc
    if not minimum <= parsed <= maximum:
        raise ValueError(
            f"data.deduplicate.{name} must be between {minimum} and {maximum}"
        )
    return parsed


def _number(value: Any, name: str, minimum: float, maximum: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"data.deduplicate.{name} must be numeric") from exc
    if not math.isfinite(parsed) or not minimum <= parsed <= maximum:
        raise ValueError(
            f"data.deduplicate.{name} must be between {minimum} and {maximum}"
        )
    return parsed


def _filename(value: Any, name: str) -> str:
    return validate_configured_filename(value, f"data.deduplicate.{name}")


def _extension(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError(
            "data.deduplicate.label_extension must be a file extension"
        )
    parsed = value.strip().casefold()
    if not parsed.startswith(".") or any(
        separator in parsed for separator in ("/", "\\")
    ):
        raise ValueError(
            "data.deduplicate.label_extension must be a file extension"
        )
    return parsed


@dataclass(frozen=True)
class DatasetDedupSettings:
    phash_threshold: int
    cosine_threshold: float
    recursive: bool
    fail_on_unreadable: bool
    max_images: int
    max_candidate_pairs: int
    hash_size: int
    thumbnail_size: int
    progress_interval: int
    ui_phash_threshold_max: int
    label_extension: str
    quarantine_suffix: str
    quarantine_manifest_filename: str
    transaction_retry_attempts: int
    transaction_retry_delay_seconds: float

    @classmethod
    def from_config(cls, config: Any = None) -> "DatasetDedupSettings":
        from yolov8.utils.common.env_config import get_config_manager

        defaults = get_config_manager()
        settings = cls(
            phash_threshold=_integer(
                _read(config, defaults, "phash_threshold"),
                "phash_threshold",
                0,
                256,
            ),
            cosine_threshold=_number(
                _read(config, defaults, "cosine_threshold"),
                "cosine_threshold",
                0.0,
                1.0,
            ),
            recursive=_boolean(
                _read(config, defaults, "recursive"),
                "recursive",
            ),
            fail_on_unreadable=_boolean(
                _read(config, defaults, "fail_on_unreadable"),
                "fail_on_unreadable",
            ),
            max_images=_integer(
                _read(config, defaults, "max_images"),
                "max_images",
                1,
                10_000_000,
            ),
            max_candidate_pairs=_integer(
                _read(config, defaults, "max_candidate_pairs"),
                "max_candidate_pairs",
                1,
                1_000_000_000,
            ),
            hash_size=_integer(
                _read(config, defaults, "hash_size"),
                "hash_size",
                4,
                16,
            ),
            thumbnail_size=_integer(
                _read(config, defaults, "thumbnail_size"),
                "thumbnail_size",
                8,
                256,
            ),
            progress_interval=_integer(
                _read(config, defaults, "progress_interval"),
                "progress_interval",
                1,
                10_000_000,
            ),
            ui_phash_threshold_max=_integer(
                _read(config, defaults, "ui_phash_threshold_max"),
                "ui_phash_threshold_max",
                1,
                256,
            ),
            label_extension=_extension(
                _read(config, defaults, "label_extension")
            ),
            quarantine_suffix=_filename(
                _read(config, defaults, "quarantine_suffix"),
                "quarantine_suffix",
            ),
            quarantine_manifest_filename=_filename(
                _read(config, defaults, "quarantine_manifest_filename"),
                "quarantine_manifest_filename",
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
        hash_bits = settings.hash_size * settings.hash_size
        if settings.phash_threshold > hash_bits:
            raise ValueError("data.deduplicate.phash_threshold exceeds hash width")
        if settings.ui_phash_threshold_max > hash_bits:
            raise ValueError(
                "data.deduplicate.ui_phash_threshold_max exceeds hash width"
            )
        return settings


__all__ = ["DatasetDedupSettings"]
