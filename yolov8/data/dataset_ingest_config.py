"""Validated policy for VOC and COCO annotation ingestion."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

from yolov8.utils.common.filesystem_retry import FilesystemRetrySettings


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
    return getter(key, _MISSING) if callable(getter) else _MISSING


def _read(config: Any, defaults: Any, name: str) -> Any:
    key = f"data.ingest.{name}"
    value = _lookup(config, key) if config is not None else _MISSING
    if value is _MISSING:
        value = _lookup(defaults, key)
    if value is _MISSING:
        raise ValueError(f"Missing required configuration: {key}")
    return value


def _integer(value: Any, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"data.ingest.{name} must be an integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"data.ingest.{name} must be an integer") from exc
    if isinstance(value, float) and (
        not math.isfinite(value) or not value.is_integer()
    ):
        raise ValueError(f"data.ingest.{name} must be an integer")
    if not minimum <= parsed <= maximum:
        raise ValueError(
            f"data.ingest.{name} must be between {minimum} and {maximum}"
        )
    return parsed


def _number(value: Any, name: str, minimum: float, maximum: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"data.ingest.{name} must be a number")
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"data.ingest.{name} must be a number") from exc
    if not math.isfinite(parsed) or not minimum <= parsed <= maximum:
        raise ValueError(
            f"data.ingest.{name} must be between {minimum} and {maximum}"
        )
    return parsed


def _boolean(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off"}:
            return False
    raise ValueError(f"data.ingest.{name} must be a boolean")


def _filename(value: Any, name: str) -> str:
    parsed = str(value or "").strip()
    if not parsed:
        raise ValueError(f"data.ingest.{name} cannot be empty")
    if any(separator in parsed for separator in ("/", "\\")):
        raise ValueError(f"data.ingest.{name} must be a filename, not a path")
    return parsed


@dataclass(frozen=True)
class DatasetIngestSettings:
    recursive: bool
    overwrite: bool
    create_empty_labels: bool
    include_crowd: bool
    classes_filename: str
    report_filename: str
    coordinate_precision: int
    max_json_bytes: int
    max_source_files: int
    max_error_records: int
    transaction_retry_attempts: int
    transaction_retry_delay_seconds: float
    ui_width: int
    ui_height: int
    ui_min_width: int
    ui_min_height: int
    ui_close_wait_ms: int

    @property
    def filesystem_retry_policy(self) -> FilesystemRetrySettings:
        return FilesystemRetrySettings(
            attempts=self.transaction_retry_attempts,
            delay_seconds=self.transaction_retry_delay_seconds,
        )

    @classmethod
    def from_config(cls, config: Any = None) -> "DatasetIngestSettings":
        from yolov8.utils.common.env_config import get_config_manager

        defaults = get_config_manager()
        settings = cls(
            recursive=_boolean(_read(config, defaults, "recursive"), "recursive"),
            overwrite=_boolean(_read(config, defaults, "overwrite"), "overwrite"),
            create_empty_labels=_boolean(
                _read(config, defaults, "create_empty_labels"),
                "create_empty_labels",
            ),
            include_crowd=_boolean(
                _read(config, defaults, "include_crowd"), "include_crowd"
            ),
            classes_filename=_filename(
                _read(config, defaults, "classes_filename"), "classes_filename"
            ),
            report_filename=_filename(
                _read(config, defaults, "report_filename"), "report_filename"
            ),
            coordinate_precision=_integer(
                _read(config, defaults, "coordinate_precision"),
                "coordinate_precision",
                1,
                12,
            ),
            max_json_bytes=_integer(
                _read(config, defaults, "max_json_bytes"),
                "max_json_bytes",
                1,
                9_223_372_036_854_775_807,
            ),
            max_source_files=_integer(
                _read(config, defaults, "max_source_files"),
                "max_source_files",
                1,
                10_000_000,
            ),
            max_error_records=_integer(
                _read(config, defaults, "max_error_records"),
                "max_error_records",
                1,
                1_000_000,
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
            ui_width=_integer(
                _read(config, defaults, "ui.width"), "ui.width", 560, 4096
            ),
            ui_height=_integer(
                _read(config, defaults, "ui.height"), "ui.height", 420, 2160
            ),
            ui_min_width=_integer(
                _read(config, defaults, "ui.min_width"), "ui.min_width", 520, 4096
            ),
            ui_min_height=_integer(
                _read(config, defaults, "ui.min_height"), "ui.min_height", 380, 2160
            ),
            ui_close_wait_ms=_integer(
                _read(config, defaults, "ui.close_wait_ms"),
                "ui.close_wait_ms",
                100,
                60_000,
            ),
        )
        if settings.classes_filename == settings.report_filename:
            raise ValueError("Class and report filenames must be different")
        if settings.ui_min_width > settings.ui_width:
            raise ValueError("data.ingest.ui.min_width cannot exceed ui.width")
        if settings.ui_min_height > settings.ui_height:
            raise ValueError("data.ingest.ui.min_height cannot exceed ui.height")
        return settings


__all__ = ["DatasetIngestSettings"]
