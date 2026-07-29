"""Validated settings for whole-directory dataset archives."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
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
    key = f"data.versioning.{name}"
    value = _lookup(config, key) if config is not None else _MISSING
    if value is _MISSING:
        value = _lookup(defaults, key)
    if value is _MISSING:
        raise ValueError(f"Missing required configuration: {key}")
    return value


def _integer(value: Any, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"data.versioning.{name} must be an integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"data.versioning.{name} must be an integer") from exc
    if isinstance(value, float) and (
        not math.isfinite(value) or not value.is_integer()
    ):
        raise ValueError(f"data.versioning.{name} must be an integer")
    if not minimum <= parsed <= maximum:
        raise ValueError(
            f"data.versioning.{name} must be between {minimum} and {maximum}"
        )
    return parsed


def _number(value: Any, name: str, minimum: float, maximum: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"data.versioning.{name} must be a number")
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"data.versioning.{name} must be a number") from exc
    if not math.isfinite(parsed) or not minimum <= parsed <= maximum:
        raise ValueError(
            f"data.versioning.{name} must be between {minimum} and {maximum}"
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
    raise ValueError(f"data.versioning.{name} must be a boolean")


def _text(value: Any, name: str) -> str:
    parsed = str(value or "").strip()
    if not parsed:
        raise ValueError(f"data.versioning.{name} cannot be empty")
    return parsed


def _path_component(value: Any, name: str) -> str:
    parsed = _text(value, name)
    if parsed in {".", ".."} or any(separator in parsed for separator in ("/", "\\")):
        raise ValueError(f"data.versioning.{name} must be one path component")
    return parsed


@dataclass(frozen=True)
class DatasetArchiveSettings:
    repo_dir: Path
    rollback_backup_dir: Path
    keep_rollback_backup: bool
    compression_level: int
    max_files: int
    max_uncompressed_bytes: int
    io_chunk_bytes: int
    repository_lock_timeout_ms: int
    repository_lock_poll_ms: int
    filesystem_retry_attempts: int
    filesystem_retry_delay_seconds: float
    timestamp_format: str
    created_at_format: str
    semantic_repository_subdir: str
    semantic_snapshot_subdir: str
    semantic_backup_subdir: str
    semantic_metadata_filename: str
    semantic_snapshot_metadata_filename: str
    semantic_classes_filename: str
    ui_width: int
    ui_height: int
    ui_min_width: int
    ui_min_height: int
    ui_close_wait_ms: int

    @property
    def filesystem_retry_policy(self) -> FilesystemRetrySettings:
        return FilesystemRetrySettings(
            attempts=self.filesystem_retry_attempts,
            delay_seconds=self.filesystem_retry_delay_seconds,
        )

    @classmethod
    def from_config(cls, config: Any = None) -> "DatasetArchiveSettings":
        from yolov8.utils.common.env_config import get_config_manager

        defaults = get_config_manager()
        settings = cls(
            repo_dir=Path(
                _text(_read(config, defaults, "repo_dir"), "repo_dir")
            ).expanduser(),
            rollback_backup_dir=Path(
                _text(
                    _read(config, defaults, "rollback_backup_dir"),
                    "rollback_backup_dir",
                )
            ).expanduser(),
            keep_rollback_backup=_boolean(
                _read(config, defaults, "keep_rollback_backup"),
                "keep_rollback_backup",
            ),
            compression_level=_integer(
                _read(config, defaults, "compression_level"),
                "compression_level",
                0,
                9,
            ),
            max_files=_integer(
                _read(config, defaults, "max_files"),
                "max_files",
                1,
                10_000_000,
            ),
            max_uncompressed_bytes=_integer(
                _read(config, defaults, "max_uncompressed_bytes"),
                "max_uncompressed_bytes",
                1,
                9_223_372_036_854_775_807,
            ),
            io_chunk_bytes=_integer(
                _read(config, defaults, "io_chunk_bytes"),
                "io_chunk_bytes",
                4096,
                134_217_728,
            ),
            repository_lock_timeout_ms=_integer(
                _read(config, defaults, "repository_lock_timeout_ms"),
                "repository_lock_timeout_ms",
                1,
                3_600_000,
            ),
            repository_lock_poll_ms=_integer(
                _read(config, defaults, "repository_lock_poll_ms"),
                "repository_lock_poll_ms",
                1,
                60_000,
            ),
            filesystem_retry_attempts=_integer(
                _read(config, defaults, "filesystem_retry_attempts"),
                "filesystem_retry_attempts",
                1,
                100,
            ),
            filesystem_retry_delay_seconds=_number(
                _read(config, defaults, "filesystem_retry_delay_seconds"),
                "filesystem_retry_delay_seconds",
                0.0,
                60.0,
            ),
            timestamp_format=_text(
                _read(config, defaults, "timestamp_format"), "timestamp_format"
            ),
            created_at_format=_text(
                _read(config, defaults, "created_at_format"), "created_at_format"
            ),
            semantic_repository_subdir=_path_component(
                _read(config, defaults, "semantic_repository_subdir"),
                "semantic_repository_subdir",
            ),
            semantic_snapshot_subdir=_path_component(
                _read(config, defaults, "semantic_snapshot_subdir"),
                "semantic_snapshot_subdir",
            ),
            semantic_backup_subdir=_path_component(
                _read(config, defaults, "semantic_backup_subdir"),
                "semantic_backup_subdir",
            ),
            semantic_metadata_filename=_path_component(
                _read(config, defaults, "semantic_metadata_filename"),
                "semantic_metadata_filename",
            ),
            semantic_snapshot_metadata_filename=_path_component(
                _read(config, defaults, "semantic_snapshot_metadata_filename"),
                "semantic_snapshot_metadata_filename",
            ),
            semantic_classes_filename=_path_component(
                _read(config, defaults, "semantic_classes_filename"),
                "semantic_classes_filename",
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
        if settings.ui_min_width > settings.ui_width:
            raise ValueError("data.versioning.ui.min_width cannot exceed ui.width")
        if settings.ui_min_height > settings.ui_height:
            raise ValueError("data.versioning.ui.min_height cannot exceed ui.height")
        reserved_names = {
            settings.semantic_metadata_filename.casefold(),
            settings.semantic_snapshot_metadata_filename.casefold(),
            settings.semantic_classes_filename.casefold(),
        }
        if len(reserved_names) != 3:
            raise ValueError("Semantic versioning filenames must be unique")
        if (
            settings.semantic_snapshot_subdir.casefold()
            == settings.semantic_backup_subdir.casefold()
        ):
            raise ValueError("Semantic snapshot and backup directories must be different")
        return settings


__all__ = ["DatasetArchiveSettings"]
