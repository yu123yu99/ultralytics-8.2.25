"""Configuration contract for site backup and restore persistence."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from yolov8.utils.common.filesystem_retry import (
    FilesystemRetrySettings,
    load_filesystem_retry_settings,
)


def _simple_name(value: Any, field_name: str) -> str:
    name = str(value or "").strip()
    if (
        not name
        or name in {".", ".."}
        or Path(name).name != name
        or "/" in name
        or "\\" in name
    ):
        raise ValueError(f"{field_name} must be one simple name")
    return name


def _resolve_path(root: Path, value: Any, field_name: str) -> Path:
    text = str(value or "").strip()
    if not text:
        raise KeyError(f"missing required config: {field_name}")
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = root / path
    return path.resolve()


@dataclass(frozen=True, slots=True)
class SiteBackupSettings:
    backup_root: Path
    backup_staging_dir_name: str
    restore_staging_root: Path
    lock_filename: str
    lock_timeout_ms: int
    lock_poll_ms: int
    max_backup_records: int
    max_restore_records: int
    compression_level: int
    include_weights_default: bool
    retry: FilesystemRetrySettings

    @classmethod
    def from_config(
        cls,
        project_root: str | Path,
        config: Any | None = None,
    ) -> "SiteBackupSettings":
        root = Path(project_root).expanduser().resolve()
        if config is None:
            from yolov8.utils.common.env_config import get_config_manager

            config = get_config_manager()
        prefix = "deployment.site_backup"

        def required(name: str) -> Any:
            value = config.get(f"{prefix}.{name}", None)
            if value in (None, ""):
                raise KeyError(f"missing required config: {prefix}.{name}")
            return value

        lock_timeout_ms = int(required("lock_timeout_ms"))
        lock_poll_ms = int(required("lock_poll_ms"))
        max_backup_records = int(required("max_backup_records"))
        max_restore_records = int(required("max_restore_records"))
        compression_level = int(required("compression_level"))
        include_weights_default = required("include_weights_default")
        if lock_timeout_ms <= 0 or lock_poll_ms <= 0:
            raise ValueError("site backup lock timings must be positive")
        if max_backup_records <= 0 or max_restore_records <= 0:
            raise ValueError("site backup history limits must be positive")
        if not 0 <= compression_level <= 9:
            raise ValueError("site backup compression_level must be between 0 and 9")
        if not isinstance(include_weights_default, bool):
            raise ValueError("site backup include_weights_default must be a boolean")
        return cls(
            backup_root=_resolve_path(
                root, required("output_dir"), f"{prefix}.output_dir"
            ),
            backup_staging_dir_name=_simple_name(
                required("backup_staging_dir_name"),
                f"{prefix}.backup_staging_dir_name",
            ),
            restore_staging_root=_resolve_path(
                root,
                required("restore_staging_dir"),
                f"{prefix}.restore_staging_dir",
            ),
            lock_filename=_simple_name(
                required("lock_filename"), f"{prefix}.lock_filename"
            ),
            lock_timeout_ms=lock_timeout_ms,
            lock_poll_ms=lock_poll_ms,
            max_backup_records=max_backup_records,
            max_restore_records=max_restore_records,
            compression_level=compression_level,
            include_weights_default=include_weights_default,
            retry=load_filesystem_retry_settings(config),
        )


__all__ = ["SiteBackupSettings"]
