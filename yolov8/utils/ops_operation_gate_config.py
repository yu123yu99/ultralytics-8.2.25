"""Configuration contract for operation-gate persistence."""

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
class OperationGateSettings:
    report_dir: Path
    staging_dir_name: str
    lock_filename: str
    lock_timeout_ms: int
    lock_poll_ms: int
    max_records: int
    retry: FilesystemRetrySettings

    @classmethod
    def from_config(
        cls,
        project_root: str | Path,
        config: Any | None = None,
    ) -> "OperationGateSettings":
        root = Path(project_root).expanduser().resolve()
        if config is None:
            from yolov8.utils.common.env_config import get_config_manager

            config = get_config_manager()
        prefix = "ops.operation_gate"

        def required(name: str) -> Any:
            value = config.get(f"{prefix}.{name}", None)
            if value in (None, ""):
                raise KeyError(f"missing required config: {prefix}.{name}")
            return value

        lock_timeout_ms = int(required("lock_timeout_ms"))
        lock_poll_ms = int(required("lock_poll_ms"))
        max_records = int(required("max_records"))
        if lock_timeout_ms <= 0 or lock_poll_ms <= 0:
            raise ValueError("operation gate lock timings must be positive")
        if max_records <= 0:
            raise ValueError("operation gate max_records must be positive")
        return cls(
            report_dir=_resolve_path(
                root,
                required("report_dir"),
                f"{prefix}.report_dir",
            ),
            staging_dir_name=_simple_name(
                required("staging_dir_name"),
                f"{prefix}.staging_dir_name",
            ),
            lock_filename=_simple_name(
                required("lock_filename"),
                f"{prefix}.lock_filename",
            ),
            lock_timeout_ms=lock_timeout_ms,
            lock_poll_ms=lock_poll_ms,
            max_records=max_records,
            retry=load_filesystem_retry_settings(config),
        )


__all__ = ["OperationGateSettings"]
