"""Configuration contract for field upgrade assistant reports."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from yolov8.utils.common.filesystem_retry import (
    FilesystemRetrySettings,
    load_filesystem_retry_settings,
)


@dataclass(frozen=True, slots=True)
class FieldUpgradeSettings:
    report_dir: Path
    retry: FilesystemRetrySettings

    @classmethod
    def from_config(
        cls,
        project_root: str | Path,
        config: Any | None = None,
    ) -> "FieldUpgradeSettings":
        root = Path(project_root).expanduser().resolve()
        if config is None:
            from yolov8.utils.common.env_config import get_config_manager

            config = get_config_manager()
        value = config.get("deployment.upgrade_assistant.report_dir", None)
        text = str(value or "").strip()
        if not text:
            raise KeyError(
                "missing required config: deployment.upgrade_assistant.report_dir"
            )
        report_dir = Path(text).expanduser()
        if not report_dir.is_absolute():
            report_dir = root / report_dir
        return cls(
            report_dir=report_dir.resolve(),
            retry=load_filesystem_retry_settings(config),
        )


__all__ = ["FieldUpgradeSettings"]
