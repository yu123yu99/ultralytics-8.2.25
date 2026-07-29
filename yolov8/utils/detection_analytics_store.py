"""Atomic persistence for bounded detection history."""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from yolov8.utils.common.filesystem_retry import (
    FilesystemRetrySettings,
    load_filesystem_retry_settings,
    retry_filesystem_access_error,
)


def write_json_atomic(
    path: Path,
    payload: dict[str, Any],
    logger: logging.Logger,
    error_label: str,
    filesystem_retry_settings: FilesystemRetrySettings | None = None,
) -> bool:
    temp_path: Path | None = None
    retry_settings = (
        filesystem_retry_settings
        if filesystem_retry_settings is not None
        else load_filesystem_retry_settings()
    )
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
        temp_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        retry_filesystem_access_error(
            lambda: temp_path.replace(path),
            retry_settings,
        )
        return True
    except (OSError, TypeError, ValueError) as exc:
        logger.warning("%s失败: %s", error_label, exc)
        return False
    finally:
        if temp_path is not None and temp_path.exists():
            try:
                retry_filesystem_access_error(
                    lambda: temp_path.unlink(missing_ok=True),
                    retry_settings,
                )
            except OSError:
                logger.warning(
                    "清理临时 JSON 文件失败: %s",
                    temp_path,
                    exc_info=True,
                )


class DetectionHistoryStore:
    """Load and atomically replace one JSON detection history file."""

    def __init__(
        self,
        path: Path,
        max_records: int,
        logger: logging.Logger,
        filesystem_retry_settings: FilesystemRetrySettings | None = None,
    ) -> None:
        self.path = path
        self.max_records = max_records
        self.logger = logger
        self._filesystem_retry_settings = (
            filesystem_retry_settings
            if filesystem_retry_settings is not None
            else load_filesystem_retry_settings()
        )

    def load(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8-sig"))
            records = payload.get("detections", []) if isinstance(payload, dict) else payload
            if not isinstance(records, list):
                raise ValueError("detections 必须为列表")
            valid = [dict(record) for record in records if isinstance(record, dict)]
            discarded = len(records) - len(valid)
            if discarded:
                self.logger.warning("检测历史忽略了 %d 条非对象记录", discarded)
            return valid[-self.max_records :]
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            self.logger.warning("加载检测历史失败: %s", exc)
            return []

    def save(self, records: list[dict[str, Any]]) -> bool:
        payload = {
            "schema_version": 1,
            "detections": records[-self.max_records :],
            "last_updated": datetime.now(timezone.utc).isoformat(),
        }
        return write_json_atomic(
            self.path,
            payload,
            self.logger,
            "保存检测历史",
            self._filesystem_retry_settings,
        )


__all__ = ["DetectionHistoryStore", "write_json_atomic"]
