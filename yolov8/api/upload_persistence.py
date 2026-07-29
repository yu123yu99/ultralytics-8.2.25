"""Shared atomic publication and cleanup helpers for API uploads."""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path

from yolov8.utils.common.filesystem_retry import (
    FilesystemRetrySettings,
    retry_filesystem_access_error,
)


def create_temporary_upload(
    *,
    prefix: str,
    suffix: str,
    retry_settings: FilesystemRetrySettings,
    directory: Path | None = None,
) -> Path:
    """Create and close a unique upload staging file."""

    if directory is not None:
        retry_filesystem_access_error(
            lambda: directory.mkdir(parents=True, exist_ok=True),
            retry_settings,
        )
    descriptor, temporary_name = retry_filesystem_access_error(
        lambda: tempfile.mkstemp(
            prefix=prefix,
            suffix=suffix,
            dir=None if directory is None else str(directory),
        ),
        retry_settings,
    )
    try:
        os.close(descriptor)
    except Exception:
        try:
            retry_filesystem_access_error(
                lambda: Path(temporary_name).unlink(missing_ok=True),
                retry_settings,
            )
        except OSError:
            pass
        raise
    return Path(temporary_name)


def publish_temporary_upload(
    temporary_path: Path,
    destination: Path,
    retry_settings: FilesystemRetrySettings,
) -> None:
    """Atomically publish a staged upload with transient-access retries."""

    retry_filesystem_access_error(
        lambda: os.replace(temporary_path, destination),
        retry_settings,
    )


def remove_temporary_upload(
    temporary_path: Path | None,
    retry_settings: FilesystemRetrySettings,
    logger: logging.Logger,
    *,
    label: str,
) -> bool:
    """Best-effort removal that never masks the request's primary outcome."""

    if temporary_path is None:
        return True
    try:
        retry_filesystem_access_error(
            lambda: temporary_path.unlink(missing_ok=True),
            retry_settings,
        )
        return True
    except OSError:
        logger.warning(
            "Failed to remove %s temporary upload %s",
            label,
            temporary_path,
            exc_info=True,
        )
        return False


__all__ = [
    "create_temporary_upload",
    "publish_temporary_upload",
    "remove_temporary_upload",
]
