"""Recoverable publication for a fully staged directory tree."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator
from uuid import uuid4

from yolov8.utils.common.filesystem_retry import (
    FilesystemRetrySettings,
    retry_filesystem_access_error,
)


class DirectoryPublishRollbackError(RuntimeError):
    """Raised when a prior directory cannot be restored after publication fails."""

    def __init__(self, backup_path: Path, cause: BaseException) -> None:
        self.backup_path = backup_path
        super().__init__(
            "Directory publication failed and rollback could not complete; "
            f"backup preserved at {backup_path}: {cause}"
        )


class AtomicDirectoryPublisher:
    """Build beside a destination, then replace it with rollback protection."""

    def __init__(
        self,
        retry_settings: FilesystemRetrySettings,
        *,
        logger: logging.Logger | None = None,
    ) -> None:
        self._retry_settings = retry_settings
        self._logger = logger or logging.getLogger(__name__)

    def _replace(self, source: Path, destination: Path) -> None:
        retry_filesystem_access_error(
            lambda: os.replace(source, destination),
            self._retry_settings,
        )

    @staticmethod
    def _destination(path: Path) -> Path:
        candidate = path.expanduser()
        if candidate.is_symlink():
            raise ValueError(f"Directory destination cannot be a symlink: {path}")
        destination = candidate.resolve(strict=False)
        if destination.parent == destination:
            raise ValueError("Filesystem roots cannot be directory destinations")
        if destination.exists() and not destination.is_dir():
            raise NotADirectoryError(
                f"Directory destination is not a directory: {destination}"
            )
        return destination

    def publish(self, staging: Path, destination: Path) -> Path:
        """Install one completed staging directory or restore the prior tree."""

        source_candidate = staging.expanduser()
        if source_candidate.is_symlink():
            raise ValueError(f"Staging directory cannot be a symlink: {staging}")
        source = source_candidate.resolve(strict=True)
        target = self._destination(destination)
        if not source.is_dir():
            raise NotADirectoryError(f"Staging path is not a directory: {source}")
        if source == target:
            raise ValueError("Staging and destination must be different directories")
        if source.parent != target.parent:
            raise ValueError("Staging and destination must share one parent directory")

        backup = target.parent / f".{target.name}.backup_{uuid4().hex}"
        moved_existing = False
        try:
            if target.exists():
                self._replace(target, backup)
                moved_existing = True
            self._replace(source, target)
        except Exception as publish_error:
            if moved_existing and backup.exists():
                try:
                    self._replace(backup, target)
                except Exception as rollback_error:
                    raise DirectoryPublishRollbackError(
                        backup,
                        rollback_error,
                    ) from publish_error
            raise

        if moved_existing and backup.exists():
            try:
                shutil.rmtree(backup)
            except OSError:
                self._logger.warning(
                    "Published directory but could not remove backup: %s",
                    backup,
                    exc_info=True,
                )
        return target

    @contextmanager
    def stage(self, destination: Path) -> Iterator[Path]:
        """Yield an empty sibling staging directory and publish it on success."""

        target = self._destination(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(
            tempfile.mkdtemp(
                prefix=f".{target.name}.staging_",
                dir=str(target.parent),
            )
        )
        try:
            yield staging
            self.publish(staging, target)
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)


__all__ = [
    "AtomicDirectoryPublisher",
    "DirectoryPublishRollbackError",
]
