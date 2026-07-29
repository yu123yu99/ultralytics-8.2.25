"""Atomic publication for a small bundle of files and directories."""

from __future__ import annotations

import logging
import os
import shutil
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from yolov8.utils.common.filesystem_retry import (
    FilesystemRetrySettings,
    retry_filesystem_access_error,
)


@dataclass(frozen=True, slots=True)
class ArtifactBundleItem:
    """Publish ``staged`` to ``destination``; ``None`` removes destination."""

    staged: Path | None
    destination: Path


class ArtifactBundleRollbackError(RuntimeError):
    """Raised when publication fails and a backup cannot be restored."""

    def __init__(self, recovery_paths: Iterable[Path]) -> None:
        self.recovery_paths = tuple(Path(path) for path in recovery_paths)
        paths = ", ".join(str(path) for path in self.recovery_paths)
        super().__init__(f"artifact bundle rollback failed; backups preserved at: {paths}")


def _remove_path(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


class ArtifactBundleTransaction:
    """Publish related paths together while preserving prior destinations."""

    def __init__(
        self,
        retry_settings: FilesystemRetrySettings,
        *,
        logger: logging.Logger | None = None,
    ) -> None:
        self._retry_settings = retry_settings
        self._logger = logger or logging.getLogger(__name__)

    def _retry(self, operation):
        return retry_filesystem_access_error(operation, self._retry_settings)

    def commit(
        self,
        artifacts: Iterable[ArtifactBundleItem],
        *,
        validate: Callable[[], None] | None = None,
    ) -> None:
        items = [
            ArtifactBundleItem(
                Path(item.staged) if item.staged is not None else None,
                Path(item.destination),
            )
            for item in artifacts
        ]
        if not items:
            raise ValueError("artifact bundle transaction requires at least one item")

        destination_keys = [
            str(item.destination.resolve()).casefold() for item in items
        ]
        if len(destination_keys) != len(set(destination_keys)):
            raise ValueError("artifact bundle destinations must be unique")
        for item in items:
            if item.staged is None:
                continue
            if not item.staged.exists() and not item.staged.is_symlink():
                raise FileNotFoundError(f"staged artifact is missing: {item.staged}")
            if item.staged.resolve() == item.destination.resolve():
                raise ValueError("staged artifact must differ from its destination")

        backups: dict[Path, Path] = {}
        committed: list[Path] = []
        try:
            for item in items:
                destination = item.destination
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists() or destination.is_symlink():
                    backup = destination.with_name(
                        f".{destination.name}.bundle-backup-{uuid4().hex}"
                    )
                    self._retry(
                        lambda source=destination, target=backup: os.replace(
                            source, target
                        )
                    )
                    backups[destination] = backup

            for item in items:
                if item.staged is None:
                    continue
                self._retry(
                    lambda source=item.staged, target=item.destination: os.replace(
                        source, target
                    )
                )
                committed.append(item.destination)

            if validate is not None:
                validate()
        except Exception as commit_error:
            rollback_errors: list[OSError] = []
            for destination in reversed(committed):
                try:
                    if destination.exists() or destination.is_symlink():
                        self._retry(
                            lambda destination=destination: _remove_path(destination)
                        )
                except OSError as rollback_error:
                    rollback_errors.append(rollback_error)
                    self._logger.exception(
                        "Failed to remove newly published artifact %s",
                        destination,
                    )
            for destination, backup in backups.items():
                try:
                    if backup.exists() or backup.is_symlink():
                        self._retry(
                            lambda source=backup, target=destination: os.replace(
                                source, target
                            )
                        )
                except OSError as rollback_error:
                    rollback_errors.append(rollback_error)
                    self._logger.exception(
                        "Failed to restore artifact bundle destination %s",
                        destination,
                    )
            if rollback_errors:
                recovery_paths = [
                    path
                    for path in backups.values()
                    if path.exists() or path.is_symlink()
                ]
                raise ArtifactBundleRollbackError(recovery_paths) from commit_error
            raise

        for backup in backups.values():
            if backup.exists() or backup.is_symlink():
                try:
                    self._retry(lambda backup=backup: _remove_path(backup))
                except OSError:
                    self._logger.warning(
                        "Failed to remove artifact bundle backup %s",
                        backup,
                        exc_info=True,
                    )


__all__ = [
    "ArtifactBundleItem",
    "ArtifactBundleRollbackError",
    "ArtifactBundleTransaction",
]
