"""Recoverable transaction for publishing a small set of staged files."""

from __future__ import annotations

import logging
import os
import shutil
from collections.abc import Iterable
from pathlib import Path
from uuid import uuid4

from yolov8.utils.common.filesystem_retry import (
    FilesystemRetrySettings,
    retry_filesystem_access_error,
)


class ArtifactRollbackError(RuntimeError):
    """Raised when publication fails and at least one backup cannot be restored."""

    def __init__(self, recovery_paths: Iterable[Path]) -> None:
        self.recovery_paths = tuple(Path(path) for path in recovery_paths)
        paths = ", ".join(str(path) for path in self.recovery_paths)
        super().__init__(f"artifact rollback failed; backups preserved at: {paths}")


class StagedArtifactTransaction:
    """Publish staged files together while preserving overwritten destinations."""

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

    def _replace(self, source: Path, destination: Path) -> None:
        self._retry(lambda: os.replace(source, destination))

    def _unlink(self, path: Path) -> None:
        self._retry(lambda: path.unlink(missing_ok=True))

    def commit(self, artifacts: Iterable[tuple[Path, Path]]) -> None:
        """Commit ``(staged, destination)`` pairs or restore their prior state."""

        pairs = [(Path(staged), Path(destination)) for staged, destination in artifacts]
        if not pairs:
            raise ValueError("artifact transaction requires at least one file")
        destination_keys = [str(path.resolve()).casefold() for _, path in pairs]
        if len(set(destination_keys)) != len(destination_keys):
            raise ValueError("artifact transaction destinations must be unique")
        for staged, destination in pairs:
            if not staged.is_file():
                raise FileNotFoundError(f"staged artifact is missing: {staged}")
            if staged.resolve() == destination.resolve():
                raise ValueError("staged artifact must differ from its destination")

        backups: dict[Path, Path] = {}
        committed: list[Path] = []
        rollback_failed = False
        try:
            for _, destination in pairs:
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    backup = destination.with_name(
                        f".{destination.name}.backup_{uuid4().hex}"
                    )
                    self._retry(lambda source=destination, target=backup: shutil.copy2(source, target))
                    backups[destination] = backup

            for staged, destination in pairs:
                self._replace(staged, destination)
                committed.append(destination)
        except Exception as commit_error:
            rollback_errors: list[OSError] = []
            for destination in reversed(committed):
                backup = backups.get(destination)
                try:
                    if backup is not None and backup.exists():
                        self._replace(backup, destination)
                    else:
                        self._unlink(destination)
                except OSError as rollback_error:
                    rollback_errors.append(rollback_error)
                    self._logger.exception(
                        "Failed to roll back artifact destination %s",
                        destination,
                    )
            if rollback_errors:
                rollback_failed = True
                recovery_paths = [path for path in backups.values() if path.exists()]
                raise ArtifactRollbackError(recovery_paths) from commit_error
            raise
        finally:
            for staged, _ in pairs:
                if staged.exists():
                    try:
                        self._unlink(staged)
                    except OSError:
                        self._logger.warning(
                            "Failed to remove staged artifact %s",
                            staged,
                            exc_info=True,
                        )
            if not rollback_failed:
                for backup in backups.values():
                    if backup.exists():
                        try:
                            self._unlink(backup)
                        except OSError:
                            self._logger.warning(
                                "Failed to remove artifact backup %s",
                                backup,
                                exc_info=True,
                            )


__all__ = ["ArtifactRollbackError", "StagedArtifactTransaction"]
