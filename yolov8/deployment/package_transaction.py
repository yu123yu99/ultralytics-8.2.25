"""Transactional directory replacement for deployment package builds."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import shutil
import tempfile
from typing import Callable, TypeVar

from yolov8.utils.common.filesystem_retry import (
    FilesystemRetrySettings,
    retry_filesystem_access_error,
)


_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class PackageTransactionSettings:
    filesystem_retry_attempts: int
    filesystem_retry_delay_seconds: float

    def __post_init__(self) -> None:
        if (
            isinstance(self.filesystem_retry_attempts, bool)
            or not isinstance(self.filesystem_retry_attempts, int)
            or self.filesystem_retry_attempts < 1
        ):
            raise ValueError("filesystem_retry_attempts must be positive")
        if (
            isinstance(self.filesystem_retry_delay_seconds, bool)
            or not isinstance(self.filesystem_retry_delay_seconds, (int, float))
            or not math.isfinite(float(self.filesystem_retry_delay_seconds))
            or self.filesystem_retry_delay_seconds < 0
        ):
            raise ValueError(
                "filesystem_retry_delay_seconds must be a finite non-negative number"
            )


class DeploymentPackageTransaction:
    """Build beside the target and replace it only after successful validation."""

    def __init__(
        self,
        target_path: str | Path,
        settings: PackageTransactionSettings,
    ) -> None:
        self.target_path = Path(target_path).expanduser()
        if not self.target_path.name or self.target_path.name in {".", ".."}:
            raise ValueError("target_path must identify a non-root package entry")
        self.settings = settings
        self.target_path.parent.mkdir(parents=True, exist_ok=True)
        self._filesystem_retry_settings = FilesystemRetrySettings(
            attempts=settings.filesystem_retry_attempts,
            delay_seconds=settings.filesystem_retry_delay_seconds,
        )
        self.staging_path = Path(
            tempfile.mkdtemp(
                prefix=f".{self.target_path.name}.staging-",
                dir=str(self.target_path.parent),
            )
        )
        self._committed = False

    def __enter__(self) -> Path:
        return self.staging_path

    def _with_filesystem_retry(self, operation: Callable[[], _T]) -> _T:
        return retry_filesystem_access_error(
            operation,
            self._filesystem_retry_settings,
        )

    def _remove_path(self, path: Path) -> None:
        def remove() -> None:
            if not path.exists() and not path.is_symlink():
                return
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink()

        self._with_filesystem_retry(remove)

    def commit(
        self,
        readiness_check: Callable[[Path], None] | None = None,
    ) -> Path:
        if self._committed:
            if not self.target_path.exists() and not self.target_path.is_symlink():
                raise RuntimeError("Committed deployment package no longer exists")
            return self.target_path

        backup_path: Path | None = None
        staging_moved = False
        target_exists = self._with_filesystem_retry(
            lambda: self.target_path.exists() or self.target_path.is_symlink()
        )
        if target_exists:
            backup_path = Path(
                tempfile.mkdtemp(
                    prefix=f".{self.target_path.name}.backup-",
                    dir=str(self.target_path.parent),
                )
            )
            backup_path.rmdir()
            self._with_filesystem_retry(
                lambda: self.target_path.replace(backup_path)
            )

        try:
            self._with_filesystem_retry(
                lambda: self.staging_path.replace(self.target_path)
            )
            staging_moved = True
            if readiness_check is not None:
                self._with_filesystem_retry(
                    lambda: readiness_check(self.target_path)
                )
        except Exception as original_error:
            rollback_errors: list[str] = []
            if staging_moved:
                try:
                    self._remove_path(self.target_path)
                except Exception as exc:
                    rollback_errors.append(f"remove replacement: {exc}")
            if backup_path is not None and backup_path.exists():
                try:
                    self._with_filesystem_retry(
                        lambda: backup_path.replace(self.target_path)
                    )
                except Exception as exc:
                    rollback_errors.append(f"restore backup: {exc}")
            if rollback_errors:
                raise RuntimeError(
                    "Deployment package commit failed and rollback was incomplete: "
                    + "; ".join(rollback_errors)
                ) from original_error
            raise

        self._committed = True
        if backup_path is not None:
            if backup_path.is_dir() and not backup_path.is_symlink():
                shutil.rmtree(backup_path, ignore_errors=True)
            else:
                backup_path.unlink(missing_ok=True)
        return self.target_path

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        try:
            self._remove_path(self.staging_path)
        except Exception:
            pass


__all__ = [
    "DeploymentPackageTransaction",
    "PackageTransactionSettings",
]
