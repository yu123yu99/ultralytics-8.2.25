"""Transactional writer shared by legacy dataset conversion adapters."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from uuid import uuid4

from yolov8.utils.common.filesystem_retry import (
    FilesystemRetrySettings,
    retry_filesystem_access_error,
)


class ConversionArtifactStore:
    """Commit generated text and copied files as one recoverable operation."""

    def __init__(
        self,
        filesystem_retry_settings: FilesystemRetrySettings | None = None,
    ) -> None:
        if filesystem_retry_settings is None:
            from yolov8.data.legacy_conversion_config import LegacyConversionSettings

            filesystem_retry_settings = (
                LegacyConversionSettings.from_config().filesystem_retry_policy
            )
        self._filesystem_retry_settings = filesystem_retry_settings

    def _replace(self, source: Path, destination: Path) -> None:
        retry_filesystem_access_error(
            lambda: os.replace(source, destination),
            self._filesystem_retry_settings,
        )

    @staticmethod
    def _safe_relative(path: Path) -> Path:
        if path.is_absolute() or not path.parts or any(
            part in {"", ".", ".."} for part in path.parts
        ):
            raise ValueError(f"Unsafe conversion artifact path: {path}")
        return path

    @staticmethod
    def _same_content(left: Path, right: Path) -> bool:
        if not left.is_file() or not right.is_file():
            return False
        if left.stat().st_size != right.stat().st_size:
            return False
        with left.open("rb") as left_stream, right.open("rb") as right_stream:
            while True:
                left_chunk = left_stream.read(1024 * 1024)
                right_chunk = right_stream.read(1024 * 1024)
                if left_chunk != right_chunk:
                    return False
                if not left_chunk:
                    return True

    def commit(
        self,
        output_root: Path,
        text_artifacts: dict[Path, str],
        copied_artifacts: dict[Path, Path] | None = None,
        *,
        overwrite: bool,
    ) -> list[Path]:
        output_root = output_root.expanduser().resolve()
        copied_artifacts = copied_artifacts or {}
        all_relative = [
            *(self._safe_relative(path) for path in text_artifacts),
            *(self._safe_relative(path) for path in copied_artifacts),
        ]
        if not all_relative:
            raise ValueError("Conversion produced no artifacts")
        if len({path.as_posix().casefold() for path in all_relative}) != len(
            all_relative
        ):
            raise ValueError("Conversion artifacts contain colliding paths")

        output_root.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(
            tempfile.mkdtemp(
                prefix=f".{output_root.name}.convert_",
                dir=str(output_root.parent),
            )
        )
        backup = output_root.parent / f".{output_root.name}.backup_{uuid4().hex}"
        committed: list[Path] = []
        backed_up: list[tuple[Path, Path]] = []
        try:
            for relative, content in text_artifacts.items():
                staged = staging / self._safe_relative(relative)
                staged.parent.mkdir(parents=True, exist_ok=True)
                staged.write_text(content, encoding="utf-8")
            for relative, source in copied_artifacts.items():
                source = source.expanduser().resolve(strict=True)
                if not source.is_file():
                    raise FileNotFoundError(f"Image source is not a file: {source}")
                staged = staging / self._safe_relative(relative)
                staged.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, staged)

            conflicts = []
            for relative in all_relative:
                destination = output_root / relative
                staged = staging / relative
                if destination.exists() and not self._same_content(destination, staged):
                    conflicts.append(destination)
            if conflicts and not overwrite:
                preview = ", ".join(str(path) for path in conflicts[:3])
                raise FileExistsError(
                    f"Output artifacts already exist; overwrite is disabled: {preview}"
                )

            for relative in all_relative:
                source = staging / relative
                destination = output_root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    if self._same_content(destination, source):
                        continue
                    backup_path = backup / relative
                    backup_path.parent.mkdir(parents=True, exist_ok=True)
                    self._replace(destination, backup_path)
                    backed_up.append((destination, backup_path))
                self._replace(source, destination)
                committed.append(destination)
            return [output_root / relative for relative in all_relative]
        except Exception:
            for destination in reversed(committed):
                if destination.exists():
                    destination.unlink()
            for destination, backup_path in reversed(backed_up):
                if backup_path.exists():
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    self._replace(backup_path, destination)
            raise
        finally:
            shutil.rmtree(staging, ignore_errors=True)
            shutil.rmtree(backup, ignore_errors=True)


def atomic_write_text(
    path: Path,
    content: str,
    *,
    filesystem_retry_settings: FilesystemRetrySettings | None = None,
) -> Path:
    """Atomically replace one UTF-8 text file."""

    path = path.expanduser().resolve()
    if filesystem_retry_settings is None:
        from yolov8.data.legacy_conversion_config import LegacyConversionSettings

        filesystem_retry_settings = (
            LegacyConversionSettings.from_config().filesystem_retry_policy
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        retry_filesystem_access_error(
            lambda: os.replace(temporary, path),
            filesystem_retry_settings,
        )
    finally:
        temporary.unlink(missing_ok=True)
    return path


__all__ = ["ConversionArtifactStore", "atomic_write_text"]
