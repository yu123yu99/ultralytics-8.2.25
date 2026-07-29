"""Transactional artifact writer for annotation conversion."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from yolov8.utils.common.filesystem_retry import (
    FilesystemRetrySettings,
    retry_filesystem_access_error,
)


class IngestCommitCancelled(RuntimeError):
    """Raised when a staged ingest commit is explicitly cancelled."""


class IngestArtifactStore:
    """Commit generated labels and manifests as one recoverable operation."""

    def __init__(
        self,
        filesystem_retry_settings: FilesystemRetrySettings | None = None,
    ) -> None:
        if filesystem_retry_settings is None:
            from yolov8.data.dataset_ingest_config import DatasetIngestSettings

            filesystem_retry_settings = (
                DatasetIngestSettings.from_config().filesystem_retry_policy
            )
        self._filesystem_retry_settings = filesystem_retry_settings

    def _replace(self, source: Path, destination: Path) -> None:
        retry_filesystem_access_error(
            lambda: os.replace(source, destination),
            self._filesystem_retry_settings,
        )

    @staticmethod
    def _safe_relative_path(path: Path) -> Path:
        if path.drive or path.is_absolute() or not path.parts or any(
            part in {"", ".", ".."} for part in path.parts
        ):
            raise ValueError(f"不安全的输出相对路径: {path}")
        return path

    @staticmethod
    def _check_cancel(should_cancel: Callable[[], bool] | None) -> None:
        if should_cancel is not None and should_cancel():
            raise IngestCommitCancelled("Annotation ingest commit was cancelled")

    def commit(
        self,
        output_dir: Path,
        labels: dict[Path, str],
        classes_filename: str,
        classes_content: str,
        report_filename: str,
        report: dict[str, Any],
        *,
        overwrite: bool,
        should_cancel: Callable[[], bool] | None = None,
    ) -> tuple[Path, Path]:
        self._check_cancel(should_cancel)
        output_dir = output_dir.expanduser().resolve()
        classes_relative = self._safe_relative_path(Path(classes_filename))
        report_relative = self._safe_relative_path(Path(report_filename))
        reserved = {
            classes_relative.as_posix().casefold(),
            report_relative.as_posix().casefold(),
        }
        if len(reserved) != 2:
            raise ValueError("类别文件和转换报告文件名不能相同")
        normalized_labels: dict[Path, str] = {}
        seen: set[str] = set()
        for relative, content in labels.items():
            safe_relative = self._safe_relative_path(relative)
            key = safe_relative.as_posix().casefold()
            if key in reserved:
                raise ValueError(f"标签输出与保留元数据文件冲突: {safe_relative}")
            if key in seen:
                raise ValueError(f"标签输出路径大小写冲突: {safe_relative}")
            seen.add(key)
            normalized_labels[safe_relative] = content
        artifacts = dict(normalized_labels)
        artifacts[classes_relative] = classes_content
        artifacts[report_relative] = json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            default=str,
        ) + "\n"
        relative_paths = list(artifacts)
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(
            tempfile.mkdtemp(
                prefix=f".{output_dir.name}.ingest_",
                dir=str(output_dir.parent),
            )
        )
        backup = output_dir.parent / f".{output_dir.name}.backup_{uuid4().hex}"
        committed: list[Path] = []
        backed_up: list[tuple[Path, Path]] = []
        try:
            for relative, content in artifacts.items():
                self._check_cancel(should_cancel)
                staged_path = staging / relative
                staged_path.parent.mkdir(parents=True, exist_ok=True)
                staged_path.write_text(content, encoding="utf-8")

            self._check_cancel(should_cancel)
            conflicts = [
                output_dir / relative
                for relative in relative_paths
                if (output_dir / relative).exists()
            ]
            if conflicts and not overwrite:
                preview = ", ".join(str(path) for path in conflicts[:3])
                raise FileExistsError(f"输出文件已存在，未执行覆盖: {preview}")

            for relative in relative_paths:
                self._check_cancel(should_cancel)
                source = staging / relative
                destination = output_dir / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    backup_path = backup / relative
                    backup_path.parent.mkdir(parents=True, exist_ok=True)
                    self._replace(destination, backup_path)
                    backed_up.append((destination, backup_path))
                self._replace(source, destination)
                committed.append(destination)
            self._check_cancel(should_cancel)
            return output_dir / classes_relative, output_dir / report_relative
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


__all__ = ["IngestArtifactStore", "IngestCommitCancelled"]
