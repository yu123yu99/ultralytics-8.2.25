"""Integrity-checked storage and transactional restore for semantic versions."""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable
from uuid import uuid4

from yolov8.data.dataset_archive_config import DatasetArchiveSettings
from yolov8.data.dataset_version_contracts import DatasetVersionCancelled
from yolov8.utils.common.file import atomic_write
from yolov8.utils.common.filesystem_retry import (
    is_retryable_filesystem_access_error,
    retry_filesystem_access_error,
)
from yolov8.utils.common.hashing import create_hasher
from yolov8.utils.data.image_extensions import iter_image_files


@dataclass
class _SwapRecord:
    target: Path
    backup: Path
    had_original: bool
    installed_new: bool


class DatasetVersionStore:
    """Own snapshot persistence, verification, and recoverable directory swaps."""

    def __init__(
        self,
        versions_dir: Path,
        settings: DatasetArchiveSettings,
        logger: logging.Logger,
    ) -> None:
        self.versions_dir = versions_dir.expanduser().resolve()
        self.settings = settings
        self.logger = logger
        self.snapshot_root = self.versions_dir / settings.semantic_snapshot_subdir
        self.backup_root = self.versions_dir / settings.semantic_backup_subdir
        self._filesystem_retry_settings = settings.filesystem_retry_policy

    def _replace(self, source: Path, destination: Path) -> None:
        retry_filesystem_access_error(
            lambda: os.replace(source, destination),
            self._filesystem_retry_settings,
        )

    def _commit_snapshot_directory(
        self,
        staging: Path,
        final_path: Path,
        should_cancel: Callable[[], bool] | None,
    ) -> None:
        try:
            self._replace(staging, final_path)
            return
        except OSError as error:
            if not is_retryable_filesystem_access_error(error):
                raise
            self.logger.warning(
                "Atomic snapshot directory commit was blocked; "
                "using verified copy fallback: %s",
                error,
            )

        owns_final_path = False
        try:
            self._check_cancel(should_cancel)
            try:
                final_path.mkdir(parents=False, exist_ok=False)
            except FileExistsError as exc:
                raise FileExistsError(
                    f"Snapshot already exists: {final_path}"
                ) from exc
            owns_final_path = True
            shutil.copytree(staging, final_path, dirs_exist_ok=True)
            self._check_cancel(should_cancel)
            if not self.verify_snapshot(final_path, should_cancel):
                raise ValueError("Copied snapshot does not contain an integrity manifest")
        except Exception:
            if owns_final_path:
                shutil.rmtree(final_path, ignore_errors=True)
            raise
        shutil.rmtree(staging, ignore_errors=True)
        if staging.exists():
            self.logger.warning(
                "Verified snapshot committed, but staging cleanup remains pending: %s",
                staging,
            )

    @staticmethod
    def _check_cancel(should_cancel: Callable[[], bool] | None) -> None:
        if should_cancel is not None and should_cancel():
            raise DatasetVersionCancelled("Dataset version operation was cancelled")

    @classmethod
    def _scan_cancel_adapter(
        cls,
        should_cancel: Callable[[], bool] | None,
    ) -> bool:
        cls._check_cancel(should_cancel)
        return False

    def _hash_file(
        self,
        path: Path,
        should_cancel: Callable[[], bool] | None = None,
    ) -> str:
        hasher = create_hasher()
        with path.open("rb") as stream:
            while True:
                self._check_cancel(should_cancel)
                chunk = stream.read(self.settings.io_chunk_bytes)
                if not chunk:
                    break
                hasher.update(chunk)
        return hasher.hexdigest()

    @classmethod
    def _label_files(
        cls,
        root: Path,
        should_cancel: Callable[[], bool] | None = None,
    ) -> list[Path]:
        if not root.is_dir():
            return []
        files: list[Path] = []
        for path in root.rglob("*.txt"):
            cls._check_cancel(should_cancel)
            if path.is_file():
                files.append(path)
        return sorted(
            files,
            key=lambda path: path.relative_to(root).as_posix(),
        )

    def _validate_sources(
        self,
        sources: Iterable[Path],
        should_cancel: Callable[[], bool] | None = None,
    ) -> list[Path]:
        files = list(sources)
        if len(files) > self.settings.max_files:
            raise ValueError("Snapshot source file count exceeds the configured limit")
        total_bytes = 0
        for path in files:
            self._check_cancel(should_cancel)
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Snapshot source is not a regular file: {path}")
            total_bytes += path.stat().st_size
            if total_bytes > self.settings.max_uncompressed_bytes:
                raise ValueError("Snapshot source size exceeds the configured limit")
        return files

    def _copy_group(
        self,
        source_root: Path,
        destination_root: Path,
        files: Iterable[Path],
        manifest: dict[str, dict[str, Any]],
        manifest_prefix: str,
        should_cancel: Callable[[], bool] | None,
    ) -> None:
        destination_root.mkdir(parents=True, exist_ok=True)
        for source in files:
            self._check_cancel(should_cancel)
            relative = source.relative_to(source_root)
            destination = destination_root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            key = f"{manifest_prefix}/{relative.as_posix()}"
            manifest[key] = {
                "size": destination.stat().st_size,
                "sha256": self._hash_file(destination, should_cancel),
            }

    def create_snapshot(
        self,
        version_id: str,
        images_dir: Path,
        labels_dir: Path,
        classes_file: Path | None,
        metadata: dict[str, Any],
        should_cancel: Callable[[], bool] | None = None,
    ) -> tuple[Path, dict[str, dict[str, Any]]]:
        images = self._validate_sources(
            sorted(
                iter_image_files(
                    images_dir,
                    recursive=True,
                    should_cancel=(
                        None
                        if should_cancel is None
                        else lambda: self._scan_cancel_adapter(should_cancel)
                    ),
                ),
                key=lambda path: path.relative_to(images_dir).as_posix(),
            ),
            should_cancel,
        )
        labels = self._validate_sources(
            self._label_files(labels_dir, should_cancel),
            should_cancel,
        )
        classes = (
            []
            if classes_file is None
            else self._validate_sources([classes_file], should_cancel)
        )
        if len(images) + len(labels) + len(classes) > self.settings.max_files:
            raise ValueError("Snapshot source file count exceeds the configured limit")
        total_bytes = 0
        for path in images + labels + classes:
            self._check_cancel(should_cancel)
            total_bytes += path.stat().st_size
        if total_bytes > self.settings.max_uncompressed_bytes:
            raise ValueError("Snapshot source size exceeds the configured limit")

        self.snapshot_root.mkdir(parents=True, exist_ok=True)
        final_path = self.snapshot_root / version_id
        if final_path.exists():
            raise FileExistsError(f"Snapshot already exists: {final_path}")
        staging = Path(
            tempfile.mkdtemp(
                prefix=f".{version_id}.snapshot_",
                dir=str(self.snapshot_root),
            )
        )
        try:
            manifest: dict[str, dict[str, Any]] = {}
            self._copy_group(
                images_dir,
                staging / "images",
                images,
                manifest,
                "images",
                should_cancel,
            )
            self._copy_group(
                labels_dir,
                staging / "labels",
                labels,
                manifest,
                "labels",
                should_cancel,
            )
            if classes_file is not None:
                self._check_cancel(should_cancel)
                classes_target = staging / self.settings.semantic_classes_filename
                shutil.copy2(classes_file, classes_target)
                manifest[self.settings.semantic_classes_filename] = {
                    "size": classes_target.stat().st_size,
                    "sha256": self._hash_file(classes_target, should_cancel),
                }
            snapshot_metadata = {
                "schema_version": 2,
                **metadata,
                "manifest": manifest,
            }
            metadata_path = staging / self.settings.semantic_snapshot_metadata_filename
            if not atomic_write(
                metadata_path,
                json.dumps(snapshot_metadata, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
                filesystem_retry_settings=self._filesystem_retry_settings,
            ):
                raise OSError(f"Unable to write snapshot metadata: {metadata_path}")
            self._check_cancel(should_cancel)
            self._commit_snapshot_directory(staging, final_path, should_cancel)
            return final_path, manifest
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise

    def _safe_snapshot_path(self, path: Path) -> Path:
        candidate = path.expanduser()
        if candidate.is_symlink():
            raise ValueError("Snapshot path cannot be a symbolic link")
        resolved = candidate.resolve()
        root = self.snapshot_root.resolve()
        if resolved.parent != root:
            raise ValueError("Snapshot path is outside the configured snapshot root")
        if not resolved.is_dir() or resolved.is_symlink():
            raise FileNotFoundError(f"Snapshot directory does not exist: {resolved}")
        return resolved

    @classmethod
    def _regular_tree_files(
        cls,
        root: Path,
        should_cancel: Callable[[], bool] | None = None,
    ) -> list[Path]:
        files: list[Path] = []
        for current_root, directories, filenames in os.walk(root, followlinks=False):
            cls._check_cancel(should_cancel)
            base = Path(current_root)
            for directory in directories:
                if (base / directory).is_symlink():
                    raise ValueError(f"Snapshot contains a symlink: {base / directory}")
            for filename in filenames:
                cls._check_cancel(should_cancel)
                path = base / filename
                if path.is_symlink() or not path.is_file():
                    raise ValueError(f"Snapshot contains a non-regular file: {path}")
                files.append(path)
        return sorted(files, key=lambda path: path.relative_to(root).as_posix())

    def verify_snapshot(
        self,
        snapshot_path: Path,
        should_cancel: Callable[[], bool] | None = None,
    ) -> bool:
        snapshot = self._safe_snapshot_path(snapshot_path)
        self._check_cancel(should_cancel)
        metadata_path = snapshot / self.settings.semantic_snapshot_metadata_filename
        if not metadata_path.is_file() or metadata_path.is_symlink():
            raise ValueError("Snapshot metadata is missing")
        payload = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, dict):
            raise ValueError("Snapshot metadata must be an object")
        manifest = payload.get("manifest")
        files = [
            path
            for path in self._regular_tree_files(snapshot, should_cancel)
            if path != metadata_path
        ]
        if len(files) > self.settings.max_files:
            raise ValueError("Snapshot file count exceeds the configured limit")
        total_bytes = 0
        for path in files:
            self._check_cancel(should_cancel)
            total_bytes += path.stat().st_size
        if total_bytes > self.settings.max_uncompressed_bytes:
            raise ValueError("Snapshot size exceeds the configured limit")
        if manifest is None:
            return False
        if not isinstance(manifest, dict):
            raise ValueError("Snapshot manifest must be an object")
        observed_names = {path.relative_to(snapshot).as_posix() for path in files}
        if observed_names != set(manifest):
            raise ValueError("Snapshot contents do not match the manifest")
        for path in files:
            self._check_cancel(should_cancel)
            relative = path.relative_to(snapshot).as_posix()
            expected = manifest.get(relative)
            if not isinstance(expected, dict):
                raise ValueError(f"Invalid snapshot manifest entry: {relative}")
            size = path.stat().st_size
            if (
                int(expected.get("size", -1)) != size
                or expected.get("sha256")
                != self._hash_file(path, should_cancel)
            ):
                raise ValueError(f"Snapshot integrity check failed: {relative}")
        return True

    @staticmethod
    def _overlap(left: Path, right: Path) -> bool:
        return left == right or left in right.parents or right in left.parents

    @staticmethod
    def _remove_path(path: Path) -> None:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        elif path.exists() or path.is_symlink():
            path.unlink()

    @classmethod
    def _copy_snapshot_directory(
        cls,
        source: Path,
        destination: Path,
        should_cancel: Callable[[], bool] | None = None,
    ) -> None:
        if not source.is_dir():
            return
        for source_path in source.rglob("*"):
            cls._check_cancel(should_cancel)
            if source_path.is_symlink():
                raise ValueError(f"Snapshot contains a symlink: {source_path}")
            if not source_path.is_file():
                continue
            target = destination / source_path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, target)

    def _swap_directory(self, staging: Path, target: Path) -> _SwapRecord:
        backup = target.parent / f".{target.name}.previous_{uuid4().hex}"
        had_original = target.exists() or target.is_symlink()
        if had_original:
            self._replace(target, backup)
        try:
            self._replace(staging, target)
        except Exception:
            if had_original and backup.exists() and not target.exists():
                self._replace(backup, target)
            raise
        return _SwapRecord(target, backup, had_original, True)

    def _swap_classes(self, staged: Path | None, target: Path) -> _SwapRecord:
        backup = target.parent / f".{target.name}.previous_{uuid4().hex}"
        had_original = target.exists() or target.is_symlink()
        if had_original:
            self._replace(target, backup)
        try:
            if staged is not None:
                self._replace(staged, target)
        except Exception:
            if had_original and backup.exists() and not target.exists():
                self._replace(backup, target)
            raise
        return _SwapRecord(target, backup, had_original, staged is not None)

    def _restore_swaps(self, records: list[_SwapRecord]) -> None:
        for record in reversed(records):
            if record.target.exists() or record.target.is_symlink():
                self._remove_path(record.target)
            if record.had_original and record.backup.exists():
                self._replace(record.backup, record.target)

    def _preserve_backups(
        self,
        records: list[_SwapRecord],
        version_id: str,
    ) -> Path | None:
        originals = [record for record in records if record.had_original]
        if not originals:
            return None
        self.backup_root.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime(self.settings.timestamp_format)
        destination = self.backup_root / f"backup_{timestamp}_{version_id}"
        suffix = 1
        while destination.exists():
            destination = destination.with_name(f"{destination.name}_{suffix}")
            suffix += 1
        staging = Path(
            tempfile.mkdtemp(prefix=".rollback_backup_", dir=str(self.backup_root))
        )
        try:
            names = ("images", "labels", self.settings.semantic_classes_filename)
            for record, name in zip(records, names):
                if not record.had_original:
                    continue
                target = staging / name
                if record.backup.is_dir() and not record.backup.is_symlink():
                    shutil.copytree(record.backup, target)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(record.backup, target)
            metadata = {
                "schema_version": 1,
                "restored_version_id": version_id,
                "created_at": datetime.now().isoformat(),
                "original_paths": [str(record.target) for record in originals],
            }
            metadata_path = staging / self.settings.semantic_snapshot_metadata_filename
            if not atomic_write(
                metadata_path,
                json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
                filesystem_retry_settings=self._filesystem_retry_settings,
            ):
                raise OSError(f"Unable to write rollback backup metadata: {metadata_path}")
            self._replace(staging, destination)
            return destination
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise

    def restore_snapshot(
        self,
        snapshot_path: Path,
        target_images_dir: Path,
        target_labels_dir: Path,
        *,
        backup_current: bool,
        version_id: str,
        target_classes_file: Path | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        snapshot = self._safe_snapshot_path(snapshot_path)
        integrity_verified = self.verify_snapshot(snapshot, should_cancel)
        images_input = target_images_dir.expanduser()
        labels_input = target_labels_dir.expanduser()
        if images_input.is_symlink() or labels_input.is_symlink():
            raise ValueError("Restore targets cannot be symbolic links")
        images_target = images_input.resolve()
        labels_target = labels_input.resolve()
        if self._overlap(images_target, labels_target):
            raise ValueError("Image and label target directories cannot overlap")
        repository_root = self.versions_dir.resolve()
        for target in (images_target, labels_target):
            if self._overlap(target, repository_root):
                raise ValueError("Restore targets cannot overlap the version repository")
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and not target.is_dir():
                raise ValueError(f"Restore target is not a directory: {target}")

        snapshot_classes = snapshot / self.settings.semantic_classes_filename
        classes_target: Path | None = None
        if target_classes_file is not None:
            classes_input = target_classes_file.expanduser()
            if classes_input.is_symlink():
                raise ValueError("Class restore target cannot be a symbolic link")
            classes_target = classes_input.resolve()
        else:
            classes_target = labels_target.parent / self.settings.semantic_classes_filename
        if classes_target is not None:
            if self._overlap(classes_target, images_target) or self._overlap(
                classes_target, labels_target
            ):
                raise ValueError("Class restore target cannot overlap image or label targets")
            if self._overlap(classes_target, repository_root):
                raise ValueError("Class restore target cannot overlap the version repository")
            classes_target.parent.mkdir(parents=True, exist_ok=True)
            if classes_target.exists() and not classes_target.is_file():
                raise ValueError(f"Class target is not a file: {classes_target}")

        images_staging = Path(
            tempfile.mkdtemp(prefix=f".{images_target.name}.restore_", dir=str(images_target.parent))
        )
        labels_staging = Path(
            tempfile.mkdtemp(prefix=f".{labels_target.name}.restore_", dir=str(labels_target.parent))
        )
        classes_staging: Path | None = None
        records: list[_SwapRecord] = []
        backup_path: Path | None = None
        try:
            self._copy_snapshot_directory(
                snapshot / "images",
                images_staging,
                should_cancel,
            )
            self._copy_snapshot_directory(
                snapshot / "labels",
                labels_staging,
                should_cancel,
            )
            if snapshot_classes.is_file() and classes_target is not None:
                self._check_cancel(should_cancel)
                handle, temporary_name = tempfile.mkstemp(
                    prefix=f".{classes_target.name}.restore_",
                    dir=str(classes_target.parent),
                )
                os.close(handle)
                classes_staging = Path(temporary_name)
                shutil.copy2(snapshot_classes, classes_staging)

            self._check_cancel(should_cancel)
            records.append(self._swap_directory(images_staging, images_target))
            records.append(self._swap_directory(labels_staging, labels_target))
            if classes_target is not None:
                records.append(self._swap_classes(classes_staging, classes_target))
            if backup_current:
                backup_path = self._preserve_backups(records, version_id)
            for record in records:
                if record.backup.exists() or record.backup.is_symlink():
                    self._remove_path(record.backup)
            return {
                "success": True,
                "integrity_verified": integrity_verified,
                "backup_path": str(backup_path) if backup_path else "",
            }
        except Exception:
            if backup_path is not None and backup_path.exists():
                shutil.rmtree(backup_path, ignore_errors=True)
            self._restore_swaps(records)
            raise
        finally:
            for path in (images_staging, labels_staging):
                if path.exists():
                    shutil.rmtree(path, ignore_errors=True)
            if classes_staging is not None and classes_staging.exists():
                classes_staging.unlink(missing_ok=True)

    def delete_snapshot(self, snapshot_path: Path) -> None:
        snapshot = self._safe_snapshot_path(snapshot_path)
        shutil.rmtree(snapshot)

    def stage_snapshot_deletion(self, snapshot_path: Path) -> tuple[Path, Path]:
        snapshot = self._safe_snapshot_path(snapshot_path)
        staged = self.snapshot_root / f".{snapshot.name}.delete_{uuid4().hex}"
        self._replace(snapshot, staged)
        return snapshot, staged

    def restore_staged_deletion(self, original: Path, staged: Path) -> None:
        if staged.exists() and not original.exists():
            self._replace(staged, original)

    @staticmethod
    def finalize_staged_deletion(staged: Path) -> None:
        if staged.exists():
            shutil.rmtree(staged)


__all__ = ["DatasetVersionStore"]
