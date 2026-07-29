"""Semantic image/label dataset versions with recoverable snapshots."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from yolov8.data.dataset_archive_config import DatasetArchiveSettings
from yolov8.data.dataset_version_contracts import (
    DatasetVersion,
    DatasetVersionCancelled,
)
from yolov8.data.dataset_version_source import (
    calculate_dataset_hash,
    check_cancel,
    count_image_files,
    count_label_files,
    iter_label_files,
    load_classes,
)
from yolov8.data.dataset_version_store import DatasetVersionStore
from yolov8.utils.common.file import atomic_write
from yolov8.utils.common.interprocess_file_lock import interprocess_file_lock


class DatasetVersionManager:
    """Manage content-deduplicated semantic dataset versions."""

    def __init__(
        self,
        datasets_dir: str | None = None,
        versions_dir: str | None = None,
        logger: logging.Logger | None = None,
        *,
        cfg: Any = None,
    ) -> None:
        from yolov8.utils.common.env_config import get_config_manager

        config = get_config_manager()
        self.logger = logger or logging.getLogger(__name__)
        self.settings = DatasetArchiveSettings.from_config(cfg)
        if datasets_dir is None:
            datasets_dir = config.get("paths.data", "data")
        if versions_dir is None:
            versions_dir = config.get("paths.dataset_versions", "data/versions")
        self.datasets_dir = Path(datasets_dir).expanduser().resolve()
        self.versions_dir = Path(versions_dir).expanduser().resolve()
        self.versions_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_file = (
            self.versions_dir / self.settings.semantic_metadata_filename
        )
        self._lock_file = self.metadata_file.with_name(
            f".{self.metadata_file.name}.lock"
        )
        self.store = DatasetVersionStore(
            self.versions_dir,
            self.settings,
            self.logger,
        )
        self._filesystem_retry_settings = self.settings.filesystem_retry_policy
        self.versions: dict[str, DatasetVersion] = {}
        self.last_rollback_result: dict[str, Any] = {}
        self._total_versions_created = 0
        self._total_rollbacks = 0
        self._total_snapshots = 0
        self._load_metadata()

    @staticmethod
    def _check_cancel(should_cancel: Callable[[], bool] | None) -> None:
        check_cancel(should_cancel)

    def _repository_lock(
        self,
        should_cancel: Callable[[], bool] | None = None,
    ):
        return interprocess_file_lock(
            self._lock_file,
            timeout_ms=self.settings.repository_lock_timeout_ms,
            poll_ms=self.settings.repository_lock_poll_ms,
            should_cancel=should_cancel,
        )

    def _load_metadata(self, *, strict: bool = False) -> None:
        if not self.metadata_file.is_file():
            self.versions = {}
            return
        try:
            payload = json.loads(self.metadata_file.read_text(encoding="utf-8-sig"))
            records = payload.get("versions", []) if isinstance(payload, dict) else []
            if not isinstance(records, list):
                raise ValueError("Version metadata records must be a list")
            loaded: dict[str, DatasetVersion] = {}
            for raw_record in records:
                try:
                    if not isinstance(raw_record, dict):
                        raise ValueError("Version metadata record must be an object")
                    version = DatasetVersion(**raw_record)
                    if not version.version_id or version.version_id in loaded:
                        raise ValueError("Version ID is empty or duplicated")
                    loaded[version.version_id] = version
                except (TypeError, ValueError) as exc:
                    if strict:
                        raise ValueError("Invalid dataset version metadata record") from exc
                    self.logger.warning("Ignoring invalid dataset version record: %s", exc)
            self.versions = loaded
            self.logger.info("Loaded %d dataset versions", len(self.versions))
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            if strict:
                raise ValueError(
                    f"Unable to load dataset version metadata: {self.metadata_file}"
                ) from exc
            self.logger.warning("Failed to load dataset version metadata: %s", exc)

    def _save_metadata(self) -> None:
        payload = {
            "schema_version": 2,
            "versions": [asdict(version) for version in self.versions.values()],
            "total_versions": len(self.versions),
            "last_updated": datetime.now().isoformat(),
        }
        if not atomic_write(
            self.metadata_file,
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            filesystem_retry_settings=self._filesystem_retry_settings,
        ):
            raise OSError(f"Unable to save dataset version metadata: {self.metadata_file}")

    def _hash_chunk_bytes(self) -> int:
        settings = getattr(self, "settings", None)
        return int(getattr(settings, "io_chunk_bytes", 1_048_576))

    def _calculate_dataset_hash(
        self,
        images_dir: str,
        labels_dir: str,
        classes_file: str | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> str:
        """Calculate the compatibility dataset hash over paths and contents."""
        return calculate_dataset_hash(
            images_dir,
            labels_dir,
            classes_file,
            chunk_bytes=self._hash_chunk_bytes(),
            should_cancel=should_cancel,
        )

    def _count_image_files(
        self,
        directory: str,
        recursive: bool = False,
        should_cancel: Callable[[], bool] | None = None,
    ) -> int:
        return count_image_files(
            directory,
            recursive=recursive,
            should_cancel=should_cancel,
        )

    def _count_label_files(
        self,
        directory: str,
        recursive: bool = False,
        should_cancel: Callable[[], bool] | None = None,
    ) -> int:
        return count_label_files(
            directory,
            recursive=recursive,
            should_cancel=should_cancel,
        )

    def _iter_label_files(
        self,
        directory: str,
        should_cancel: Callable[[], bool] | None = None,
    ) -> list[Path]:
        return iter_label_files(directory, should_cancel)

    @staticmethod
    def _load_classes(
        classes_file: str | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> list[str]:
        return load_classes(classes_file, should_cancel)

    def _new_version_id(self) -> str:
        base_id = f"v{datetime.now().strftime(self.settings.timestamp_format)}"
        if base_id not in self.versions:
            return base_id
        suffix = 1
        while f"{base_id}_{suffix}" in self.versions:
            suffix += 1
        return f"{base_id}_{suffix}"

    @staticmethod
    def _paths_overlap(left: Path, right: Path) -> bool:
        return left == right or left in right.parents or right in left.parents

    def _validated_sources(
        self,
        images_dir: str,
        labels_dir: str,
        classes_file: str | None,
        *,
        create_snapshot: bool,
    ) -> tuple[Path, Path, Path | None]:
        images = Path(images_dir).expanduser().resolve()
        labels = Path(labels_dir).expanduser().resolve()
        classes = Path(classes_file).expanduser().resolve() if classes_file else None
        if not images.is_dir():
            raise FileNotFoundError(f"Image directory does not exist: {images}")
        if not labels.is_dir():
            raise FileNotFoundError(f"Label directory does not exist: {labels}")
        if self._paths_overlap(images, labels):
            raise ValueError("Image and label directories cannot overlap")
        if classes is not None and not classes.is_file():
            raise FileNotFoundError(f"Classes file does not exist: {classes}")
        repository_root = self.versions_dir.resolve()
        for source in (images, labels):
            if self._paths_overlap(source, repository_root):
                raise ValueError("Version repository cannot overlap a source directory")
        if classes is not None:
            if images in classes.parents or labels in classes.parents:
                raise ValueError("Classes file cannot be inside an image or label directory")
            if self._paths_overlap(classes, repository_root):
                raise ValueError("Version repository cannot overlap the classes file")
        return images, labels, classes

    def _create_snapshot(
        self,
        version_id: str,
        images_dir: str,
        labels_dir: str,
        classes_file: str | None = None,
        *,
        dataset_hash: str = "",
        should_cancel: Callable[[], bool] | None = None,
    ) -> str:
        try:
            snapshot, _manifest = self.store.create_snapshot(
                version_id,
                Path(images_dir),
                Path(labels_dir),
                Path(classes_file) if classes_file else None,
                {
                    "version_id": version_id,
                    "created_at": datetime.now().isoformat(),
                    "images_dir": str(images_dir),
                    "labels_dir": str(labels_dir),
                    "classes_file": classes_file,
                    "dataset_hash": dataset_hash,
                },
                should_cancel,
            )
        except DatasetVersionCancelled:
            raise
        self._total_snapshots += 1
        self.logger.info("Dataset snapshot created: %s", snapshot)
        return str(snapshot)

    def _ensure_duplicate_snapshot(
        self,
        version: DatasetVersion,
        images: Path,
        labels: Path,
        classes: Path | None,
        create_snapshot: bool,
        should_cancel: Callable[[], bool] | None,
    ) -> None:
        if not create_snapshot or (
            version.snapshot_path and Path(version.snapshot_path).is_dir()
        ):
            return
        snapshot_path = self._create_snapshot(
            version.version_id,
            str(images),
            str(labels),
            str(classes) if classes else None,
            dataset_hash=version.dataset_hash,
            should_cancel=should_cancel,
        )
        old_path = version.snapshot_path
        version.snapshot_path = snapshot_path
        try:
            self._check_cancel(should_cancel)
            self._save_metadata()
        except Exception:
            version.snapshot_path = old_path
            self.store.delete_snapshot(Path(snapshot_path))
            raise

    def create_version(
        self,
        name: str,
        description: str = "",
        images_dir: str | None = None,
        labels_dir: str | None = None,
        classes_file: str | None = None,
        create_snapshot: bool = True,
        should_cancel: Callable[[], bool] | None = None,
    ) -> DatasetVersion:
        try:
            with self._repository_lock(should_cancel):
                self._load_metadata(strict=True)
                return self._create_version_locked(
                    name,
                    description,
                    images_dir,
                    labels_dir,
                    classes_file,
                    create_snapshot,
                    should_cancel,
                )
        except InterruptedError as exc:
            raise DatasetVersionCancelled(str(exc)) from exc

    def _create_version_locked(
        self,
        name: str,
        description: str,
        images_dir: str | None,
        labels_dir: str | None,
        classes_file: str | None,
        create_snapshot: bool,
        should_cancel: Callable[[], bool] | None,
    ) -> DatasetVersion:
        self._check_cancel(should_cancel)
        normalized_name = str(name or "").strip()
        if not normalized_name:
            raise ValueError("Version name cannot be empty")
        images_dir = images_dir or str(self.datasets_dir / "images")
        labels_dir = labels_dir or str(self.datasets_dir / "labels")
        images, labels, classes_path = self._validated_sources(
            images_dir,
            labels_dir,
            classes_file,
            create_snapshot=create_snapshot,
        )
        dataset_hash = self._calculate_dataset_hash(
            str(images),
            str(labels),
            str(classes_path) if classes_path else None,
            should_cancel,
        )
        for version in self.versions.values():
            if version.dataset_hash == dataset_hash:
                self._ensure_duplicate_snapshot(
                    version,
                    images,
                    labels,
                    classes_path,
                    create_snapshot,
                    should_cancel,
                )
                self.logger.info("Dataset unchanged; returning %s", version.version_id)
                return version

        version_id = self._new_version_id()
        classes = self._load_classes(
            str(classes_path) if classes_path else None,
            should_cancel,
        )
        snapshot_path = ""
        version: DatasetVersion | None = None
        try:
            if create_snapshot:
                snapshot_path = self._create_snapshot(
                    version_id,
                    str(images),
                    str(labels),
                    str(classes_path) if classes_path else None,
                    dataset_hash=dataset_hash,
                    should_cancel=should_cancel,
                )
                observed_hash = self._calculate_dataset_hash(
                    str(images),
                    str(labels),
                    str(classes_path) if classes_path else None,
                    should_cancel,
                )
                if observed_hash != dataset_hash:
                    raise RuntimeError(
                        "Dataset changed while the snapshot was being created"
                    )

            version = DatasetVersion(
                version_id=version_id,
                name=normalized_name,
                description=str(description or ""),
                created_at=datetime.now().isoformat(),
                images_count=self._count_image_files(
                    str(images), recursive=True, should_cancel=should_cancel
                ),
                labels_count=self._count_label_files(
                    str(labels), recursive=True, should_cancel=should_cancel
                ),
                classes=classes,
                train_count=self._count_image_files(
                    str(images / "train"), should_cancel=should_cancel
                ),
                val_count=self._count_image_files(
                    str(images / "val"), should_cancel=should_cancel
                ),
                test_count=self._count_image_files(
                    str(images / "test"), should_cancel=should_cancel
                ),
                dataset_hash=dataset_hash,
                snapshot_path=snapshot_path,
                metadata={
                    "images_dir": str(images),
                    "labels_dir": str(labels),
                    "classes_file": str(classes_path) if classes_path else None,
                },
            )
            self._check_cancel(should_cancel)
            self.versions[version_id] = version
            self._save_metadata()
        except Exception:
            self.versions.pop(version_id, None)
            if snapshot_path and Path(snapshot_path).is_dir():
                self.store.delete_snapshot(Path(snapshot_path))
            raise
        self._total_versions_created += 1
        self.logger.info("Dataset version created: %s - %s", version_id, normalized_name)
        return version

    def rollback_to_version(
        self,
        version_id: str,
        target_images_dir: str | None = None,
        target_labels_dir: str | None = None,
        backup_current: bool = True,
        should_cancel: Callable[[], bool] | None = None,
    ) -> bool:
        try:
            with self._repository_lock(should_cancel):
                self._load_metadata(strict=True)
                return self._rollback_to_version_locked(
                    version_id,
                    target_images_dir,
                    target_labels_dir,
                    backup_current,
                    should_cancel,
                )
        except DatasetVersionCancelled:
            raise
        except InterruptedError as exc:
            raise DatasetVersionCancelled(str(exc)) from exc
        except Exception as exc:
            self.last_rollback_result = {"success": False, "error": str(exc)}
            self.logger.error("Dataset rollback failed: %s", exc, exc_info=True)
            return False

    def _rollback_to_version_locked(
        self,
        version_id: str,
        target_images_dir: str | None,
        target_labels_dir: str | None,
        backup_current: bool,
        should_cancel: Callable[[], bool] | None,
    ) -> bool:
        self._check_cancel(should_cancel)
        version = self.versions.get(version_id)
        if version is None:
            message = f"Dataset version does not exist: {version_id}"
            self.last_rollback_result = {"success": False, "error": message}
            self.logger.error(message)
            return False
        if not version.snapshot_path:
            message = f"Dataset version has no snapshot: {version_id}"
            self.last_rollback_result = {"success": False, "error": message}
            self.logger.error(message)
            return False
        images_target = target_images_dir or version.metadata.get("images_dir")
        labels_target = target_labels_dir or version.metadata.get("labels_dir")
        if not images_target:
            images_target = str(self.datasets_dir / "images")
        if not labels_target:
            labels_target = str(self.datasets_dir / "labels")
        try:
            result = self.store.restore_snapshot(
                Path(version.snapshot_path),
                Path(images_target),
                Path(labels_target),
                target_classes_file=(
                    Path(version.metadata["classes_file"])
                    if version.metadata.get("classes_file")
                    else None
                ),
                backup_current=backup_current,
                version_id=version_id,
                should_cancel=should_cancel,
            )
            self.last_rollback_result = result
            self._total_rollbacks += 1
            self.logger.info("Rolled back to dataset version: %s", version_id)
            return True
        except DatasetVersionCancelled:
            raise
        except Exception as exc:
            self.last_rollback_result = {"success": False, "error": str(exc)}
            self.logger.error("Dataset rollback failed: %s", exc, exc_info=True)
            return False

    def compare_versions(self, version_id1: str, version_id2: str) -> dict[str, Any]:
        with self._repository_lock():
            self._load_metadata(strict=True)
            if version_id1 not in self.versions or version_id2 not in self.versions:
                return {"error": "Dataset version does not exist"}
            version1 = self.versions[version_id1]
            version2 = self.versions[version_id2]
            return {
                "version1": {
                    "id": version1.version_id,
                    "name": version1.name,
                    "created_at": version1.created_at,
                    "images_count": version1.images_count,
                    "labels_count": version1.labels_count,
                    "classes": version1.classes,
                },
                "version2": {
                    "id": version2.version_id,
                    "name": version2.name,
                    "created_at": version2.created_at,
                    "images_count": version2.images_count,
                    "labels_count": version2.labels_count,
                    "classes": version2.classes,
                },
                "differences": {
                    "images_diff": version2.images_count - version1.images_count,
                    "labels_diff": version2.labels_count - version1.labels_count,
                    "classes_added": sorted(
                        set(version2.classes) - set(version1.classes)
                    ),
                    "classes_removed": sorted(
                        set(version1.classes) - set(version2.classes)
                    ),
                    "train_diff": version2.train_count - version1.train_count,
                    "val_diff": version2.val_count - version1.val_count,
                    "test_diff": version2.test_count - version1.test_count,
                },
            }

    def list_versions(self) -> list[DatasetVersion]:
        with self._repository_lock():
            self._load_metadata(strict=True)
            return sorted(
                self.versions.values(),
                key=lambda version: version.created_at,
                reverse=True,
            )

    def delete_version(self, version_id: str, delete_snapshot: bool = False) -> bool:
        try:
            with self._repository_lock():
                self._load_metadata(strict=True)
                return self._delete_version_locked(version_id, delete_snapshot)
        except Exception as exc:
            self.logger.error("Failed to delete dataset version: %s", exc, exc_info=True)
            return False

    def _delete_version_locked(self, version_id: str, delete_snapshot: bool) -> bool:
        version = self.versions.get(version_id)
        if version is None:
            self.logger.error("Dataset version does not exist: %s", version_id)
            return False
        deletion: tuple[Path, Path] | None = None
        try:
            if delete_snapshot and version.snapshot_path:
                deletion = self.store.stage_snapshot_deletion(
                    Path(version.snapshot_path)
                )
            del self.versions[version_id]
            try:
                self._save_metadata()
            except Exception:
                self.versions[version_id] = version
                if deletion is not None:
                    self.store.restore_staged_deletion(*deletion)
                raise
            if deletion is not None:
                try:
                    self.store.finalize_staged_deletion(deletion[1])
                except OSError as exc:
                    self.logger.warning(
                        "Version metadata was deleted but snapshot cleanup failed: %s",
                        exc,
                    )
            self.logger.info("Dataset version deleted: %s", version_id)
            return True
        except Exception as exc:
            self.logger.error("Failed to delete dataset version: %s", exc, exc_info=True)
            return False

    def get_statistics(self) -> dict[str, Any]:
        return {
            "total_versions": len(self.versions),
            "total_versions_created": self._total_versions_created,
            "total_rollbacks": self._total_rollbacks,
            "total_snapshots": self._total_snapshots,
        }


def create_dataset_version_manager(
    datasets_dir: str | None = None,
    versions_dir: str | None = None,
    logger: logging.Logger | None = None,
) -> DatasetVersionManager:
    return DatasetVersionManager(datasets_dir, versions_dir, logger)


__all__ = [
    "DatasetVersion",
    "DatasetVersionCancelled",
    "DatasetVersionManager",
    "create_dataset_version_manager",
]
