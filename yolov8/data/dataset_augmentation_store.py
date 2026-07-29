"""Coordinated transactions for generated augmentation image and label trees."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable, Literal
from uuid import uuid4

from yolov8.data.dataset_generation_store import (
    DatasetGenerationStore,
    GenerationSourceSnapshot,
)
from yolov8.utils.common.hashing import hash_file


ArtifactTarget = Literal["images", "labels"]


class DatasetAugmentationStore:
    """Validate and atomically install paired image and label directories."""

    @staticmethod
    def _safe_relative(path: Path) -> Path:
        return DatasetGenerationStore._safe_relative(path)

    @classmethod
    def _replace_with_retry(
        cls,
        source: Path,
        destination: Path,
        *,
        attempts: int,
        delay_seconds: float,
    ) -> None:
        DatasetGenerationStore._replace_with_retry(
            source,
            destination,
            attempts=attempts,
            delay_seconds=delay_seconds,
        )

    @classmethod
    def validate_existing(
        cls,
        images_dir: Path,
        labels_dir: Path,
        manifest_filename: str,
        report_filename: str,
        fingerprint: str,
    ) -> tuple[bool, str, dict[str, Any] | None]:
        images = images_dir.expanduser().resolve()
        labels = labels_dir.expanduser().resolve()
        manifest_relative = cls._safe_relative(Path(manifest_filename))
        report_relative = cls._safe_relative(Path(report_filename))
        try:
            manifest = json.loads(
                (labels / manifest_relative).read_text(encoding="utf-8")
            )
            report = json.loads((labels / report_relative).read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            return False, f"existing augmentation metadata is invalid: {exc}", None
        if not isinstance(manifest, dict) or manifest.get("fingerprint") != fingerprint:
            return False, "existing augmentation fingerprint does not match", manifest
        if not isinstance(report, dict) or report.get("fingerprint") != fingerprint:
            return False, "existing augmentation report does not match", manifest

        expected: dict[ArtifactTarget, set[str]] = {
            "images": set(),
            "labels": {
                manifest_relative.as_posix().casefold(),
                report_relative.as_posix().casefold(),
            },
        }
        records = manifest.get("artifacts")
        if not isinstance(records, list):
            return False, "existing augmentation manifest has no artifacts", manifest
        roots = {"images": images, "labels": labels}
        for record in records:
            if not isinstance(record, dict) or record.get("target") not in roots:
                return False, "existing augmentation manifest has an invalid artifact", manifest
            target: ArtifactTarget = record["target"]
            try:
                relative = cls._safe_relative(Path(str(record.get("path") or "")))
            except ValueError as exc:
                return False, str(exc), manifest
            artifact = roots[target] / relative
            if not artifact.is_file():
                return False, f"augmentation artifact is missing: {target}/{relative}", manifest
            if artifact.stat().st_size != int(record.get("size", -1)):
                return False, f"augmentation artifact size changed: {target}/{relative}", manifest
            expected_hash = str(record.get("sha256") or "")
            if not expected_hash or hash_file(artifact) != expected_hash:
                return False, f"augmentation artifact content changed: {target}/{relative}", manifest
            expected[target].add(relative.as_posix().casefold())

        for target, root in roots.items():
            actual = {
                path.relative_to(root).as_posix().casefold()
                for path in root.rglob("*")
                if path.is_file()
            }
            if actual != expected[target]:
                return False, f"existing augmentation {target} contain unmanaged files", manifest
        return True, "existing augmentation output is valid", report

    def transaction(
        self,
        images_dir: Path,
        labels_dir: Path,
        *,
        manifest_filename: str,
        report_filename: str,
        overwrite: bool,
        replace_attempts: int,
        replace_delay_seconds: float,
    ) -> "DatasetAugmentationTransaction":
        return DatasetAugmentationTransaction(
            self,
            images_dir,
            labels_dir,
            manifest_filename=manifest_filename,
            report_filename=report_filename,
            overwrite=overwrite,
            replace_attempts=replace_attempts,
            replace_delay_seconds=replace_delay_seconds,
        )


class DatasetAugmentationTransaction:
    """Stage paired augmentation trees and install or roll them back together."""

    def __init__(
        self,
        store: DatasetAugmentationStore,
        images_dir: Path,
        labels_dir: Path,
        *,
        manifest_filename: str,
        report_filename: str,
        overwrite: bool,
        replace_attempts: int,
        replace_delay_seconds: float,
    ) -> None:
        self.store = store
        self.images_dir = images_dir.expanduser().resolve()
        self.labels_dir = labels_dir.expanduser().resolve()
        if self.images_dir == self.labels_dir:
            raise ValueError("Augmentation image and label outputs must differ")
        if self.images_dir.parent != self.labels_dir.parent:
            raise ValueError("Augmentation image and label outputs must share a parent")
        self.manifest_relative = store._safe_relative(Path(manifest_filename))
        self.report_relative = store._safe_relative(Path(report_filename))
        if self.manifest_relative.as_posix().casefold() == self.report_relative.as_posix().casefold():
            raise ValueError("Augmentation manifest and report filenames must differ")
        self.overwrite = overwrite
        self.replace_attempts = replace_attempts
        self.replace_delay_seconds = replace_delay_seconds
        self.staging_root: Path | None = None
        self._staging: dict[ArtifactTarget, Path] = {}
        self._artifact_keys: set[tuple[ArtifactTarget, str]] = set()
        self._artifacts: list[dict[str, Any]] = []
        self._sources: dict[str, GenerationSourceSnapshot] = {}
        token = uuid4().hex
        self._backups = {
            "images": self.images_dir.parent / f".{self.images_dir.name}.backup_{token}",
            "labels": self.labels_dir.parent / f".{self.labels_dir.name}.backup_{token}",
        }
        self._committed = False
        self._preserve_backups = False
        self._created_parent = False

    def __enter__(self) -> "DatasetAugmentationTransaction":
        for output in (self.images_dir, self.labels_dir):
            if output.exists() and not output.is_dir():
                raise NotADirectoryError(f"Augmentation output is not a directory: {output}")
        parent = self.images_dir.parent
        self._created_parent = not parent.exists()
        parent.mkdir(parents=True, exist_ok=True)
        self.staging_root = Path(
            tempfile.mkdtemp(prefix=".augmentation.generate_", dir=str(parent))
        )
        self._staging = {
            "images": self.staging_root / "images",
            "labels": self.staging_root / "labels",
        }
        for root in self._staging.values():
            root.mkdir()
        return self

    def _staged_path(self, target: ArtifactTarget, relative: Path) -> tuple[Path, Path]:
        if self.staging_root is None:
            raise RuntimeError("Augmentation transaction has not started")
        if target not in self._staging:
            raise ValueError(f"Unsupported augmentation artifact target: {target}")
        safe_relative = self.store._safe_relative(relative)
        key = (target, safe_relative.as_posix().casefold())
        if key in self._artifact_keys:
            raise ValueError(f"Augmentation artifact path collides: {target}/{relative}")
        if target == "labels" and key[1] in {
            self.manifest_relative.as_posix().casefold(),
            self.report_relative.as_posix().casefold(),
        }:
            raise ValueError(f"Augmentation artifact collides with metadata: {relative}")
        self._artifact_keys.add(key)
        destination = self._staging[target] / safe_relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        return safe_relative, destination

    def write_bytes(self, target: ArtifactTarget, relative: Path, payload: bytes) -> Path:
        safe_relative, destination = self._staged_path(target, relative)
        destination.write_bytes(payload)
        self._record_artifact(target, safe_relative, destination)
        return destination

    def write_text(self, target: ArtifactTarget, relative: Path, content: str) -> Path:
        return self.write_bytes(target, relative, content.encode("utf-8"))

    def copy_file(
        self,
        target: ArtifactTarget,
        relative: Path,
        snapshot: GenerationSourceSnapshot,
    ) -> Path:
        self.add_source(snapshot)
        safe_relative, destination = self._staged_path(target, relative)
        if not snapshot.unchanged():
            raise OSError(f"Augmentation source changed before copy: {snapshot.path}")
        shutil.copy2(snapshot.path, destination)
        if hash_file(destination) != snapshot.sha256:
            raise OSError(f"Augmentation copy checksum mismatch: {target}/{relative}")
        self._record_artifact(target, safe_relative, destination)
        return destination

    def add_source(self, snapshot: GenerationSourceSnapshot) -> None:
        self._sources.setdefault(str(snapshot.path).casefold(), snapshot)

    def _record_artifact(
        self,
        target: ArtifactTarget,
        relative: Path,
        destination: Path,
    ) -> None:
        self._artifacts.append(
            {
                "target": target,
                "path": relative.as_posix(),
                "size": destination.stat().st_size,
                "sha256": hash_file(destination),
            }
        )

    def commit(
        self,
        manifest: dict[str, Any],
        report: dict[str, Any],
        *,
        should_cancel: Callable[[], bool] | None = None,
    ) -> str:
        if self.staging_root is None:
            raise RuntimeError("Augmentation transaction has not started")
        if not any(record["target"] == "images" for record in self._artifacts):
            raise ValueError("Augmentation produced no image artifacts")
        if should_cancel is not None and should_cancel():
            raise RuntimeError("Dataset augmentation was cancelled")
        for snapshot in self._sources.values():
            if not snapshot.unchanged():
                raise OSError(f"Augmentation source changed before commit: {snapshot.path}")

        manifest["artifacts"] = sorted(
            self._artifacts,
            key=lambda item: (str(item["target"]), str(item["path"]).casefold()),
        )
        manifest["sources"] = [
            snapshot.record()
            for snapshot in sorted(
                self._sources.values(), key=lambda item: str(item.path).casefold()
            )
        ]
        (self._staging["labels"] / self.manifest_relative).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        (self._staging["labels"] / self.report_relative).write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        destinations = {"images": self.images_dir, "labels": self.labels_dir}
        for output in destinations.values():
            if output.exists() and not self.overwrite and any(output.iterdir()):
                raise FileExistsError(f"Augmentation output already exists: {output}")

        moved_existing: list[ArtifactTarget] = []
        installed: list[ArtifactTarget] = []
        try:
            for target, output in destinations.items():
                if output.exists():
                    self.store._replace_with_retry(
                        output,
                        self._backups[target],
                        attempts=self.replace_attempts,
                        delay_seconds=self.replace_delay_seconds,
                    )
                    moved_existing.append(target)
            for target, output in destinations.items():
                if should_cancel is not None and should_cancel():
                    raise RuntimeError("Dataset augmentation was cancelled")
                self.store._replace_with_retry(
                    self._staging[target],
                    output,
                    attempts=self.replace_attempts,
                    delay_seconds=self.replace_delay_seconds,
                )
                installed.append(target)
            for target in moved_existing:
                shutil.rmtree(self._backups[target], ignore_errors=True)
            self._committed = True
            return "ok"
        except Exception as exc:
            try:
                for target in reversed(installed):
                    output = destinations[target]
                    if output.exists():
                        shutil.rmtree(output)
                for target in reversed(moved_existing):
                    backup = self._backups[target]
                    if backup.exists():
                        self.store._replace_with_retry(
                            backup,
                            destinations[target],
                            attempts=self.replace_attempts,
                            delay_seconds=self.replace_delay_seconds,
                        )
            except Exception as rollback_exc:
                self._preserve_backups = True
                backups = ", ".join(str(path) for path in self._backups.values() if path.exists())
                raise RuntimeError(
                    "Dataset augmentation failed and rollback could not complete; "
                    f"backups preserved at {backups}: {rollback_exc}"
                ) from exc
            raise

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        if self.staging_root is not None:
            shutil.rmtree(self.staging_root, ignore_errors=True)
        if not self._preserve_backups:
            for backup in self._backups.values():
                shutil.rmtree(backup, ignore_errors=True)
        if self._created_parent and self.images_dir.parent.exists():
            try:
                self.images_dir.parent.rmdir()
            except OSError:
                pass
        return False


__all__ = ["DatasetAugmentationStore", "DatasetAugmentationTransaction"]
