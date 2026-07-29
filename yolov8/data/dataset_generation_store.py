"""Transactional whole-directory store for generated dataset artifacts."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from yolov8.utils.common.hashing import hash_file
from yolov8.utils.common.filesystem_retry import (
    FilesystemRetrySettings,
    retry_filesystem_access_error,
)


@dataclass(frozen=True)
class GenerationSourceSnapshot:
    path: Path
    size: int
    mtime_ns: int
    sha256: str

    @classmethod
    def capture(cls, path: Path) -> "GenerationSourceSnapshot":
        source = path.expanduser().resolve(strict=True)
        if not source.is_file():
            raise FileNotFoundError(f"Generation source is not a file: {source}")
        stat = source.stat()
        checksum = hash_file(source)
        current = source.stat()
        if current.st_size != stat.st_size or current.st_mtime_ns != stat.st_mtime_ns:
            raise OSError(f"Generation source changed while hashing: {source}")
        return cls(source, stat.st_size, stat.st_mtime_ns, checksum)

    def unchanged(self) -> bool:
        try:
            stat = self.path.stat()
            return (
                stat.st_size == self.size
                and stat.st_mtime_ns == self.mtime_ns
                and hash_file(self.path) == self.sha256
            )
        except OSError:
            return False

    def record(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "size": self.size,
            "mtime_ns": self.mtime_ns,
            "sha256": self.sha256,
        }


class DatasetGenerationStore:
    """Stage, validate, and atomically install one generated directory."""

    @staticmethod
    def _safe_relative(path: Path) -> Path:
        if path.drive or path.is_absolute() or not path.parts or any(
            part in {"", ".", ".."} for part in path.parts
        ):
            raise ValueError(f"Unsafe generated artifact path: {path}")
        return path

    @staticmethod
    def _replace_with_retry(
        source: Path,
        destination: Path,
        *,
        attempts: int,
        delay_seconds: float,
    ) -> None:
        retry_filesystem_access_error(
            lambda: os.replace(source, destination),
            FilesystemRetrySettings(attempts, delay_seconds),
        )

    @classmethod
    def validate_existing(
        cls,
        output_dir: Path,
        manifest_filename: str,
        report_filename: str,
        fingerprint: str,
    ) -> tuple[bool, str, dict[str, Any] | None]:
        output = output_dir.expanduser().resolve()
        manifest_relative = cls._safe_relative(Path(manifest_filename))
        report_relative = cls._safe_relative(Path(report_filename))
        try:
            manifest = json.loads(
                (output / manifest_relative).read_text(encoding="utf-8")
            )
            report = json.loads((output / report_relative).read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            return False, f"existing generation metadata is invalid: {exc}", None
        if not isinstance(manifest, dict) or manifest.get("fingerprint") != fingerprint:
            return False, "existing generation fingerprint does not match", manifest
        if not isinstance(report, dict) or report.get("fingerprint") != fingerprint:
            return False, "existing generation report does not match", manifest
        expected = {
            manifest_relative.as_posix().casefold(),
            report_relative.as_posix().casefold(),
        }
        records = manifest.get("artifacts")
        if not isinstance(records, list):
            return False, "existing generation manifest has no artifacts", manifest
        for record in records:
            if not isinstance(record, dict):
                return False, "existing generation manifest has an invalid artifact", manifest
            relative = Path(str(record.get("path") or ""))
            try:
                safe_relative = cls._safe_relative(relative)
            except ValueError as exc:
                return False, str(exc), manifest
            artifact = output / safe_relative
            if not artifact.is_file():
                return False, f"generated artifact is missing: {relative}", manifest
            if artifact.stat().st_size != int(record.get("size", -1)):
                return False, f"generated artifact size changed: {relative}", manifest
            expected_hash = str(record.get("sha256") or "")
            if not expected_hash or hash_file(artifact) != expected_hash:
                return False, f"generated artifact content changed: {relative}", manifest
            expected.add(safe_relative.as_posix().casefold())
        actual = {
            path.relative_to(output).as_posix().casefold()
            for path in output.rglob("*")
            if path.is_file()
        }
        if actual != expected:
            return False, "existing generation output contains unmanaged files", manifest
        return True, "existing generation output is valid", report

    def transaction(
        self,
        output_dir: Path,
        *,
        manifest_filename: str,
        report_filename: str,
        overwrite: bool,
        replace_attempts: int,
        replace_delay_seconds: float,
    ) -> "DatasetGenerationTransaction":
        return DatasetGenerationTransaction(
            self,
            output_dir,
            manifest_filename=manifest_filename,
            report_filename=report_filename,
            overwrite=overwrite,
            replace_attempts=replace_attempts,
            replace_delay_seconds=replace_delay_seconds,
        )


class DatasetGenerationTransaction:
    """Mutable staging area installed only after an explicit commit."""

    def __init__(
        self,
        store: DatasetGenerationStore,
        output_dir: Path,
        *,
        manifest_filename: str,
        report_filename: str,
        overwrite: bool,
        replace_attempts: int,
        replace_delay_seconds: float,
    ) -> None:
        self.store = store
        self.output_dir = output_dir.expanduser().resolve()
        self.manifest_relative = store._safe_relative(Path(manifest_filename))
        self.report_relative = store._safe_relative(Path(report_filename))
        if self.manifest_relative.as_posix().casefold() == self.report_relative.as_posix().casefold():
            raise ValueError("Generation manifest and report filenames must differ")
        self.overwrite = overwrite
        self.replace_attempts = replace_attempts
        self.replace_delay_seconds = replace_delay_seconds
        self.staging: Path | None = None
        self.backup = self.output_dir.parent / (
            f".{self.output_dir.name}.backup_{uuid4().hex}"
        )
        self._artifact_keys = {
            self.manifest_relative.as_posix().casefold(),
            self.report_relative.as_posix().casefold(),
        }
        self._artifacts: list[dict[str, Any]] = []
        self._sources: dict[str, GenerationSourceSnapshot] = {}
        self._committed = False
        self._preserve_backup = False

    def __enter__(self) -> "DatasetGenerationTransaction":
        if self.output_dir.exists() and not self.output_dir.is_dir():
            raise NotADirectoryError(f"Generation output is not a directory: {self.output_dir}")
        self.output_dir.parent.mkdir(parents=True, exist_ok=True)
        self.staging = Path(
            tempfile.mkdtemp(
                prefix=f".{self.output_dir.name}.generate_",
                dir=str(self.output_dir.parent),
            )
        )
        return self

    def _staged_path(self, relative: Path) -> tuple[Path, Path]:
        if self.staging is None:
            raise RuntimeError("Generation transaction has not started")
        safe_relative = self.store._safe_relative(relative)
        key = safe_relative.as_posix().casefold()
        if key in self._artifact_keys:
            raise ValueError(f"Generated artifact path collides: {relative}")
        self._artifact_keys.add(key)
        destination = self.staging / safe_relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        return safe_relative, destination

    def write_bytes(self, relative: Path, payload: bytes) -> Path:
        safe_relative, destination = self._staged_path(relative)
        destination.write_bytes(payload)
        self._record_artifact(safe_relative, destination)
        return destination

    def reserve_path(self, relative: Path) -> Path:
        """Reserve a path for a caller that writes through a specialized API."""
        _, destination = self._staged_path(relative)
        return destination

    def register_reserved_path(self, relative: Path) -> Path:
        if self.staging is None:
            raise RuntimeError("Generation transaction has not started")
        safe_relative = self.store._safe_relative(relative)
        destination = self.staging / safe_relative
        if not destination.is_file():
            raise FileNotFoundError(f"Generated artifact was not written: {relative}")
        self._record_artifact(safe_relative, destination)
        return destination

    def write_text(self, relative: Path, content: str) -> Path:
        return self.write_bytes(relative, content.encode("utf-8"))

    def copy_file(
        self,
        relative: Path,
        snapshot: GenerationSourceSnapshot,
    ) -> Path:
        self.add_source(snapshot)
        safe_relative, destination = self._staged_path(relative)
        if not snapshot.unchanged():
            raise OSError(f"Generation source changed before copy: {snapshot.path}")
        shutil.copy2(snapshot.path, destination)
        if hash_file(destination) != snapshot.sha256:
            raise OSError(f"Generated copy checksum mismatch: {relative}")
        self._record_artifact(safe_relative, destination)
        return destination

    def add_source(self, snapshot: GenerationSourceSnapshot) -> None:
        self._sources.setdefault(str(snapshot.path).casefold(), snapshot)

    def _record_artifact(self, relative: Path, destination: Path) -> None:
        self._artifacts.append(
            {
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
        if self.staging is None:
            raise RuntimeError("Generation transaction has not started")
        if not self._artifacts:
            raise ValueError("Generation produced no artifacts")
        if should_cancel is not None and should_cancel():
            raise RuntimeError("Dataset generation was cancelled")
        for snapshot in self._sources.values():
            if not snapshot.unchanged():
                raise OSError(f"Generation source changed before commit: {snapshot.path}")
        manifest["artifacts"] = sorted(
            self._artifacts,
            key=lambda item: str(item["path"]).casefold(),
        )
        manifest["sources"] = [
            snapshot.record()
            for snapshot in sorted(
                self._sources.values(),
                key=lambda item: str(item.path).casefold(),
            )
        ]
        (self.staging / self.manifest_relative).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (self.staging / self.report_relative).write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        if self.output_dir.exists() and not self.overwrite and any(self.output_dir.iterdir()):
            raise FileExistsError(f"Generation output already exists: {self.output_dir}")
        moved_existing = False
        installed = False
        try:
            if self.output_dir.exists():
                self.store._replace_with_retry(
                    self.output_dir,
                    self.backup,
                    attempts=self.replace_attempts,
                    delay_seconds=self.replace_delay_seconds,
                )
                moved_existing = True
            if should_cancel is not None and should_cancel():
                raise RuntimeError("Dataset generation was cancelled")
            self.store._replace_with_retry(
                self.staging,
                self.output_dir,
                attempts=self.replace_attempts,
                delay_seconds=self.replace_delay_seconds,
            )
            installed = True
            if moved_existing:
                shutil.rmtree(self.backup, ignore_errors=True)
            self._committed = True
            return "ok"
        except Exception as exc:
            try:
                if installed and self.output_dir.exists():
                    shutil.rmtree(self.output_dir)
                if moved_existing and self.backup.exists():
                    self.store._replace_with_retry(
                        self.backup,
                        self.output_dir,
                        attempts=self.replace_attempts,
                        delay_seconds=self.replace_delay_seconds,
                    )
            except Exception as rollback_exc:
                self._preserve_backup = True
                raise RuntimeError(
                    "Dataset generation failed and rollback could not complete; "
                    f"backup preserved at {self.backup}: {rollback_exc}"
                ) from exc
            raise

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> bool:
        if self.staging is not None and not self._committed:
            shutil.rmtree(self.staging, ignore_errors=True)
        if not self._preserve_backup and (
            self._committed or not self.output_dir.exists()
        ):
            shutil.rmtree(self.backup, ignore_errors=True)
        return False


__all__ = [
    "DatasetGenerationStore",
    "DatasetGenerationTransaction",
    "GenerationSourceSnapshot",
]
