"""Transactional artifact store for complete dataset split outputs."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping
from uuid import uuid4

from yolov8.utils.common.hashing import hash_file
from yolov8.utils.common.filesystem_retry import (
    FilesystemRetrySettings,
    retry_filesystem_access_error,
)


@dataclass(frozen=True)
class SplitArtifact:
    key: str
    split: str
    image_source: Path
    label_source: Path
    image_relative: Path
    label_relative: Path
    image_size: int
    label_size: int
    image_mtime_ns: int
    label_mtime_ns: int
    image_sha256: str
    label_sha256: str

    @property
    def image_output(self) -> Path:
        return Path(self.split) / "images" / self.image_relative

    @property
    def label_output(self) -> Path:
        return Path(self.split) / "labels" / self.label_relative


class DatasetSplitStore:
    """Stage, verify, and atomically install one complete split dataset."""

    _SPLIT_NAMES = ("train", "val", "test")
    @staticmethod
    def _safe_relative(path: Path) -> Path:
        if path.drive or path.is_absolute() or not path.parts or any(
            part in {"", ".", ".."} for part in path.parts
        ):
            raise ValueError(f"Unsafe split artifact path: {path}")
        return path

    @staticmethod
    def _source_is_unchanged(artifact: SplitArtifact) -> bool:
        try:
            image_stat = artifact.image_source.stat()
            label_stat = artifact.label_source.stat()
        except OSError:
            return False
        return (
            image_stat.st_size == artifact.image_size
            and label_stat.st_size == artifact.label_size
            and image_stat.st_mtime_ns == artifact.image_mtime_ns
            and label_stat.st_mtime_ns == artifact.label_mtime_ns
        )

    @staticmethod
    def _materialize(
        source: Path,
        destination: Path,
        *,
        use_hardlinks: bool,
        fallback_to_copy: bool,
    ) -> str:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if use_hardlinks:
            try:
                os.link(source, destination)
                return "linked"
            except OSError:
                if not fallback_to_copy:
                    raise
        shutil.copy2(source, destination)
        return "copied"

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
        fingerprint: str,
    ) -> tuple[bool, str, dict[str, Any] | None]:
        manifest_path = output_dir / manifest_filename
        if not output_dir.is_dir() or not manifest_path.is_file():
            return False, "existing output has no split manifest", None
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            return False, f"existing split manifest is invalid: {exc}", None
        if not isinstance(manifest, dict) or manifest.get("fingerprint") != fingerprint:
            return False, "existing output fingerprint does not match current inputs", manifest
        report_filename = str(manifest.get("report_filename") or "").strip()
        try:
            cls._safe_relative(Path(report_filename))
        except ValueError as exc:
            return False, str(exc), None
        report_path = output_dir / report_filename
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            return False, f"existing split report is invalid: {exc}", None
        if not isinstance(report, dict) or report.get("fingerprint") != fingerprint:
            return False, "existing split report does not match current inputs", None

        expected = {manifest_filename, report_filename}
        for record in manifest.get("artifacts", []):
            if not isinstance(record, dict):
                return False, "existing split manifest contains an invalid record", manifest
            for field, size_field, hash_field in (
                ("image_output", "image_size", "image_sha256"),
                ("label_output", "label_size", "label_sha256"),
            ):
                relative = Path(str(record.get(field) or ""))
                try:
                    cls._safe_relative(relative)
                except ValueError as exc:
                    return False, str(exc), manifest
                destination = output_dir / relative
                if not destination.is_file():
                    return False, f"existing split artifact is missing: {relative}", manifest
                if destination.stat().st_size != int(record.get(size_field, -1)):
                    return False, f"existing split artifact size changed: {relative}", manifest
                expected_hash = str(record.get(hash_field) or "").strip()
                if not expected_hash or hash_file(destination) != expected_hash:
                    return (
                        False,
                        f"existing split artifact content changed: {relative}",
                        manifest,
                    )
                expected.add(relative.as_posix())
        for record in manifest.get("managed_files", []):
            if not isinstance(record, dict):
                return False, "existing manifest contains an invalid managed file", manifest
            relative = Path(str(record.get("path") or ""))
            try:
                cls._safe_relative(relative)
            except ValueError as exc:
                return False, str(exc), manifest
            destination = output_dir / relative
            if not destination.is_file():
                return False, f"existing managed file is missing: {relative}", manifest
            if destination.stat().st_size != int(record.get("size", -1)):
                return False, f"existing managed file size changed: {relative}", manifest
            expected_hash = str(record.get("sha256") or "").strip()
            if not expected_hash or hash_file(destination) != expected_hash:
                return False, f"existing managed file content changed: {relative}", manifest
            expected.add(relative.as_posix())
        actual = {
            path.relative_to(output_dir).as_posix()
            for path in output_dir.rglob("*")
            if path.is_file()
        }
        if actual != expected:
            return False, "existing output contains stale or unmanaged files", manifest
        return True, "existing output matches current split plan", report

    def commit(
        self,
        output_dir: Path,
        artifacts: list[SplitArtifact],
        manifest: dict[str, Any],
        report: dict[str, Any],
        *,
        manifest_filename: str,
        report_filename: str,
        overwrite: bool,
        use_hardlinks: bool,
        fallback_to_copy: bool,
        replace_attempts: int,
        replace_delay_seconds: float,
        additional_files: Mapping[Path, bytes] | None = None,
        should_cancel: Callable[[], bool] | None = None,
        progress: Callable[[int, int], None] | None = None,
    ) -> dict[str, int]:
        manifest_relative = self._safe_relative(Path(manifest_filename))
        report_relative = self._safe_relative(Path(report_filename))
        metadata_names = {
            manifest_relative.as_posix().casefold(),
            report_relative.as_posix().casefold(),
        }
        if len(metadata_names) != 2:
            raise ValueError("Manifest and report filenames must differ")
        output_dir = output_dir.expanduser().resolve()
        if output_dir.exists() and not output_dir.is_dir():
            raise NotADirectoryError(f"Split output is not a directory: {output_dir}")
        if output_dir.exists() and not overwrite and any(output_dir.iterdir()):
            raise FileExistsError(f"Split output already exists: {output_dir}")

        output_dir.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(
            tempfile.mkdtemp(
                prefix=f".{output_dir.name}.split_",
                dir=str(output_dir.parent),
            )
        )
        backup = output_dir.parent / f".{output_dir.name}.backup_{uuid4().hex}"
        installed = False
        moved_existing = False
        completed = False
        linked = 0
        copied = 0
        try:
            for split_name in self._SPLIT_NAMES:
                (staging / split_name / "images").mkdir(parents=True, exist_ok=True)
                (staging / split_name / "labels").mkdir(parents=True, exist_ok=True)
            total = len(artifacts)
            for index, artifact in enumerate(artifacts, start=1):
                if should_cancel is not None and should_cancel():
                    raise RuntimeError("Dataset operation was cancelled")
                if not self._source_is_unchanged(artifact):
                    raise OSError(f"Source pair changed during split: {artifact.key}")
                image_output = self._safe_relative(artifact.image_output)
                label_output = self._safe_relative(artifact.label_output)
                image_mode = self._materialize(
                    artifact.image_source,
                    staging / image_output,
                    use_hardlinks=use_hardlinks,
                    fallback_to_copy=fallback_to_copy,
                )
                label_mode = self._materialize(
                    artifact.label_source,
                    staging / label_output,
                    use_hardlinks=use_hardlinks,
                    fallback_to_copy=fallback_to_copy,
                )
                linked += int(image_mode == "linked") + int(label_mode == "linked")
                copied += int(image_mode == "copied") + int(label_mode == "copied")
                if (staging / image_output).stat().st_size != artifact.image_size:
                    raise OSError(f"Copied image size mismatch: {artifact.key}")
                if (staging / label_output).stat().st_size != artifact.label_size:
                    raise OSError(f"Copied label size mismatch: {artifact.key}")
                if hash_file(staging / image_output) != artifact.image_sha256:
                    raise OSError(f"Copied image checksum mismatch: {artifact.key}")
                if hash_file(staging / label_output) != artifact.label_sha256:
                    raise OSError(f"Copied label checksum mismatch: {artifact.key}")
                if progress is not None:
                    progress(index, total)

            if should_cancel is not None and should_cancel():
                raise RuntimeError("Dataset operation was cancelled")

            managed_files: list[dict[str, Any]] = []
            reserved = metadata_names
            for relative, payload in sorted(
                (additional_files or {}).items(),
                key=lambda item: item[0].as_posix(),
            ):
                safe_relative = self._safe_relative(relative)
                if safe_relative.as_posix().casefold() in reserved:
                    raise ValueError(f"Managed file collides with metadata: {relative}")
                destination = staging / safe_relative
                if destination.exists():
                    raise FileExistsError(
                        f"Managed file collides with a dataset artifact: {relative}"
                    )
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(payload)
                managed_files.append(
                    {
                        "path": safe_relative.as_posix(),
                        "size": len(payload),
                        "sha256": hash_file(destination),
                    }
                )

            report["linked_artifacts"] = linked
            report["copied_artifacts"] = copied
            manifest["report_filename"] = report_filename
            manifest["managed_files"] = managed_files
            (staging / manifest_relative).write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            (staging / report_relative).write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

            if output_dir.exists():
                self._replace_with_retry(
                    output_dir,
                    backup,
                    attempts=replace_attempts,
                    delay_seconds=replace_delay_seconds,
                )
                moved_existing = True
            if should_cancel is not None and should_cancel():
                raise RuntimeError("Dataset operation was cancelled")
            self._replace_with_retry(
                staging,
                output_dir,
                attempts=replace_attempts,
                delay_seconds=replace_delay_seconds,
            )
            installed = True
            if moved_existing:
                shutil.rmtree(backup, ignore_errors=True)
            completed = True
            return {"linked_artifacts": linked, "copied_artifacts": copied}
        except Exception as exc:
            try:
                if installed and output_dir.exists():
                    shutil.rmtree(output_dir)
                if moved_existing and backup.exists():
                    self._replace_with_retry(
                        backup,
                        output_dir,
                        attempts=replace_attempts,
                        delay_seconds=replace_delay_seconds,
                    )
            except Exception as rollback_exc:
                raise RuntimeError(
                    "Dataset split installation failed and rollback could not "
                    f"complete; backup preserved at {backup}: {rollback_exc}"
                ) from exc
            raise
        finally:
            shutil.rmtree(staging, ignore_errors=True)
            if completed or not moved_existing:
                shutil.rmtree(backup, ignore_errors=True)


__all__ = ["DatasetSplitStore", "SplitArtifact"]
