"""Rollback-capable quarantine store for duplicate dataset artifacts."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from yolov8.utils.common.hashing import hash_file
from yolov8.utils.common.filesystem_retry import (
    FilesystemRetrySettings,
    retry_filesystem_access_error,
)


@dataclass(frozen=True)
class DedupQuarantineArtifact:
    image_source: Path
    image_relative: Path
    image_size: int
    image_mtime_ns: int
    image_sha256: str
    label_source: Path | None = None
    label_root: Path | None = None
    label_relative: Path | None = None
    label_size: int | None = None
    label_mtime_ns: int | None = None
    label_sha256: str | None = None


class DatasetDedupStore:
    """Move complete image-label selections into a recoverable quarantine."""

    @staticmethod
    def _is_within(path: Path, root: Path) -> bool:
        try:
            path.relative_to(root)
            return True
        except ValueError:
            return False

    @staticmethod
    def _safe_relative(path: Path) -> Path:
        if path.drive or path.is_absolute() or not path.parts or any(
            part in {"", ".", ".."} for part in path.parts
        ):
            raise ValueError(f"Unsafe quarantine path: {path}")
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

    @staticmethod
    def _unchanged(
        source: Path,
        *,
        size: int,
        mtime_ns: int,
        sha256: str,
    ) -> bool:
        try:
            stat = source.stat()
            return (
                stat.st_size == size
                and stat.st_mtime_ns == mtime_ns
                and hash_file(source) == sha256
            )
        except OSError:
            return False

    def quarantine(
        self,
        quarantine_base: Path,
        artifacts: list[DedupQuarantineArtifact],
        manifest: dict[str, Any],
        *,
        manifest_filename: str,
        replace_attempts: int,
        replace_delay_seconds: float,
        should_cancel: Callable[[], bool] | None = None,
    ) -> Path:
        if not artifacts:
            raise ValueError("No duplicate artifacts were selected")
        manifest_relative = self._safe_relative(Path(manifest_filename))
        quarantine_base = quarantine_base.expanduser().resolve()
        quarantine_base.mkdir(parents=True, exist_ok=True)
        staging = Path(
            tempfile.mkdtemp(prefix=".dedup_txn_", dir=str(quarantine_base))
        )
        transaction_id = (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
            + f"_{uuid4().hex}"
        )
        final_dir = quarantine_base / transaction_id
        moved: list[tuple[Path, Path]] = []
        installed = False
        rollback_failed = False
        try:
            records: list[dict[str, Any]] = []
            for artifact in artifacts:
                if should_cancel is not None and should_cancel():
                    raise RuntimeError("Duplicate quarantine was cancelled")
                if not self._unchanged(
                    artifact.image_source,
                    size=artifact.image_size,
                    mtime_ns=artifact.image_mtime_ns,
                    sha256=artifact.image_sha256,
                ):
                    raise OSError(
                        f"Duplicate image changed before quarantine: {artifact.image_source}"
                    )
                image_output = self._safe_relative(
                    Path("images") / artifact.image_relative
                )
                image_destination = staging / image_output
                image_destination.parent.mkdir(parents=True, exist_ok=True)
                self._replace_with_retry(
                    artifact.image_source,
                    image_destination,
                    attempts=replace_attempts,
                    delay_seconds=replace_delay_seconds,
                )
                moved.append((image_destination, artifact.image_source))

                label_output: Path | None = None
                if artifact.label_source is not None:
                    if (
                        artifact.label_relative is None
                        or artifact.label_size is None
                        or artifact.label_mtime_ns is None
                        or artifact.label_sha256 is None
                    ):
                        raise ValueError("Incomplete duplicate label snapshot")
                    if not self._unchanged(
                        artifact.label_source,
                        size=artifact.label_size,
                        mtime_ns=artifact.label_mtime_ns,
                        sha256=artifact.label_sha256,
                    ):
                        raise OSError(
                            "Duplicate label changed before quarantine: "
                            f"{artifact.label_source}"
                        )
                    label_output = self._safe_relative(
                        Path("labels") / artifact.label_relative
                    )
                    label_destination = staging / label_output
                    label_destination.parent.mkdir(parents=True, exist_ok=True)
                    self._replace_with_retry(
                        artifact.label_source,
                        label_destination,
                        attempts=replace_attempts,
                        delay_seconds=replace_delay_seconds,
                    )
                    moved.append((label_destination, artifact.label_source))

                records.append(
                    {
                        "image_source": str(artifact.image_source),
                        "image_quarantine": image_output.as_posix(),
                        "image_size": artifact.image_size,
                        "image_sha256": artifact.image_sha256,
                        "label_source": (
                            str(artifact.label_source)
                            if artifact.label_source is not None
                            else None
                        ),
                        "label_root": (
                            str(artifact.label_root)
                            if artifact.label_root is not None
                            else None
                        ),
                        "label_quarantine": (
                            label_output.as_posix()
                            if label_output is not None
                            else None
                        ),
                        "label_size": artifact.label_size,
                        "label_sha256": artifact.label_sha256,
                    }
                )

            if should_cancel is not None and should_cancel():
                raise RuntimeError("Duplicate quarantine was cancelled")
            manifest["transaction_id"] = transaction_id
            manifest["quarantined_at"] = datetime.now(timezone.utc).isoformat()
            manifest["artifacts"] = records
            (staging / manifest_relative).write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            self._replace_with_retry(
                staging,
                final_dir,
                attempts=replace_attempts,
                delay_seconds=replace_delay_seconds,
            )
            installed = True
            return final_dir
        except Exception as exc:
            try:
                for quarantined, source in reversed(moved):
                    if quarantined.exists():
                        source.parent.mkdir(parents=True, exist_ok=True)
                        self._replace_with_retry(
                            quarantined,
                            source,
                            attempts=replace_attempts,
                            delay_seconds=replace_delay_seconds,
                        )
            except Exception as rollback_exc:
                rollback_failed = True
                raise RuntimeError(
                    "Duplicate quarantine failed and rollback could not complete; "
                    f"recovery files preserved at {staging}: {rollback_exc}"
                ) from exc
            raise
        finally:
            if not installed and not rollback_failed:
                shutil.rmtree(staging, ignore_errors=True)
            try:
                if quarantine_base.is_dir() and not any(quarantine_base.iterdir()):
                    quarantine_base.rmdir()
            except OSError:
                pass

    def restore(
        self,
        quarantine_dir: Path,
        expected_image_root: Path,
        expected_quarantine_base: Path,
        allowed_label_roots: tuple[Path, ...],
        *,
        manifest_filename: str,
        replace_attempts: int,
        replace_delay_seconds: float,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, int]:
        manifest_relative = self._safe_relative(Path(manifest_filename))
        raw_quarantine = quarantine_dir.expanduser()
        if raw_quarantine.is_symlink():
            raise ValueError("Quarantine transaction cannot be a symlink")
        quarantine = raw_quarantine.resolve(strict=True)
        if not quarantine.is_dir():
            raise ValueError(f"Quarantine transaction is not a directory: {quarantine}")
        image_root = expected_image_root.expanduser().resolve(strict=True)
        allowed_labels = tuple(root.expanduser().resolve() for root in allowed_label_roots)
        expected_base = expected_quarantine_base.expanduser().resolve()
        if quarantine.parent.resolve() != expected_base.resolve():
            raise ValueError("Quarantine transaction does not belong to the image root")

        manifest_path = quarantine / manifest_relative
        try:
            manifest_bytes = manifest_path.read_bytes()
            payload = json.loads(manifest_bytes.decode("utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid quarantine manifest: {exc}") from exc
        if (
            not isinstance(payload, dict)
            or payload.get("schema_version") != 2
            or payload.get("operation") != "dataset_duplicate_quarantine"
        ):
            raise ValueError("Unsupported quarantine manifest")
        manifest_image_root = Path(str(payload.get("image_root") or "")).resolve()
        if manifest_image_root != image_root:
            raise ValueError("Quarantine manifest image root does not match")
        records = payload.get("artifacts")
        if not isinstance(records, list) or not records:
            raise ValueError("Quarantine manifest contains no artifacts")

        plan: list[tuple[Path, Path, int, str]] = []
        image_count = 0
        label_count = 0
        for record in records:
            if not isinstance(record, dict):
                raise ValueError("Quarantine manifest contains an invalid artifact")
            image_count += 1
            plan.append(
                self._restore_entry(
                    quarantine,
                    record,
                    kind="image",
                    allowed_roots=(image_root,),
                )
            )
            if record.get("label_source") is not None:
                label_root = Path(str(record.get("label_root") or "")).resolve()
                if not any(
                    label_root == allowed
                    or self._is_within(label_root, allowed)
                    for allowed in allowed_labels
                ):
                    raise ValueError("Quarantine label root is not allowed")
                label_count += 1
                plan.append(
                    self._restore_entry(
                        quarantine,
                        record,
                        kind="label",
                        allowed_roots=(label_root,),
                    )
                )

        source_keys: set[str] = set()
        quarantine_keys: set[str] = set()
        expected_files = {manifest_relative.as_posix().casefold()}
        for quarantined, source, size, sha256 in plan:
            source_key = str(source).casefold()
            quarantine_key = str(quarantined).casefold()
            if source_key in source_keys or quarantine_key in quarantine_keys:
                raise ValueError("Quarantine manifest contains duplicate paths")
            source_keys.add(source_key)
            quarantine_keys.add(quarantine_key)
            expected_files.add(quarantined.relative_to(quarantine).as_posix().casefold())
            if source.exists():
                raise FileExistsError(f"Restore target already exists: {source}")
            if quarantined.stat().st_size != size or hash_file(quarantined) != sha256:
                raise OSError(f"Quarantine artifact changed before restore: {quarantined}")
        actual_files = {
            path.relative_to(quarantine).as_posix().casefold()
            for path in quarantine.rglob("*")
            if path.is_file()
        }
        if actual_files != expected_files:
            raise ValueError("Quarantine transaction contains stale or unmanaged files")

        restored: list[tuple[Path, Path]] = []
        try:
            for quarantined, source, _, _ in plan:
                if should_cancel is not None and should_cancel():
                    raise RuntimeError("Duplicate restore was cancelled")
                source.parent.mkdir(parents=True, exist_ok=True)
                self._replace_with_retry(
                    quarantined,
                    source,
                    attempts=replace_attempts,
                    delay_seconds=replace_delay_seconds,
                )
                restored.append((source, quarantined))
            if should_cancel is not None and should_cancel():
                raise RuntimeError("Duplicate restore was cancelled")
            shutil.rmtree(quarantine)
            try:
                if expected_base.is_dir() and not any(expected_base.iterdir()):
                    expected_base.rmdir()
            except OSError:
                pass
            return {"restored_images": image_count, "restored_labels": label_count}
        except Exception as exc:
            try:
                for source, quarantined in reversed(restored):
                    if source.exists():
                        quarantined.parent.mkdir(parents=True, exist_ok=True)
                        self._replace_with_retry(
                            source,
                            quarantined,
                            attempts=replace_attempts,
                            delay_seconds=replace_delay_seconds,
                        )
            except Exception as rollback_exc:
                raise RuntimeError(
                    "Duplicate restore failed and rollback could not complete; "
                    f"recovery files remain under {quarantine}: {rollback_exc}"
                ) from exc
            if not manifest_path.exists():
                manifest_path.parent.mkdir(parents=True, exist_ok=True)
                manifest_path.write_bytes(manifest_bytes)
            raise

    def _restore_entry(
        self,
        quarantine: Path,
        record: dict[str, Any],
        *,
        kind: str,
        allowed_roots: tuple[Path, ...],
    ) -> tuple[Path, Path, int, str]:
        relative = self._safe_relative(
            Path(str(record.get(f"{kind}_quarantine") or ""))
        )
        quarantined = (quarantine / relative).resolve(strict=True)
        if not quarantined.is_file() or not self._is_within(quarantined, quarantine):
            raise ValueError(f"Quarantine {kind} escapes its transaction directory")
        source_text = str(record.get(f"{kind}_source") or "")
        source = Path(source_text).expanduser().resolve()
        if not source_text or not any(
            self._is_within(source, root) for root in allowed_roots
        ):
            raise ValueError(f"Restore {kind} target escapes its allowed root")
        try:
            size = int(record[f"{kind}_size"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Quarantine {kind} has an invalid size") from exc
        sha256 = str(record.get(f"{kind}_sha256") or "").strip()
        if size < 0 or not sha256:
            raise ValueError(f"Quarantine {kind} has invalid integrity metadata")
        return quarantined, source, size, sha256


__all__ = ["DatasetDedupStore", "DedupQuarantineArtifact"]
