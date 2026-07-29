"""Transactional quarantine storage for exact duplicate assets."""

from __future__ import annotations

import hashlib
import json
import logging
import string
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Optional
from uuid import uuid4


@dataclass(frozen=True, slots=True)
class QuarantineRecord:
    source: Path
    sha256: str
    size: int


def hash_file(path: Path, chunk_size: int) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


class AssetQuarantine:
    """Move verified duplicate assets into a recoverable project-local quarantine."""

    def __init__(
        self,
        project_root: Path,
        quarantine_dir: Path,
        confirmation_token: str,
        chunk_size: int,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.project_root = project_root.resolve()
        self.quarantine_dir = quarantine_dir.resolve()
        self.confirmation_token = confirmation_token
        self.chunk_size = chunk_size
        self.logger = logger if logger is not None else logging.getLogger(__name__)
        self._ensure_within(self.quarantine_dir, self.project_root, "quarantine_dir")

    def quarantine(
        self,
        records: Sequence[QuarantineRecord],
        *,
        confirmation: Optional[str],
    ) -> Path:
        """Move records into a unique run and write a verified recovery manifest."""

        self._confirm(confirmation)
        if not records:
            raise ValueError("At least one duplicate asset is required")
        normalized = self._validate_source_records(records)
        run_dir = self.quarantine_dir / f"quarantine-{uuid4().hex}"
        files_dir = run_dir / "files"
        run_dir.mkdir(parents=True, exist_ok=False)
        moved: list[tuple[Path, Path]] = []
        manifest_records: list[dict[str, Any]] = []
        try:
            for record in normalized:
                relative = record.source.relative_to(self.project_root)
                destination = files_dir / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                record.source.replace(destination)
                moved.append((record.source, destination))
                if (
                    destination.stat().st_size != record.size
                    or hash_file(destination, self.chunk_size) != record.sha256
                ):
                    raise RuntimeError(
                        f"Quarantined asset failed post-move verification: {destination}"
                    )
                manifest_records.append(
                    {
                        "original": relative.as_posix(),
                        "quarantined": destination.relative_to(
                            self.project_root
                        ).as_posix(),
                        "sha256": record.sha256,
                        "size": record.size,
                    }
                )
            manifest_path = run_dir / "manifest.json"
            self._write_json_atomic(
                manifest_path,
                {
                    "schema_version": 1,
                    "files": manifest_records,
                },
            )
        except Exception as exc:
            self._rollback_quarantine(moved, exc)
        self.logger.info(
            "Quarantined %d verified duplicate assets: %s",
            len(normalized),
            manifest_path,
        )
        return manifest_path

    def restore(
        self,
        manifest_path: str | Path,
        *,
        confirmation: Optional[str],
    ) -> tuple[int, int]:
        """Restore all files from a validated quarantine manifest."""

        self._confirm(confirmation)
        manifest = Path(manifest_path).expanduser()
        if manifest.is_symlink():
            raise ValueError("Quarantine manifest cannot be a symbolic link")
        manifest = manifest.resolve()
        self._ensure_within(manifest, self.quarantine_dir, "manifest")
        if not manifest.is_file():
            raise FileNotFoundError(f"Quarantine manifest not found: {manifest}")
        records = self._load_manifest(manifest)
        restored: list[tuple[Path, Path]] = []
        try:
            for original, quarantined, _digest, _size in records:
                original.parent.mkdir(parents=True, exist_ok=True)
                quarantined.replace(original)
                restored.append((original, quarantined))
        except Exception as exc:
            rollback_errors: list[str] = []
            for original, quarantined in reversed(restored):
                try:
                    quarantined.parent.mkdir(parents=True, exist_ok=True)
                    original.replace(quarantined)
                except Exception as rollback_exc:
                    rollback_errors.append(f"{original}: {rollback_exc}")
            if rollback_errors:
                raise RuntimeError(
                    "Asset restore failed and rollback was incomplete: "
                    + "; ".join(rollback_errors)
                ) from exc
            raise RuntimeError("Asset restore failed; completed moves were rolled back") from exc
        restored_size = sum(size for _source, _backup, _digest, size in records)
        self.logger.info("Restored %d quarantined assets", len(restored))
        return len(restored), restored_size

    def _validate_source_records(
        self,
        records: Sequence[QuarantineRecord],
    ) -> tuple[QuarantineRecord, ...]:
        normalized: list[QuarantineRecord] = []
        seen: set[Path] = set()
        for record in records:
            if not isinstance(record, QuarantineRecord):
                raise TypeError("Quarantine records must be QuarantineRecord instances")
            source = record.source
            if source.is_symlink():
                raise ValueError(f"Duplicate asset cannot be a symbolic link: {source}")
            source = source.resolve()
            self._ensure_within(source, self.project_root, "duplicate asset")
            if source in seen:
                raise ValueError(f"Duplicate asset was provided more than once: {source}")
            seen.add(source)
            if not source.is_file():
                raise FileNotFoundError(f"Duplicate asset not found: {source}")
            if source.stat().st_size != record.size:
                raise RuntimeError(f"Duplicate asset size changed: {source}")
            if hash_file(source, self.chunk_size) != record.sha256:
                raise RuntimeError(f"Duplicate asset content changed: {source}")
            normalized.append(
                QuarantineRecord(source=source, sha256=record.sha256, size=record.size)
            )
        return tuple(normalized)

    def _load_manifest(
        self,
        manifest: Path,
    ) -> tuple[tuple[Path, Path, str, int], ...]:
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid quarantine manifest: {manifest}") from exc
        if not isinstance(payload, Mapping) or payload.get("schema_version") != 1:
            raise ValueError("Unsupported quarantine manifest schema")
        raw_files = payload.get("files")
        if (
            isinstance(raw_files, (str, bytes))
            or not isinstance(raw_files, Sequence)
            or not raw_files
        ):
            raise ValueError("Quarantine manifest must contain files")
        records: list[tuple[Path, Path, str, int]] = []
        originals: set[Path] = set()
        quarantined_paths: set[Path] = set()
        run_dir = manifest.parent.resolve()
        for index, raw_record in enumerate(raw_files):
            if not isinstance(raw_record, Mapping):
                raise ValueError(f"Invalid quarantine manifest record {index}")
            original = self._manifest_path(raw_record.get("original"), "original")
            quarantined = self._manifest_path(
                raw_record.get("quarantined"),
                "quarantined",
            )
            self._ensure_within(quarantined, run_dir / "files", "quarantined asset")
            if original in originals or quarantined in quarantined_paths:
                raise ValueError("Quarantine manifest contains duplicate paths")
            originals.add(original)
            quarantined_paths.add(quarantined)
            if original.exists() or original.is_symlink():
                raise FileExistsError(f"Restore target already exists: {original}")
            if quarantined.is_symlink() or not quarantined.is_file():
                raise FileNotFoundError(f"Quarantined asset not found: {quarantined}")
            digest = raw_record.get("sha256")
            size = raw_record.get("size")
            if (
                not isinstance(digest, str)
                or len(digest) != 64
                or any(character not in string.hexdigits for character in digest)
                or not isinstance(size, int)
                or isinstance(size, bool)
                or size < 0
            ):
                raise ValueError(f"Invalid quarantine manifest metadata at record {index}")
            if quarantined.stat().st_size != size:
                raise RuntimeError(f"Quarantined asset size changed: {quarantined}")
            if hash_file(quarantined, self.chunk_size) != digest:
                raise RuntimeError(f"Quarantined asset content changed: {quarantined}")
            records.append((original, quarantined, digest, size))
        return tuple(records)

    def _manifest_path(self, raw_path: Any, name: str) -> Path:
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError(f"Quarantine manifest {name} must be a relative path")
        relative = PurePosixPath(raw_path)
        if (
            relative.is_absolute()
            or PureWindowsPath(raw_path).is_absolute()
            or ".." in relative.parts
            or raw_path in {".", ".."}
        ):
            raise ValueError(f"Quarantine manifest {name} must be a safe relative path")
        candidate = self.project_root.joinpath(*relative.parts)
        resolved_parent = candidate.parent.resolve()
        self._ensure_within(resolved_parent, self.project_root, name)
        return resolved_parent / candidate.name

    def _rollback_quarantine(
        self,
        moved: Sequence[tuple[Path, Path]],
        cause: Exception,
    ) -> None:
        rollback_errors: list[str] = []
        for source, destination in reversed(moved):
            try:
                source.parent.mkdir(parents=True, exist_ok=True)
                destination.replace(source)
            except Exception as rollback_exc:
                rollback_errors.append(f"{destination}: {rollback_exc}")
        if rollback_errors:
            raise RuntimeError(
                "Asset quarantine failed and rollback was incomplete: "
                + "; ".join(rollback_errors)
            ) from cause
        raise RuntimeError(
            "Asset quarantine failed; completed moves were rolled back"
        ) from cause

    def _confirm(self, confirmation: Optional[str]) -> None:
        if confirmation != self.confirmation_token:
            raise PermissionError("Asset quarantine confirmation token is invalid")

    @staticmethod
    def _ensure_within(path: Path, root: Path, name: str) -> None:
        try:
            path.resolve().relative_to(root.resolve())
        except ValueError as exc:
            raise ValueError(f"{name} must stay within the project boundary") from exc

    @staticmethod
    def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
        temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            temporary.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            temporary.replace(path)
        finally:
            if temporary.exists():
                temporary.unlink()


__all__ = [
    "AssetQuarantine",
    "QuarantineRecord",
    "hash_file",
]
