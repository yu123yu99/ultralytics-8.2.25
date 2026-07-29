"""Exact-content asset deduplication with recoverable quarantine."""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from yolov8.utils.data.asset_deduplicator_config import (
    AssetDeduplicatorSettings,
    normalize_extensions,
)
from yolov8.utils.data.asset_deduplicator_storage import (
    AssetQuarantine,
    QuarantineRecord,
    hash_file,
)
from yolov8.utils.data.image_extensions import get_configured_image_extensions


@dataclass
class DuplicateGroup:
    """A set of regular files with identical SHA-256 content."""

    file_hash: str
    files: list[Path]
    total_size: int
    keep_file: Optional[Path] = None


@dataclass(frozen=True, slots=True)
class _FileSnapshot:
    path: Path
    sha256: str
    size: int
    mtime_ns: int
    identity: Optional[tuple[int, int]]


class AssetDeduplicator:
    """Find exact duplicate assets and move verified copies to quarantine."""

    def __init__(
        self,
        logger: Optional[logging.Logger] = None,
        chunk_size: Optional[int] = None,
        *,
        config: Any = None,
        project_root: str | Path | None = None,
    ) -> None:
        self.settings = AssetDeduplicatorSettings.from_config(config)
        self.logger = logger if logger is not None else logging.getLogger(__name__)
        configured_root = (
            Path(project_root).expanduser()
            if project_root is not None
            else Path(self.settings.project_root).expanduser()
        )
        self.project_root = configured_root.resolve()
        self.chunk_size = self._positive_integer(
            self.settings.chunk_size if chunk_size is None else chunk_size,
            "chunk_size",
        )
        self.quarantine = AssetQuarantine(
            project_root=self.project_root,
            quarantine_dir=self.project_root / self.settings.quarantine_dir,
            confirmation_token=self.settings.confirmation_token,
            chunk_size=self.chunk_size,
            logger=self.logger,
        )
        self._total_files_scanned = 0
        self._total_duplicates_found = 0
        self._total_space_saved = 0
        self._total_files_skipped = 0
        self._total_scan_errors = 0
        self._last_manifest: Optional[Path] = None

    @property
    def last_manifest(self) -> Optional[Path]:
        return self._last_manifest

    def calculate_file_hash(self, file_path: Path) -> str:
        """Return a stable SHA-256 digest, or an empty string on read failure."""

        snapshot = self._snapshot_file(Path(file_path))
        return snapshot.sha256 if snapshot is not None else ""

    def find_duplicates(
        self,
        directories: Sequence[Path],
        file_extensions: Optional[Sequence[str]] = None,
    ) -> list[DuplicateGroup]:
        """Find exact duplicates beneath the supplied directories."""

        roots = self._normalize_roots(directories)
        extensions = (
            self.settings.model_extensions
            if file_extensions is None
            else self._optional_extensions(file_extensions)
        )
        self._reset_statistics()
        hash_to_files: dict[str, list[_FileSnapshot]] = defaultdict(list)
        seen_paths: set[Path] = set()
        seen_identities: set[tuple[int, int]] = set()
        excluded = {name.casefold() for name in self.settings.excluded_directories}
        for root in roots:
            try:
                candidates = root.rglob("*")
                for candidate in candidates:
                    lexical = candidate
                    if lexical.is_symlink():
                        self._total_files_skipped += 1
                        continue
                    try:
                        if not lexical.is_file():
                            continue
                        relative = lexical.relative_to(root)
                    except (OSError, ValueError):
                        self._total_scan_errors += 1
                        continue
                    if any(part.casefold() in excluded for part in relative.parts[:-1]):
                        self._total_files_skipped += 1
                        continue
                    if extensions is not None and lexical.suffix.casefold() not in extensions:
                        continue
                    try:
                        resolved = lexical.resolve()
                        resolved.relative_to(root)
                    except (OSError, ValueError):
                        self._total_files_skipped += 1
                        continue
                    if resolved in seen_paths:
                        continue
                    if len(seen_paths) >= self.settings.max_files:
                        raise RuntimeError(
                            f"Asset scan exceeded configured max_files={self.settings.max_files}"
                        )
                    seen_paths.add(resolved)
                    self._total_files_scanned += 1
                    snapshot = self._snapshot_file(resolved)
                    if snapshot is not None:
                        if (
                            snapshot.identity is not None
                            and snapshot.identity in seen_identities
                        ):
                            self._total_files_skipped += 1
                            continue
                        if snapshot.identity is not None:
                            seen_identities.add(snapshot.identity)
                        hash_to_files[snapshot.sha256].append(snapshot)
                    else:
                        self._total_scan_errors += 1
            except RuntimeError:
                raise
            except OSError as exc:
                self._total_scan_errors += 1
                self.logger.error("Unable to scan asset directory %s: %s", root, exc)

        duplicate_groups: list[DuplicateGroup] = []
        for file_hash, snapshots in sorted(hash_to_files.items()):
            if len(snapshots) < 2:
                continue
            snapshots.sort(key=lambda snapshot: str(snapshot.path).casefold())
            keep = self._select_keep_file(snapshots)
            files = [snapshot.path for snapshot in snapshots]
            total_size = sum(snapshot.size for snapshot in snapshots)
            duplicate_groups.append(
                DuplicateGroup(
                    file_hash=file_hash,
                    files=files,
                    total_size=total_size,
                    keep_file=keep.path,
                )
            )
            self._total_duplicates_found += len(files) - 1
            self._total_space_saved += total_size - keep.size
        return duplicate_groups

    def find_model_duplicates(
        self,
        model_dirs: Optional[Sequence[Path]] = None,
    ) -> list[DuplicateGroup]:
        """Find exact duplicate model artifacts."""

        directories = (
            [self.project_root / path for path in self.settings.model_directories]
            if model_dirs is None
            else model_dirs
        )
        return self.find_duplicates(directories, self.settings.model_extensions)

    def find_data_duplicates(
        self,
        data_dirs: Optional[Sequence[Path]] = None,
    ) -> list[DuplicateGroup]:
        """Find exact duplicate images using the shared image extension registry."""

        directories = (
            [self.project_root / path for path in self.settings.data_directories]
            if data_dirs is None
            else data_dirs
        )
        return self.find_duplicates(
            directories,
            tuple(get_configured_image_extensions()),
        )

    def remove_duplicates(
        self,
        duplicate_groups: Sequence[DuplicateGroup],
        dry_run: bool = True,
        *,
        confirmation: Optional[str] = None,
    ) -> tuple[int, int]:
        """Preview or quarantine every non-kept file after fresh hash verification."""

        if not isinstance(dry_run, bool):
            raise TypeError("dry_run must be a boolean")
        records = self._verified_removal_records(duplicate_groups)
        count = len(records)
        freed_space = sum(record.size for record in records)
        if dry_run or not records:
            return count, freed_space
        self._last_manifest = self.quarantine.quarantine(
            records,
            confirmation=confirmation,
        )
        return count, freed_space

    def restore_duplicates(
        self,
        manifest_path: str | Path | None = None,
        *,
        confirmation: Optional[str] = None,
    ) -> tuple[int, int]:
        """Restore a completed quarantine operation."""

        manifest = self._last_manifest if manifest_path is None else Path(manifest_path)
        if manifest is None:
            raise ValueError("No quarantine manifest is available for restoration")
        result = self.quarantine.restore(manifest, confirmation=confirmation)
        if manifest == self._last_manifest:
            self._last_manifest = None
        return result

    def get_statistics(self) -> dict[str, Any]:
        """Return statistics for the most recent scan."""

        return {
            "total_files_scanned": self._total_files_scanned,
            "total_duplicates_found": self._total_duplicates_found,
            "total_space_saved": self._total_space_saved,
            "total_space_saved_mb": self._total_space_saved / (1024 * 1024),
            "total_files_skipped": self._total_files_skipped,
            "total_scan_errors": self._total_scan_errors,
            "last_manifest": str(self._last_manifest) if self._last_manifest else None,
        }

    def _snapshot_file(self, file_path: Path) -> Optional[_FileSnapshot]:
        if file_path.is_symlink():
            self.logger.error("Refusing to hash symbolic link: %s", file_path)
            return None
        try:
            before = file_path.stat()
            if not file_path.is_file():
                raise OSError("path is not a regular file")
            digest = hash_file(file_path, self.chunk_size)
            after = file_path.stat()
            before_identity = (
                before.st_size,
                before.st_mtime_ns,
                getattr(before, "st_dev", None),
                getattr(before, "st_ino", None),
            )
            after_identity = (
                after.st_size,
                after.st_mtime_ns,
                getattr(after, "st_dev", None),
                getattr(after, "st_ino", None),
            )
            if before_identity != after_identity:
                raise OSError("file changed while hashing")
            return _FileSnapshot(
                path=file_path.resolve(),
                sha256=digest,
                size=after.st_size,
                mtime_ns=after.st_mtime_ns,
                identity=(
                    (int(after.st_dev), int(after.st_ino))
                    if getattr(after, "st_ino", 0)
                    else None
                ),
            )
        except (OSError, PermissionError) as exc:
            self.logger.error("Unable to hash asset %s: %s", file_path, exc)
            return None

    def _verified_removal_records(
        self,
        duplicate_groups: Sequence[DuplicateGroup],
    ) -> tuple[QuarantineRecord, ...]:
        if isinstance(duplicate_groups, (str, bytes)) or not isinstance(
            duplicate_groups,
            Sequence,
        ):
            raise TypeError("duplicate_groups must be a sequence")
        records: list[QuarantineRecord] = []
        seen_victims: set[Path] = set()
        for group_index, group in enumerate(duplicate_groups):
            if not isinstance(group, DuplicateGroup):
                raise TypeError(
                    f"duplicate_groups[{group_index}] must be a DuplicateGroup"
                )
            if (
                not isinstance(group.file_hash, str)
                or len(group.file_hash) != 64
                or any(character not in "0123456789abcdefABCDEF" for character in group.file_hash)
            ):
                raise ValueError(f"Duplicate group {group_index} has an invalid SHA-256")
            if isinstance(group.files, (str, bytes)) or not isinstance(
                group.files,
                Sequence,
            ):
                raise TypeError(f"Duplicate group {group_index} files must be a sequence")
            if len(group.files) < 2 or group.keep_file is None:
                raise ValueError(
                    f"Duplicate group {group_index} must contain files and a keep_file"
                )
            lexical_files = [Path(path).expanduser() for path in group.files]
            if any(path.is_symlink() for path in lexical_files):
                raise ValueError(
                    f"Duplicate group {group_index} contains a symbolic link"
                )
            files = [path.resolve() for path in lexical_files]
            if len(set(files)) != len(files):
                raise ValueError(f"Duplicate group {group_index} contains duplicate paths")
            keep_lexical = Path(group.keep_file).expanduser()
            if keep_lexical.is_symlink():
                raise ValueError(f"Duplicate group {group_index} keep_file is a symbolic link")
            keep_file = keep_lexical.resolve()
            if keep_file not in files:
                raise ValueError(
                    f"Duplicate group {group_index} keep_file is not in the group"
                )
            snapshots: dict[Path, _FileSnapshot] = {}
            identities: set[tuple[int, int]] = set()
            for path in files:
                self._ensure_within_project(path)
                snapshot = self._snapshot_file(path)
                if snapshot is None:
                    raise RuntimeError(f"Unable to verify duplicate asset: {path}")
                if snapshot.sha256.casefold() != group.file_hash.casefold():
                    raise RuntimeError(f"Duplicate asset content changed: {path}")
                if snapshot.identity is not None and snapshot.identity in identities:
                    raise ValueError(
                        f"Duplicate group {group_index} contains hard-link aliases"
                    )
                if snapshot.identity is not None:
                    identities.add(snapshot.identity)
                snapshots[path] = snapshot
            actual_total = sum(snapshot.size for snapshot in snapshots.values())
            if group.total_size != actual_total:
                raise RuntimeError(
                    f"Duplicate group {group_index} total_size no longer matches"
                )
            for path in files:
                if path == keep_file:
                    continue
                if path in seen_victims:
                    raise ValueError(f"Duplicate asset appears in multiple groups: {path}")
                seen_victims.add(path)
                snapshot = snapshots[path]
                records.append(
                    QuarantineRecord(
                        source=path,
                        sha256=snapshot.sha256,
                        size=snapshot.size,
                    )
                )
        return tuple(records)

    def _normalize_roots(self, directories: Sequence[Path]) -> tuple[Path, ...]:
        if isinstance(directories, (str, bytes)) or not isinstance(
            directories,
            Sequence,
        ):
            raise TypeError("directories must be a sequence of paths")
        roots: list[Path] = []
        for value in directories:
            try:
                path = Path(value).expanduser().resolve()
            except (OSError, TypeError, ValueError) as exc:
                self.logger.warning("Invalid asset scan path %r: %s", value, exc)
                continue
            if not path.exists():
                self.logger.warning("Asset scan directory does not exist: %s", path)
                continue
            if not path.is_dir():
                self.logger.warning("Asset scan path is not a directory: %s", path)
                continue
            if path not in roots:
                roots.append(path)
        return tuple(sorted(roots, key=lambda path: str(path).casefold()))

    def _select_keep_file(self, snapshots: Sequence[_FileSnapshot]) -> _FileSnapshot:
        if self.settings.keep_policy == "newest":
            return min(
                snapshots,
                key=lambda snapshot: (
                    -snapshot.mtime_ns,
                    str(snapshot.path).casefold(),
                ),
            )
        if self.settings.keep_policy == "oldest":
            return min(
                snapshots,
                key=lambda snapshot: (
                    snapshot.mtime_ns,
                    str(snapshot.path).casefold(),
                ),
            )
        return min(snapshots, key=lambda snapshot: str(snapshot.path).casefold())

    def _ensure_within_project(self, path: Path) -> None:
        try:
            path.resolve().relative_to(self.project_root)
        except ValueError as exc:
            raise ValueError(
                f"Duplicate asset must stay within the project boundary: {path}"
            ) from exc

    def _optional_extensions(
        self,
        file_extensions: Sequence[str],
    ) -> Optional[tuple[str, ...]]:
        values = tuple(file_extensions)
        if not values:
            return None
        return normalize_extensions(values, "file_extensions")

    def _reset_statistics(self) -> None:
        self._total_files_scanned = 0
        self._total_duplicates_found = 0
        self._total_space_saved = 0
        self._total_files_skipped = 0
        self._total_scan_errors = 0

    @staticmethod
    def _positive_integer(value: Any, name: str) -> int:
        if isinstance(value, bool):
            raise ValueError(f"{name} must be a positive integer")
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be a positive integer") from exc
        if not number.is_integer() or number <= 0:
            raise ValueError(f"{name} must be a positive integer")
        return int(number)


def create_asset_deduplicator(
    logger: Optional[logging.Logger] = None,
    chunk_size: Optional[int] = None,
    *,
    config: Any = None,
    project_root: str | Path | None = None,
) -> AssetDeduplicator:
    """Create an exact-content asset deduplicator."""

    return AssetDeduplicator(
        logger,
        chunk_size,
        config=config,
        project_root=project_root,
    )


__all__ = [
    "AssetDeduplicator",
    "DuplicateGroup",
    "create_asset_deduplicator",
]
