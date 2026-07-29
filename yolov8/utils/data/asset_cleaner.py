"""Sandboxed, configuration-driven cleanup for generated project assets."""

from __future__ import annotations

import logging
import math
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from yolov8.utils.common.standardized_logger import get_logger
from yolov8.utils.data.asset_cleaner_config import AssetCleanerSettings


@dataclass(frozen=True, slots=True)
class CleanupRule:
    """One retention rule rooted below the project directory."""

    name: str
    path: Path
    pattern: str
    max_age_days: float | None = None
    max_size_mb: float | None = None
    max_count: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Cleanup rule name must be non-empty")
        if not isinstance(self.path, Path):
            object.__setattr__(self, "path", Path(self.path))
        if not isinstance(self.pattern, str) or not self.pattern.strip():
            raise ValueError("Cleanup rule pattern must be non-empty")
        if ".." in Path(self.pattern).parts:
            raise ValueError("Cleanup rule pattern cannot traverse parent directories")
        for name in ("max_age_days", "max_size_mb"):
            value = getattr(self, name)
            if value is None:
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) <= 0
            ):
                raise ValueError(f"{name} must be a positive finite number or null")
        if self.max_count is not None and (
            isinstance(self.max_count, bool)
            or not isinstance(self.max_count, int)
            or self.max_count <= 0
        ):
            raise ValueError("max_count must be a positive integer or null")
        if (
            self.max_age_days is None
            and self.max_size_mb is None
            and self.max_count is None
        ):
            raise ValueError("Cleanup rule must define at least one retention limit")


@dataclass(frozen=True, slots=True)
class _FileRecord:
    path: Path
    size: int
    modified_at: float


class AssetCleaner:
    """Preview or remove generated assets without escaping the project sandbox."""

    def __init__(
        self,
        logger=None,
        *,
        config: Any = None,
        base_dir: str | Path | None = None,
        rules: list[CleanupRule] | tuple[CleanupRule, ...] | None = None,
    ) -> None:
        self.logger = logger if logger is not None else get_logger(__name__)
        self.settings = AssetCleanerSettings.from_config(config)
        self.base_dir = self._resolve_base_dir(base_dir)
        configured_rules = [
            CleanupRule(
                name=rule.name,
                path=Path(rule.path),
                pattern=rule.pattern,
                max_age_days=rule.max_age_days,
                max_size_mb=rule.max_size_mb,
                max_count=rule.max_count,
            )
            for rule in self.settings.rules
        ]
        self.rules: list[CleanupRule] = []
        for rule in configured_rules if rules is None else rules:
            self.add_rule(rule)
        self._lock = threading.RLock()
        self.reset_statistics()

    @staticmethod
    def _resolve_base_dir(base_dir: str | Path | None) -> Path:
        if base_dir is None:
            from yolov8.utils.path import get_path_helper

            base_dir = get_path_helper().base_dir
        resolved = Path(base_dir).expanduser().resolve()
        if not resolved.exists() or not resolved.is_dir():
            raise ValueError(f"Asset cleaner base directory is invalid: {resolved}")
        return resolved

    def _resolve_sandbox_directory(
        self,
        path: str | Path,
        *,
        must_exist: bool,
    ) -> Path:
        candidate = Path(path).expanduser()
        if not candidate.is_absolute():
            candidate = self.base_dir / candidate
        resolved = candidate.resolve(strict=must_exist)
        if resolved == self.base_dir or not resolved.is_relative_to(self.base_dir):
            self.logger.critical(
                "Asset cleaner blocked sandbox escape: %s (base=%s)",
                resolved,
                self.base_dir,
            )
            raise PermissionError(f"Asset cleaner sandbox violation: {resolved}")
        if must_exist and not resolved.is_dir():
            raise NotADirectoryError(f"Cleanup target is not a directory: {resolved}")
        return resolved

    def add_rule(self, rule: CleanupRule) -> None:
        if not isinstance(rule, CleanupRule):
            raise TypeError("rule must be a CleanupRule")
        target = self._resolve_sandbox_directory(rule.path, must_exist=False)
        normalized = CleanupRule(
            name=rule.name.strip(),
            path=target,
            pattern=rule.pattern.strip(),
            max_age_days=rule.max_age_days,
            max_size_mb=rule.max_size_mb,
            max_count=rule.max_count,
        )
        if any(existing.name == normalized.name for existing in self.rules):
            raise ValueError(f"Duplicate cleanup rule name: {normalized.name}")
        self.rules.append(normalized)

    def _scan_files(
        self,
        target: Path,
        pattern: str,
    ) -> tuple[list[_FileRecord], list[dict[str, str]]]:
        records: list[_FileRecord] = []
        errors: list[dict[str, str]] = []
        try:
            candidates = target.rglob(pattern)
            for candidate in candidates:
                try:
                    if candidate.is_symlink() or not candidate.is_file():
                        continue
                    resolved = candidate.resolve(strict=True)
                    if not resolved.is_relative_to(target):
                        raise PermissionError("matched file escaped cleanup target")
                    file_stat = resolved.stat()
                    records.append(
                        _FileRecord(
                            path=resolved,
                            size=int(file_stat.st_size),
                            modified_at=float(file_stat.st_mtime),
                        )
                    )
                except (OSError, PermissionError, ValueError) as exc:
                    errors.append({"path": str(candidate), "error": str(exc)})
        except (OSError, ValueError) as exc:
            errors.append({"path": str(target), "error": str(exc)})
        records.sort(key=lambda record: (-record.modified_at, str(record.path)))
        return records, errors

    @staticmethod
    def _select_candidates(
        records: list[_FileRecord],
        rule: CleanupRule,
        now: float,
    ) -> dict[Path, list[str]]:
        selected: dict[Path, list[str]] = {}

        if rule.max_age_days is not None:
            maximum_age_seconds = float(rule.max_age_days) * 86400.0
            for record in records:
                if now - record.modified_at > maximum_age_seconds:
                    selected.setdefault(record.path, []).append("age")

        remaining = [record for record in records if record.path not in selected]
        if rule.max_count is not None:
            for record in remaining[rule.max_count :]:
                selected.setdefault(record.path, []).append("count")

        remaining = [record for record in remaining if record.path not in selected]
        if rule.max_size_mb is not None:
            maximum_size = float(rule.max_size_mb) * 1024.0 * 1024.0
            retained_size = 0
            for record in remaining:
                if retained_size + record.size > maximum_size:
                    selected.setdefault(record.path, []).append("size")
                else:
                    retained_size += record.size
        return selected

    def _delete_file(self, record: _FileRecord, target: Path) -> None:
        if record.path.is_symlink():
            raise PermissionError("refusing to delete a symbolic link")
        resolved = record.path.resolve(strict=True)
        if resolved != record.path or not resolved.is_relative_to(target):
            raise PermissionError("file changed or escaped cleanup target")
        resolved.unlink()

    def clean_by_rule(
        self,
        rule: CleanupRule,
        dry_run: bool = True,
    ) -> dict[str, Any]:
        if not isinstance(dry_run, bool):
            raise TypeError("dry_run must be boolean")
        if not isinstance(rule, CleanupRule):
            raise TypeError("rule must be a CleanupRule")
        with self._lock:
            target = self._resolve_sandbox_directory(rule.path, must_exist=False)
            result: dict[str, Any] = {
                "rule_name": rule.name,
                "dry_run": dry_run,
                "files_scanned": 0,
                "files_planned": 0,
                "files_deleted": 0,
                "files_failed": 0,
                "space_reclaimable": 0,
                "space_freed": 0,
                "files": [],
                "errors": [],
            }
            if not target.exists():
                return result
            if not target.is_dir():
                raise NotADirectoryError(f"Cleanup target is not a directory: {target}")

            records, scan_errors = self._scan_files(target, rule.pattern)
            selected = self._select_candidates(records, rule, time.time())
            selected_records = [
                record for record in reversed(records) if record.path in selected
            ]
            result["files_scanned"] = len(records)
            result["files_planned"] = len(selected_records)
            result["space_reclaimable"] = sum(
                record.size for record in selected_records
            )
            result["files"] = [
                {
                    "path": str(record.path),
                    "size": record.size,
                    "reasons": selected[record.path],
                }
                for record in selected_records
            ]
            result["errors"].extend(scan_errors)

            if not dry_run:
                for record in selected_records:
                    try:
                        self._delete_file(record, target)
                    except (OSError, PermissionError, ValueError) as exc:
                        result["files_failed"] += 1
                        result["errors"].append(
                            {"path": str(record.path), "error": str(exc)}
                        )
                        self.logger.error("Failed to delete asset %s: %s", record.path, exc)
                    else:
                        result["files_deleted"] += 1
                        result["space_freed"] += record.size
                        self.logger.info("Deleted asset: %s", record.path)

            self._record_cleanup_result(result)
            return result

    def clean_by_rules(self, dry_run: bool = True) -> dict[str, Any]:
        if not isinstance(dry_run, bool):
            raise TypeError("dry_run must be boolean")
        rule_results = [
            self.clean_by_rule(rule, dry_run=dry_run) for rule in self.rules
        ]
        return {
            "dry_run": dry_run,
            "rules": rule_results,
            "total_files_scanned": sum(
                result["files_scanned"] for result in rule_results
            ),
            "total_files_planned": sum(
                result["files_planned"] for result in rule_results
            ),
            "total_files_deleted": sum(
                result["files_deleted"] for result in rule_results
            ),
            "total_files_failed": sum(
                result["files_failed"] for result in rule_results
            ),
            "total_space_reclaimable": sum(
                result["space_reclaimable"] for result in rule_results
            ),
            "total_space_freed": sum(
                result["space_freed"] for result in rule_results
            ),
        }

    def clean_old_experiments(
        self,
        experiments_dir: Path,
        keep_count: int = 10,
        dry_run: bool = True,
    ) -> dict[str, Any]:
        if (
            isinstance(keep_count, bool)
            or not isinstance(keep_count, int)
            or keep_count < 0
        ):
            raise ValueError("keep_count must be a non-negative integer")
        if not isinstance(dry_run, bool):
            raise TypeError("dry_run must be boolean")
        with self._lock:
            target = self._resolve_sandbox_directory(
                experiments_dir,
                must_exist=False,
            )
            result: dict[str, Any] = {
                "dry_run": dry_run,
                "experiments_scanned": 0,
                "experiments_planned": 0,
                "experiments_deleted": 0,
                "experiments_failed": 0,
                "space_reclaimable": 0,
                "space_freed": 0,
                "experiments": [],
                "errors": [],
            }
            if not target.exists():
                return result
            if not target.is_dir():
                raise NotADirectoryError(f"Experiment target is not a directory: {target}")

            experiments: list[dict[str, Any]] = []
            for candidate in target.iterdir():
                try:
                    if candidate.is_symlink() or not candidate.is_dir():
                        continue
                    resolved = candidate.resolve(strict=True)
                    if not resolved.is_relative_to(target):
                        raise PermissionError("experiment escaped cleanup target")
                    stat_result = resolved.stat()
                    experiments.append(
                        {
                            "path": resolved,
                            "mtime": float(stat_result.st_mtime),
                            "size": self._get_dir_size_fallback(resolved),
                        }
                    )
                except (OSError, PermissionError, ValueError) as exc:
                    result["errors"].append(
                        {"path": str(candidate), "error": str(exc)}
                    )
            experiments.sort(
                key=lambda item: (-item["mtime"], str(item["path"]))
            )
            to_delete = experiments[keep_count:]
            result["experiments_scanned"] = len(experiments)
            result["experiments_planned"] = len(to_delete)
            result["space_reclaimable"] = sum(
                experiment["size"] for experiment in to_delete
            )
            result["experiments"] = [
                {
                    "path": str(experiment["path"]),
                    "size": experiment["size"],
                }
                for experiment in reversed(to_delete)
            ]

            if not dry_run:
                for experiment in reversed(to_delete):
                    path = experiment["path"]
                    try:
                        if path.is_symlink():
                            raise PermissionError(
                                "refusing to delete a symbolic link"
                            )
                        resolved = path.resolve(strict=True)
                        if resolved != path or not resolved.is_relative_to(target):
                            raise PermissionError(
                                "experiment changed or escaped cleanup target"
                            )
                        shutil.rmtree(resolved)
                    except (OSError, PermissionError, ValueError) as exc:
                        result["experiments_failed"] += 1
                        result["errors"].append(
                            {"path": str(path), "error": str(exc)}
                        )
                        self.logger.error(
                            "Failed to delete experiment %s: %s",
                            path,
                            exc,
                        )
                    else:
                        result["experiments_deleted"] += 1
                        result["space_freed"] += experiment["size"]
                        self.logger.info("Deleted experiment: %s", path)

            self._record_experiment_result(result)
            return result

    def _get_dir_size_fallback(self, directory: Path) -> int:
        target = self._resolve_sandbox_directory(directory, must_exist=True)
        total_size = 0
        for candidate in target.rglob("*"):
            try:
                if candidate.is_symlink() or not candidate.is_file():
                    continue
                resolved = candidate.resolve(strict=True)
                if not resolved.is_relative_to(target):
                    continue
                total_size += int(resolved.stat().st_size)
            except (OSError, PermissionError, ValueError) as exc:
                self.logger.debug("Asset size scan failed for %s: %s", candidate, exc)
        return total_size

    def _archive_assets_fallback(
        self,
        source_dir: Path,
        archive_path: Path,
        compression: str = "zip",
    ) -> bool:
        normalized_format = str(compression).strip().lower()
        if normalized_format not in self.settings.allowed_archive_formats:
            self.logger.error("Archive format is not allowed: %s", compression)
            return False
        try:
            source = self._resolve_sandbox_directory(source_dir, must_exist=True)
            destination = Path(archive_path).expanduser()
            if not destination.is_absolute():
                destination = self.base_dir / destination
            destination = destination.resolve(strict=False)
            if (
                destination == self.base_dir
                or not destination.is_relative_to(self.base_dir)
                or destination.is_relative_to(source)
            ):
                raise PermissionError(
                    f"Archive destination violates sandbox rules: {destination}"
                )
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists() and not self.settings.archive_overwrite:
                self.logger.error("Archive already exists: %s", destination)
                return False
            archive_base = destination.with_suffix("")
            expected_path = Path(
                shutil.make_archive(
                    str(archive_base),
                    normalized_format,
                    root_dir=str(source),
                )
            ).resolve()
            if expected_path != destination:
                if destination.exists():
                    destination.unlink()
                expected_path.replace(destination)
            self.logger.info("Archived assets: %s -> %s", source, destination)
            return True
        except (OSError, PermissionError, ValueError) as exc:
            self.logger.error("Asset archive failed: %s", exc)
            return False

    def _record_cleanup_result(self, result: dict[str, Any]) -> None:
        self._cleanup_runs += 1
        self._total_files_planned += int(result["files_planned"])
        self._total_files_deleted += int(result["files_deleted"])
        self._total_files_failed += int(result["files_failed"])
        self._total_space_reclaimable += int(result["space_reclaimable"])
        self._total_space_freed += int(result["space_freed"])

    def _record_experiment_result(self, result: dict[str, Any]) -> None:
        self._experiment_runs += 1
        self._total_experiments_planned += int(result["experiments_planned"])
        self._total_experiments_deleted += int(result["experiments_deleted"])
        self._total_experiments_failed += int(result["experiments_failed"])
        self._total_space_reclaimable += int(result["space_reclaimable"])
        self._total_space_freed += int(result["space_freed"])

    def get_statistics(self) -> dict[str, int]:
        with self._lock:
            return {
                "cleanup_runs": self._cleanup_runs,
                "experiment_runs": self._experiment_runs,
                "total_files_planned": self._total_files_planned,
                "total_files_deleted": self._total_files_deleted,
                "total_files_failed": self._total_files_failed,
                "total_experiments_planned": self._total_experiments_planned,
                "total_experiments_deleted": self._total_experiments_deleted,
                "total_experiments_failed": self._total_experiments_failed,
                "total_space_reclaimable": self._total_space_reclaimable,
                "total_space_freed": self._total_space_freed,
            }

    def reset_statistics(self) -> None:
        with getattr(self, "_lock", threading.RLock()):
            self._cleanup_runs = 0
            self._experiment_runs = 0
            self._total_files_planned = 0
            self._total_files_deleted = 0
            self._total_files_failed = 0
            self._total_experiments_planned = 0
            self._total_experiments_deleted = 0
            self._total_experiments_failed = 0
            self._total_space_reclaimable = 0
            self._total_space_freed = 0


def create_asset_cleaner(
    logger: logging.Logger | None = None,
    *,
    config: Any = None,
    base_dir: str | Path | None = None,
) -> AssetCleaner:
    """Create a configured asset cleaner."""
    return AssetCleaner(logger, config=config, base_dir=base_dir)


__all__ = ["AssetCleaner", "CleanupRule", "create_asset_cleaner"]
