#!/usr/bin/env python3
"""Conservative cleanup for explicitly migrated utility modules."""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from yolov8.utils.common.file import atomic_write
from yolov8.utils.common.hashing import hash_file
from yolov8.utils.data.duplicate_cleanup_analysis import (
    CandidateAssessment,
    assess_candidates,
)
from yolov8.utils.data.duplicate_cleanup_config import DuplicateCleanupSettings


class DuplicateFilesCleaner:
    """Remove only pinned, unreferenced modules with verified backups."""

    def __init__(
        self,
        *,
        project_root: str | Path | None = None,
        utils_dir: str | Path | None = None,
        config: Any = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.settings = DuplicateCleanupSettings.from_config(config)
        root_value = project_root if project_root is not None else self.settings.project_root
        self.project_root = Path(root_value).expanduser().resolve()
        utils_value = utils_dir if utils_dir is not None else self.settings.utils_dir
        candidate_utils = Path(utils_value).expanduser()
        self.utils_dir = (
            candidate_utils.resolve()
            if candidate_utils.is_absolute()
            else (self.project_root / candidate_utils).resolve()
        )
        self.logger = logger if logger is not None else logging.getLogger(__name__)
        self._ensure_within_project(self.utils_dir, "utils_dir")
        self._verified_backups: dict[Path, Path] = {}

    @property
    def duplicate_groups(self) -> Dict[str, List[str]]:
        """Compatibility view of configured source candidates."""

        grouped: dict[str, list[str]] = defaultdict(list)
        for candidate in self.settings.candidates:
            grouped[candidate.group].append(candidate.source)
        return dict(grouped)

    @property
    def keep_files(self) -> set[str]:
        """Compatibility view of immutable protected module names."""

        return {"__init__.py", "cleanup_duplicates.py"}

    def analyze_plan(self) -> tuple[CandidateAssessment, ...]:
        """Return an evidence-rich assessment for every configured candidate."""

        return assess_candidates(
            self.settings,
            project_root=self.project_root,
            utils_dir=self.utils_dir,
            logger=self.logger,
        )

    def analyze_duplicates(self) -> Dict[str, List[str]]:
        """Return only candidates that satisfy every removal precondition."""

        grouped: dict[str, list[str]] = defaultdict(list)
        assessments = self.analyze_plan()
        for assessment in assessments:
            if assessment.ready:
                grouped[assessment.candidate.group].append(assessment.candidate.source)
            else:
                self.logger.info(
                    "Skipping %s: %s",
                    assessment.candidate.source,
                    assessment.reason,
                )
        ready_count = sum(len(files) for files in grouped.values())
        self.logger.info(
            "Duplicate cleanup analysis complete: %d configured, %d ready",
            len(assessments),
            ready_count,
        )
        return dict(grouped)

    def backup_files(self, backup_dir: str | Path | None = None) -> Path:
        """Copy and verify all currently removable files into a unique backup."""

        ready = [assessment for assessment in self.analyze_plan() if assessment.ready]
        if not ready:
            raise RuntimeError("No verified duplicate candidates are ready for backup")
        base = self._resolve_output_path(
            backup_dir if backup_dir is not None else self.settings.backup_dir,
            "backup_dir",
        )
        destination = base / f"cleanup-{uuid4().hex}"
        destination.mkdir(parents=True, exist_ok=False)
        verified: dict[Path, Path] = {}
        manifest_records: list[dict[str, str]] = []
        for assessment in ready:
            source = assessment.source_path
            relative = source.relative_to(self.utils_dir)
            backup_path = destination / relative
            backup_path.parent.mkdir(parents=True, exist_ok=True)
            backup_path.write_bytes(source.read_bytes())
            digest = hash_file(backup_path)
            if digest != assessment.candidate.source_sha256:
                raise OSError(f"Backup checksum mismatch: {backup_path}")
            verified[source] = backup_path
            manifest_records.append(
                {
                    "source": str(source),
                    "backup": str(backup_path),
                    "replacement": str(assessment.replacement_path),
                    "sha256": digest,
                }
            )
        manifest = json.dumps(
            {"schema_version": 1, "files": manifest_records},
            ensure_ascii=False,
            indent=2,
        )
        manifest_path = destination / "manifest.json"
        if not atomic_write(manifest_path, manifest + "\n", encoding="utf-8"):
            raise OSError(f"Unable to write backup manifest: {manifest_path}")
        self._verified_backups = verified
        self.logger.info("Verified duplicate cleanup backup: %s", destination)
        return destination

    def remove_duplicates(
        self,
        dry_run: bool = True,
        *,
        confirmation: Optional[str] = None,
    ) -> Dict[str, int]:
        """Preview or atomically move verified candidates into their backups."""

        if not isinstance(dry_run, bool):
            raise TypeError("dry_run must be a boolean")
        assessments = self.analyze_plan()
        ready = [assessment for assessment in assessments if assessment.ready]
        stats = self._group_counts(ready)
        if dry_run:
            return stats
        if confirmation != self.settings.confirmation_token:
            raise PermissionError("Duplicate cleanup confirmation token is invalid")
        if self._verified_backups and len(ready) != len(self._verified_backups):
            raise RuntimeError("Cleanup state changed after backup verification")
        if not ready:
            return stats

        self._validate_verified_backups(ready)
        moved: list[tuple[Path, Path]] = []
        try:
            for assessment in ready:
                source = assessment.source_path
                backup_path = self._verified_backups[source]
                source.replace(backup_path)
                moved.append((source, backup_path))
        except OSError as exc:
            rollback_errors: list[OSError] = []
            for source, backup_path in reversed(moved):
                try:
                    backup_path.replace(source)
                except OSError as rollback_exc:
                    rollback_errors.append(rollback_exc)
            if rollback_errors:
                raise RuntimeError("Duplicate cleanup failed and rollback was incomplete") from exc
            raise OSError("Duplicate cleanup failed; moved files were restored") from exc
        self.logger.info("Removed %d verified duplicate modules", sum(stats.values()))
        return stats

    def generate_migration_guide(
        self,
        output_file: str | Path | None = None,
    ) -> Path:
        """Write an evidence-based migration report for configured candidates."""

        destination = self._resolve_output_path(
            output_file if output_file is not None else self.settings.guide_path,
            "output_file",
        )
        assessments = self.analyze_plan()
        lines = [
            "# Utility Module Migration Report",
            "",
            "This report lists explicit cleanup candidates and their verified status.",
            "",
        ]
        for assessment in assessments:
            candidate = assessment.candidate
            lines.extend(
                [
                    f"## {candidate.group}: `{candidate.source}`",
                    "",
                    f"- Replacement: `{candidate.replacement}`",
                    f"- Status: `{assessment.status}`",
                    f"- Evidence: {assessment.reason}",
                    "",
                ]
            )
        if not assessments:
            lines.extend(["No cleanup candidates are configured.", ""])
        content = "\n".join(lines)
        if not atomic_write(destination, content, encoding="utf-8"):
            raise OSError(f"Unable to write migration report: {destination}")
        return destination

    def run_cleanup(
        self,
        backup: bool = True,
        dry_run: bool = True,
        *,
        confirmation: Optional[str] = None,
    ) -> dict[str, Any]:
        """Run a side-effect-free preview or a backed-up cleanup transaction."""

        if not isinstance(backup, bool) or not isinstance(dry_run, bool):
            raise TypeError("backup and dry_run must be booleans")
        assessments = self.analyze_plan()
        ready = [assessment for assessment in assessments if assessment.ready]
        result: dict[str, Any] = {
            "status": "preview" if dry_run else "completed",
            "configured": len(assessments),
            "ready": len(ready),
            "blocked": len(assessments) - len(ready),
            "groups": self._group_counts(ready),
            "backup_dir": "",
            "guide_path": "",
        }
        if dry_run or not ready:
            return result
        if not backup:
            raise ValueError("Executable duplicate cleanup requires a verified backup")
        backup_path = self.backup_files()
        guide_path = self.generate_migration_guide()
        result["groups"] = self.remove_duplicates(
            dry_run=False,
            confirmation=confirmation,
        )
        result["backup_dir"] = str(backup_path)
        result["guide_path"] = str(guide_path)
        return result

    def _validate_verified_backups(
        self,
        ready: list[CandidateAssessment],
    ) -> None:
        expected_sources = {assessment.source_path for assessment in ready}
        if set(self._verified_backups) != expected_sources:
            raise RuntimeError("A verified backup is required for every cleanup candidate")
        for assessment in ready:
            source = assessment.source_path
            backup_path = self._verified_backups[source]
            if not backup_path.is_file() or backup_path.is_symlink():
                raise RuntimeError(f"Verified backup is unavailable: {backup_path}")
            expected = assessment.candidate.source_sha256
            if hash_file(source) != expected or hash_file(backup_path) != expected:
                raise RuntimeError(f"Source or backup changed after verification: {source}")

    def _resolve_output_path(self, value: str | Path, name: str) -> Path:
        if not isinstance(value, (str, Path)) or not str(value).strip():
            raise ValueError(f"{name} must be a non-empty path")
        path = Path(value).expanduser()
        resolved = path.resolve() if path.is_absolute() else (self.project_root / path).resolve()
        self._ensure_within_project(resolved, name)
        return resolved

    def _ensure_within_project(self, path: Path, name: str) -> None:
        try:
            path.relative_to(self.project_root)
        except ValueError as exc:
            raise ValueError(f"{name} must stay inside project_root") from exc

    @staticmethod
    def _group_counts(
        assessments: list[CandidateAssessment],
    ) -> Dict[str, int]:
        counts: dict[str, int] = defaultdict(int)
        for assessment in assessments:
            counts[assessment.candidate.group] += 1
        return dict(counts)


def main(argv: Optional[list[str]] = None) -> int:
    """Command-line entry point."""

    parser = argparse.ArgumentParser(description="Safely clean explicit utility migrations")
    parser.add_argument("--execute", action="store_true", help="apply verified cleanup")
    parser.add_argument("--analyze-only", action="store_true", help="print analysis only")
    parser.add_argument("--confirm", default="", help="configured execution confirmation token")
    args = parser.parse_args(argv)
    cleaner = DuplicateFilesCleaner()
    if args.analyze_only:
        result: Any = cleaner.analyze_duplicates()
    else:
        result = cleaner.run_cleanup(
            backup=True,
            dry_run=not args.execute,
            confirmation=args.confirm or None,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
