"""Evidence collection for utility-module cleanup candidates."""

from __future__ import annotations

import ast
import logging
from dataclasses import dataclass
from pathlib import Path

from yolov8.utils.common.hashing import hash_file
from yolov8.utils.data.duplicate_cleanup_config import (
    CleanupCandidate,
    DuplicateCleanupSettings,
)


@dataclass(frozen=True, slots=True)
class CandidateAssessment:
    candidate: CleanupCandidate
    source_path: Path
    replacement_path: Path
    status: str
    reason: str
    references: tuple[str, ...] = ()

    @property
    def ready(self) -> bool:
        return self.status == "ready"


def assess_candidates(
    settings: DuplicateCleanupSettings,
    *,
    project_root: Path,
    utils_dir: Path,
    logger: logging.Logger,
) -> tuple[CandidateAssessment, ...]:
    """Assess candidates without mutating the filesystem."""

    assessments: list[CandidateAssessment] = []
    for candidate in settings.candidates:
        source = utils_dir / candidate.source
        replacement = utils_dir / candidate.replacement
        boundary_error = _boundary_error(utils_dir, source, replacement)
        if boundary_error is not None:
            assessments.append(
                _assessment(candidate, source, replacement, "unsafe", boundary_error)
            )
            continue
        if not source.exists():
            assessments.append(
                _assessment(candidate, source, replacement, "missing", "source file does not exist")
            )
            continue
        if source.is_symlink() or not source.is_file():
            assessments.append(
                _assessment(candidate, source, replacement, "unsafe", "source is not a regular file")
            )
            continue
        if replacement.is_symlink() or not replacement.is_file():
            assessments.append(
                _assessment(
                    candidate,
                    source,
                    replacement,
                    "blocked",
                    "replacement module is unavailable",
                )
            )
            continue
        try:
            digest = hash_file(source)
        except OSError as exc:
            assessments.append(
                _assessment(candidate, source, replacement, "blocked", f"hash failed: {exc}")
            )
            continue
        if digest != candidate.source_sha256:
            assessments.append(
                _assessment(
                    candidate,
                    source,
                    replacement,
                    "changed",
                    "source SHA-256 does not match the approved digest",
                )
            )
            continue
        references = find_import_references(
            settings,
            project_root=project_root,
            source_path=source,
        )
        if references:
            assessments.append(
                CandidateAssessment(
                    candidate,
                    source,
                    replacement,
                    "referenced",
                    f"{len(references)} import reference(s) remain",
                    references,
                )
            )
            continue
        assessments.append(
            _assessment(
                candidate,
                source,
                replacement,
                "ready",
                "replacement exists, source digest is pinned, and no imports remain",
            )
        )
    logger.debug("Assessed %d duplicate cleanup candidates", len(assessments))
    return tuple(assessments)


def find_import_references(
    settings: DuplicateCleanupSettings,
    *,
    project_root: Path,
    source_path: Path,
) -> tuple[str, ...]:
    """Find static and literal imports of a candidate module."""

    module_name = _module_name(project_root, source_path)
    references: list[str] = []
    for path in _python_files(settings, project_root):
        if path.resolve() == source_path:
            continue
        relative = path.relative_to(project_root).as_posix()
        try:
            text = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError):
            references.append(f"{relative}:unreadable")
            continue
        try:
            tree = ast.parse(text, filename=str(path))
        except SyntaxError:
            if module_name in text:
                references.append(f"{relative}:syntax-error")
            continue
        package = _module_name(project_root, path.parent / "__init__.py")
        if _tree_imports_module(tree, module_name, package):
            references.append(relative)
    return tuple(sorted(set(references)))


def _python_files(
    settings: DuplicateCleanupSettings,
    project_root: Path,
) -> tuple[Path, ...]:
    files: set[Path] = set()
    excluded = set(settings.excluded_directories)
    for relative_root in settings.scan_roots:
        root = (project_root / relative_root).resolve()
        try:
            root.relative_to(project_root)
        except ValueError:
            continue
        if root.is_file() and root.suffix == ".py":
            files.add(root)
        elif root.is_dir():
            for path in root.rglob("*.py"):
                if not any(part in excluded for part in path.relative_to(root).parts):
                    files.add(path)
    return tuple(sorted(files, key=lambda path: path.as_posix()))


def _tree_imports_module(tree: ast.AST, module_name: str, package: str) -> bool:
    parent, _, leaf = module_name.rpartition(".")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(
            alias.name == module_name or alias.name.startswith(f"{module_name}.")
            for alias in node.names
        ):
            return True
        if isinstance(node, ast.ImportFrom):
            imported_module = _resolved_import_module(node, package)
            if imported_module == module_name or imported_module.startswith(f"{module_name}."):
                return True
            if imported_module == parent and any(alias.name == leaf for alias in node.names):
                return True
        if isinstance(node, ast.Constant) and node.value == module_name:
            return True
    return False


def _resolved_import_module(node: ast.ImportFrom, package: str) -> str:
    module = node.module or ""
    if node.level == 0:
        return module
    package_parts = package.split(".") if package else []
    keep = max(0, len(package_parts) - node.level + 1)
    prefix = package_parts[:keep]
    if module:
        prefix.extend(module.split("."))
    return ".".join(prefix)


def _module_name(project_root: Path, path: Path) -> str:
    relative = path.resolve().relative_to(project_root.resolve())
    parts = list(relative.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _boundary_error(utils_dir: Path, source: Path, replacement: Path) -> str | None:
    try:
        source.resolve().relative_to(utils_dir.resolve())
        replacement.resolve().relative_to(utils_dir.resolve())
    except ValueError:
        return "candidate path escapes utils_dir"
    if source.resolve() == replacement.resolve():
        return "source and replacement resolve to the same path"
    return None


def _assessment(
    candidate: CleanupCandidate,
    source: Path,
    replacement: Path,
    status: str,
    reason: str,
) -> CandidateAssessment:
    return CandidateAssessment(candidate, source, replacement, status, reason)


__all__ = [
    "CandidateAssessment",
    "assess_candidates",
    "find_import_references",
]
