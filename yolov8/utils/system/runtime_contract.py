"""Canonical Python and dependency-manifest contract for runtime diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
import sys
from typing import Sequence

from packaging.markers import default_environment
from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version


PROJECT_DISTRIBUTION = "yolov8-industrial"
FALLBACK_PYTHON_REQUIREMENT = ">=3.10"


@dataclass(frozen=True)
class PythonRuntimeStatus:
    """Compatibility result for the active or supplied Python runtime."""

    current_version: str
    requirement: str
    is_satisfied: bool
    issue: str = ""


def get_python_requirement() -> str:
    """Return the installed package's ``Requires-Python`` contract."""

    try:
        requirement = metadata.metadata(PROJECT_DISTRIBUTION).get("Requires-Python", "")
    except metadata.PackageNotFoundError:
        requirement = ""
    return str(requirement).strip() or FALLBACK_PYTHON_REQUIREMENT


def inspect_python_runtime(
    version_info: Sequence[int] | None = None,
    *,
    requirement: str | None = None,
) -> PythonRuntimeStatus:
    """Validate a Python version against the canonical package requirement."""

    raw_version = tuple(version_info or sys.version_info[:3])
    padded = (*raw_version, 0, 0, 0)[:3]
    current_version = ".".join(str(part) for part in padded)
    try:
        required = str(requirement or get_python_requirement()).strip()
    except Exception as exc:
        return PythonRuntimeStatus(
            current_version=current_version,
            requirement="",
            is_satisfied=False,
            issue=f"cannot read runtime contract: {exc}",
        )

    try:
        satisfied = Version(current_version) in SpecifierSet(required)
    except (InvalidSpecifier, InvalidVersion) as exc:
        return PythonRuntimeStatus(
            current_version=current_version,
            requirement=required,
            is_satisfied=False,
            issue=f"invalid runtime contract: {exc}",
        )

    issue = "" if satisfied else f"Python {current_version} does not satisfy {required}"
    return PythonRuntimeStatus(
        current_version=current_version,
        requirement=required,
        is_satisfied=satisfied,
        issue=issue,
    )


def find_project_root(anchor: str | Path | None = None) -> Path | None:
    """Find a source checkout without assuming the process working directory."""

    candidates = [Path(anchor).expanduser().resolve()] if anchor is not None else []
    candidates.extend((Path.cwd().resolve(), Path(__file__).resolve()))

    visited: set[Path] = set()
    for candidate in candidates:
        start = candidate if candidate.is_dir() else candidate.parent
        for directory in (start, *start.parents):
            if directory in visited:
                continue
            visited.add(directory)
            if (directory / "pyproject.toml").is_file() and (directory / "yolov8").is_dir():
                return directory
    return None


def requirement_manifests(
    project_root: str | Path | None = None,
    *,
    include_gui: bool = True,
) -> tuple[Path, ...]:
    """Resolve authoritative requirement manifests for source and wheel installs."""

    root = Path(project_root).expanduser().resolve() if project_root is not None else find_project_root()
    if root is not None:
        manifests = [root / "requirements.txt"]
        if include_gui:
            manifests.append(root / "requirements-gui.txt")
        existing = tuple(path for path in manifests if path.is_file())
        if existing:
            return existing

    packaged_manifest = Path(__file__).resolve().parents[2] / "requirements.txt"
    return (packaged_manifest,) if packaged_manifest.is_file() else ()


def distribution_requirements(
    *,
    include_gui: bool = True,
) -> tuple[Requirement, ...]:
    """Return requirements declared by the installed distribution metadata."""
    try:
        declared = metadata.requires(PROJECT_DISTRIBUTION) or []
    except metadata.PackageNotFoundError:
        return ()

    environment = default_environment()
    environment["extra"] = "gui" if include_gui else ""
    requirements: list[Requirement] = []
    seen_names: set[str] = set()
    for raw_requirement in declared:
        try:
            requirement = Requirement(raw_requirement)
        except InvalidRequirement:
            continue
        if requirement.marker and not requirement.marker.evaluate(environment):
            continue
        normalized_name = requirement.name.casefold()
        if normalized_name in seen_names:
            continue
        seen_names.add(normalized_name)
        requirements.append(requirement)
    return tuple(requirements)


__all__ = [
    "FALLBACK_PYTHON_REQUIREMENT",
    "PROJECT_DISTRIBUTION",
    "PythonRuntimeStatus",
    "distribution_requirements",
    "find_project_root",
    "get_python_requirement",
    "inspect_python_runtime",
    "requirement_manifests",
]
