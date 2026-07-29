"""Resolve source-workspace resources used by simulation acceptance."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SimulationProfileLocation:
    """Resolved profile path and whether an unpacked source tree is required."""

    path: Path
    source_workspace_required: bool


def _has_source_workspace_layout(root: Path) -> bool:
    return (root / "yolov8").is_dir() and (root / "tests").is_dir()


def resolve_simulation_profile_location(
    configured_path: str | Path,
    *,
    explicit_project_root: str | Path | None = None,
    current_directory: str | Path | None = None,
    package_project_root: str | Path | None = None,
) -> SimulationProfileLocation:
    """Resolve a profile from an explicit root, cwd, or the package's source root."""
    configured = Path(configured_path).expanduser()
    if configured.is_absolute():
        resolved = configured.resolve()
        return SimulationProfileLocation(resolved, False)

    if explicit_project_root is not None:
        project_root = Path(explicit_project_root).expanduser().resolve()
        resolved = (project_root / configured).resolve()
        source_workspace_required = (
            not resolved.is_file() and not _has_source_workspace_layout(project_root)
        )
        return SimulationProfileLocation(resolved, source_workspace_required)

    roots = [
        Path(current_directory or Path.cwd()).expanduser().resolve(),
    ]
    if package_project_root is not None:
        package_root = Path(package_project_root).expanduser().resolve()
        if package_root not in roots:
            roots.append(package_root)

    candidates = [(root / configured).resolve() for root in roots]
    for candidate in candidates:
        if candidate.is_file():
            return SimulationProfileLocation(candidate, False)

    return SimulationProfileLocation(candidates[0], True)


__all__ = ["SimulationProfileLocation", "resolve_simulation_profile_location"]
