"""Configuration-driven probes for optional runtime backends."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
import importlib
from importlib import metadata
import io
from typing import Any

from packaging.requirements import InvalidRequirement, Requirement
from packaging.version import InvalidVersion, Version


@dataclass(frozen=True)
class OptionalRuntimeCapability:
    """One optional runtime declared by the unified configuration."""

    group: str
    requirement: Requirement
    import_name: str


@dataclass(frozen=True)
class OptionalRuntimeStatus:
    """Import and version readiness for one optional runtime."""

    capability: OptionalRuntimeCapability
    installed_version: str | None
    import_error: str = ""
    version_error: str = ""

    @property
    def is_ready(self) -> bool:
        return not self.import_error and not self.version_error

    @property
    def issue(self) -> str:
        return "; ".join(
            item for item in (self.import_error, self.version_error) if item
        )


def load_optional_runtime_capabilities(
    config: Any,
    *,
    group: str,
) -> tuple[OptionalRuntimeCapability, ...]:
    """Load and validate one configured optional-runtime group."""
    if config is None or not hasattr(config, "get"):
        raise TypeError("optional runtime configuration must provide get()")

    group_name = str(group).strip().lower()
    if not group_name:
        raise ValueError("optional runtime group must not be empty")

    config_key = f"auto_setup.optional_dependencies.{group_name}"
    raw_entries = config.get(config_key, None)
    if not isinstance(raw_entries, list):
        raise ValueError(f"{config_key} must be a list")

    capabilities: list[OptionalRuntimeCapability] = []
    seen_import_names: set[str] = set()
    for index, raw_entry in enumerate(raw_entries):
        if not isinstance(raw_entry, Mapping):
            raise ValueError(f"{config_key}[{index}] must be a mapping")

        requirement_text = str(raw_entry.get("requirement", "")).strip()
        import_name = str(raw_entry.get("import_name", "")).strip()
        if not requirement_text or not import_name:
            raise ValueError(
                f"{config_key}[{index}] requires requirement and import_name"
            )
        if any(not part.isidentifier() for part in import_name.split(".")):
            raise ValueError(
                f"{config_key}[{index}] has invalid import_name: {import_name}"
            )

        try:
            requirement = Requirement(requirement_text)
        except InvalidRequirement as exc:
            raise ValueError(
                f"{config_key}[{index}] has invalid requirement: {requirement_text}"
            ) from exc
        if requirement.marker is not None and not requirement.marker.evaluate():
            continue
        if import_name in seen_import_names:
            raise ValueError(f"{config_key} repeats import_name: {import_name}")

        seen_import_names.add(import_name)
        capabilities.append(
            OptionalRuntimeCapability(
                group=group_name,
                requirement=requirement,
                import_name=import_name,
            )
        )

    return tuple(capabilities)


def inspect_optional_runtime(
    capability: OptionalRuntimeCapability,
) -> OptionalRuntimeStatus:
    """Probe an optional runtime without leaking third-party import output."""
    imported_module = None
    import_error = ""
    try:
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            imported_module = importlib.import_module(capability.import_name)
    except Exception as exc:
        import_error = f"cannot import {capability.import_name}: {exc}"

    installed_version: str | None = None
    metadata_error = ""
    try:
        installed_version = metadata.version(capability.requirement.name)
    except metadata.PackageNotFoundError:
        metadata_error = (
            f"distribution metadata not found for {capability.requirement.name}"
        )
    except Exception as exc:
        metadata_error = (
            f"cannot read version for {capability.requirement.name}: {exc}"
        )

    if installed_version is None:
        module_version = (
            getattr(imported_module, "__version__", None)
            if imported_module is not None
            else None
        )
        if module_version not in (None, ""):
            installed_version = str(module_version)

    version_error = ""
    if installed_version is None:
        version_error = metadata_error or (
            f"cannot determine version for {capability.requirement.name}"
        )
    elif capability.requirement.specifier:
        try:
            if Version(installed_version) not in capability.requirement.specifier:
                version_error = (
                    f"installed {installed_version}, requires "
                    f"{capability.requirement.specifier}"
                )
        except InvalidVersion:
            version_error = f"invalid installed version: {installed_version}"

    return OptionalRuntimeStatus(
        capability=capability,
        installed_version=installed_version,
        import_error=import_error,
        version_error=version_error,
    )


__all__ = [
    "OptionalRuntimeCapability",
    "OptionalRuntimeStatus",
    "inspect_optional_runtime",
    "load_optional_runtime_capabilities",
]
