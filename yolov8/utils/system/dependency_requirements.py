"""Parse and validate project dependency requirements."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
import io
import importlib
from importlib import metadata
from pathlib import Path
import re

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version


IMPORT_NAME_BY_DISTRIBUTION = {
    "opencv-python": "cv2",
    "opencv-python-headless": "cv2",
    "pillow": "PIL",
    "grpcio": "grpc",
    "paho-mqtt": "paho.mqtt.client",
    "pyjwt": "jwt",
    "pyqt6-fluent-widgets": "qfluentwidgets",
    "pyyaml": "yaml",
    "pyside6": "PySide6",
    "pyside6-fluent-widgets": "qfluentwidgets",
    "scikit-learn": "sklearn",
    "scikit-optimize": "skopt",
    "umap-learn": "umap",
}


@dataclass(frozen=True)
class DependencyStatus:
    """Installed-version and import status for one requirement."""

    requirement: Requirement
    import_name: str
    installed_version: str | None
    version_error: str = ""
    import_error: str = ""

    @property
    def is_satisfied(self) -> bool:
        return bool(self.installed_version) and not self.version_error and not self.import_error

    @property
    def issue(self) -> str:
        issues = [value for value in (self.version_error, self.import_error) if value]
        return "; ".join(issues)


def load_requirements(requirements_file: str | Path) -> list[Requirement]:
    """Load active PEP 508 requirements, including nested ``-r`` files."""
    requirements: dict[str, Requirement] = {}
    _load_requirements_file(Path(requirements_file).expanduser().resolve(), requirements, set())
    return list(requirements.values())


def inspect_requirement(
    requirement: Requirement,
    *,
    import_name: str | None = None,
    suppress_import_output: bool = True,
) -> DependencyStatus:
    """Check both distribution metadata and the package import contract."""
    resolved_import_name = import_name or default_import_name(requirement.name)
    installed_version: str | None = None
    version_error = ""
    import_error = ""

    try:
        installed_version = metadata.version(requirement.name)
    except metadata.PackageNotFoundError:
        version_error = "not installed"
    else:
        if requirement.specifier:
            try:
                if Version(installed_version) not in requirement.specifier:
                    version_error = f"installed {installed_version}, requires {requirement.specifier}"
            except InvalidVersion:
                version_error = f"invalid installed version: {installed_version}"

    try:
        if suppress_import_output:
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                importlib.import_module(resolved_import_name)
        else:
            importlib.import_module(resolved_import_name)
    except Exception as exc:
        import_error = f"cannot import {resolved_import_name}: {exc}"

    return DependencyStatus(
        requirement=requirement,
        import_name=resolved_import_name,
        installed_version=installed_version,
        version_error=version_error,
        import_error=import_error,
    )


def default_import_name(distribution_name: str) -> str:
    """Return the import module associated with a distribution name."""
    normalized = canonicalize_name(distribution_name)
    return IMPORT_NAME_BY_DISTRIBUTION.get(normalized, normalized.replace("-", "_"))


def _load_requirements_file(
    path: Path,
    requirements: dict[str, Requirement],
    loading: set[Path],
) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"requirements file not found: {path}")
    if path in loading:
        raise ValueError(f"recursive requirements include detected: {path}")

    loading.add(path)
    try:
        for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            line = re.sub(r"\s+#.*$", "", raw_line).strip()
            if not line or line.startswith("#"):
                continue
            include_path = _nested_requirements_path(line)
            if include_path is not None:
                _load_requirements_file((path.parent / include_path).resolve(), requirements, loading)
                continue
            try:
                requirement = Requirement(line)
            except InvalidRequirement as exc:
                raise ValueError(f"invalid requirement at {path}:{line_number}: {raw_line}") from exc
            if requirement.marker is not None and not requirement.marker.evaluate():
                continue
            requirements[canonicalize_name(requirement.name)] = requirement
    finally:
        loading.remove(path)


def _nested_requirements_path(line: str) -> Path | None:
    for prefix in ("-r ", "--requirement "):
        if line.startswith(prefix):
            value = line[len(prefix) :].strip()
            if not value:
                raise ValueError("requirements include is missing a path")
            return Path(value)
    return None


__all__ = [
    "DependencyStatus",
    "default_import_name",
    "inspect_requirement",
    "load_requirements",
]
