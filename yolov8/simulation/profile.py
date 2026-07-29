"""Validated configuration model for hardware-free acceptance profiles."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml


class SimulationProfileError(ValueError):
    """Raised when the simulation acceptance profile is invalid."""


@dataclass(frozen=True)
class RequirementSet:
    modules: tuple[str, ...]
    paths: tuple[str, ...]
    capabilities: tuple[str, ...]


@dataclass(frozen=True)
class SimulationSuite:
    suite_id: str
    description: str
    minimum_tests: int
    targets: tuple[str, ...]
    deselect: tuple[str, ...]
    requirements: RequirementSet


@dataclass(frozen=True)
class RetainedGap:
    gap_id: str
    category: str
    reason: str
    targets: tuple[str, ...]


@dataclass(frozen=True)
class PytestSettings:
    args: tuple[str, ...]
    junit_xml: str
    timeout_seconds: float
    minimum_tests: int
    maximum_skipped: int


@dataclass(frozen=True)
class SimulationAcceptanceProfile:
    name: str
    config_path: Path
    project_root: Path
    working_directory: Path
    environment: Mapping[str, str]
    pytest: PytestSettings
    suites: tuple[SimulationSuite, ...]
    retained_gaps: tuple[RetainedGap, ...]

    def select_suites(self, suite_ids: Sequence[str] | None = None) -> tuple[SimulationSuite, ...]:
        if not suite_ids:
            return self.suites
        requested = tuple(dict.fromkeys(str(item) for item in suite_ids))
        known = {suite.suite_id: suite for suite in self.suites}
        unknown = sorted(set(requested) - set(known))
        if unknown:
            raise SimulationProfileError(f"Unknown simulation suites: {', '.join(unknown)}")
        return tuple(known[suite_id] for suite_id in requested)


def _required_mapping(value: Any, key: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise SimulationProfileError(f"Profile key must be a mapping: {key}")
    return value


def _required_string(value: Any, key: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SimulationProfileError(f"Profile key must be a non-empty string: {key}")
    return value.strip()


def _string_tuple(value: Any, key: str, *, allow_empty: bool = True) -> tuple[str, ...]:
    if value is None and allow_empty:
        return ()
    if not isinstance(value, list) or (not value and not allow_empty):
        qualifier = "non-empty " if not allow_empty else ""
        raise SimulationProfileError(f"Profile key must be a {qualifier}list: {key}")
    return tuple(_required_string(item, f"{key}[]") for item in value)


def _required_int(value: Any, key: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise SimulationProfileError(f"Profile key must be an integer >= {minimum}: {key}")
    return value


def _required_float(value: Any, key: str, *, minimum: float = 0.0) -> float:
    if isinstance(value, bool):
        raise SimulationProfileError(f"Profile key must be a number >= {minimum}: {key}")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise SimulationProfileError(f"Profile key must be a number >= {minimum}: {key}") from exc
    if parsed < minimum:
        raise SimulationProfileError(f"Profile key must be a number >= {minimum}: {key}")
    return parsed


def _load_requirements(value: Any, key: str) -> RequirementSet:
    mapping = _required_mapping(value if value is not None else {}, key)
    return RequirementSet(
        modules=_string_tuple(mapping.get("modules"), f"{key}.modules"),
        paths=_string_tuple(mapping.get("paths"), f"{key}.paths"),
        capabilities=_string_tuple(mapping.get("capabilities"), f"{key}.capabilities"),
    )


def _load_pytest_settings(root: Mapping[str, Any]) -> PytestSettings:
    data = _required_mapping(root.get("pytest"), "pytest")
    return PytestSettings(
        args=_string_tuple(data.get("args"), "pytest.args"),
        junit_xml=_required_string(data.get("junit_xml"), "pytest.junit_xml"),
        timeout_seconds=_required_float(data.get("timeout_seconds"), "pytest.timeout_seconds", minimum=1.0),
        minimum_tests=_required_int(data.get("minimum_tests"), "pytest.minimum_tests", minimum=1),
        maximum_skipped=_required_int(data.get("maximum_skipped"), "pytest.maximum_skipped"),
    )


def _load_suites(root: Mapping[str, Any], pytest_settings: PytestSettings) -> tuple[SimulationSuite, ...]:
    suites_data = root.get("suites")
    if not isinstance(suites_data, list) or not suites_data:
        raise SimulationProfileError("Profile key must be a non-empty list: suites")
    suites: list[SimulationSuite] = []
    for index, item in enumerate(suites_data):
        data = _required_mapping(item, f"suites[{index}]")
        suites.append(
            SimulationSuite(
                suite_id=_required_string(data.get("id"), f"suites[{index}].id"),
                description=_required_string(data.get("description"), f"suites[{index}].description"),
                minimum_tests=_required_int(data.get("minimum_tests"), f"suites[{index}].minimum_tests", minimum=1),
                targets=_string_tuple(data.get("targets"), f"suites[{index}].targets", allow_empty=False),
                deselect=_string_tuple(data.get("deselect"), f"suites[{index}].deselect"),
                requirements=_load_requirements(data.get("requires"), f"suites[{index}].requires"),
            )
        )
    suite_ids = [suite.suite_id for suite in suites]
    if len(suite_ids) != len(set(suite_ids)):
        raise SimulationProfileError("Simulation suite ids must be unique")
    if sum(suite.minimum_tests for suite in suites) != pytest_settings.minimum_tests:
        raise SimulationProfileError("Suite minimum test counts must equal pytest.minimum_tests")
    return tuple(suites)


def _load_retained_gaps(root: Mapping[str, Any]) -> tuple[RetainedGap, ...]:
    gaps_data = root.get("retained_gaps")
    if not isinstance(gaps_data, list):
        raise SimulationProfileError("Profile key must be a list: retained_gaps")
    retained_gaps: list[RetainedGap] = []
    for index, item in enumerate(gaps_data):
        data = _required_mapping(item, f"retained_gaps[{index}]")
        retained_gaps.append(
            RetainedGap(
                gap_id=_required_string(data.get("id"), f"retained_gaps[{index}].id"),
                category=_required_string(data.get("category"), f"retained_gaps[{index}].category"),
                reason=_required_string(data.get("reason"), f"retained_gaps[{index}].reason"),
                targets=_string_tuple(data.get("targets"), f"retained_gaps[{index}].targets", allow_empty=False),
            )
        )
    gap_ids = [gap.gap_id for gap in retained_gaps]
    if len(gap_ids) != len(set(gap_ids)):
        raise SimulationProfileError("Retained gap ids must be unique")
    return tuple(retained_gaps)


def load_simulation_acceptance_profile(config_path: str | Path) -> SimulationAcceptanceProfile:
    """Load and validate a hardware-free acceptance profile."""
    path = Path(config_path).resolve()
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = _required_mapping(payload, "root")
    if _required_int(root.get("schema_version"), "schema_version", minimum=1) != 1:
        raise SimulationProfileError("Unsupported simulation acceptance schema version")

    project_root = (path.parent / _required_string(root.get("project_root"), "project_root")).resolve()
    working_directory = (
        project_root / _required_string(root.get("working_directory"), "working_directory")
    ).resolve()
    if not project_root.is_dir() or not working_directory.is_dir():
        raise SimulationProfileError("Simulation project or working directory does not exist")

    environment_data = _required_mapping(root.get("environment"), "environment")
    environment = {
        _required_string(key, "environment key"): _required_string(value, f"environment.{key}")
        for key, value in environment_data.items()
    }
    pytest_settings = _load_pytest_settings(root)
    suites = _load_suites(root, pytest_settings)
    retained_gaps = _load_retained_gaps(root)

    return SimulationAcceptanceProfile(
        name=_required_string(root.get("profile"), "profile"),
        config_path=path,
        project_root=project_root,
        working_directory=working_directory,
        environment=environment,
        pytest=pytest_settings,
        suites=suites,
        retained_gaps=retained_gaps,
    )


__all__ = [
    "PytestSettings",
    "RequirementSet",
    "RetainedGap",
    "SimulationAcceptanceProfile",
    "SimulationProfileError",
    "SimulationSuite",
    "load_simulation_acceptance_profile",
]
