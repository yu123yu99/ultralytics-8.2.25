"""Pytest execution and result evaluation for simulation acceptance."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys
from typing import Sequence
from defusedxml import ElementTree

from yolov8.simulation.capabilities import CapabilityInspector, SuitePreflight
from yolov8.simulation.profile import SimulationAcceptanceProfile, SimulationProfileError
from yolov8.utils.common.process_utils import prepare_subprocess_command


@dataclass(frozen=True)
class JUnitSummary:
    tests: int
    failures: int
    errors: int
    skipped: int
    duration_seconds: float


@dataclass(frozen=True)
class AcceptanceRunResult:
    returncode: int
    command: tuple[str, ...]
    junit_path: Path
    junit: JUnitSummary | None
    preflight: tuple[SuitePreflight, ...]
    successful: bool


def parse_junit_summary(path: str | Path) -> JUnitSummary:
    """Parse aggregate counters from a pytest JUnit XML result."""
    root = ElementTree.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.findall(".//testsuite"))
    if not suites:
        raise SimulationProfileError("JUnit result does not contain a testsuite")

    def total_int(key: str) -> int:
        return sum(int(float(suite.attrib.get(key, 0))) for suite in suites)

    return JUnitSummary(
        tests=total_int("tests"),
        failures=total_int("failures"),
        errors=total_int("errors"),
        skipped=total_int("skipped"),
        duration_seconds=sum(float(suite.attrib.get("time", 0.0)) for suite in suites),
    )


class SimulationAcceptanceRunner:
    """Preflight and execute a simulation acceptance profile."""

    def __init__(
        self,
        profile: SimulationAcceptanceProfile,
        *,
        inspector: CapabilityInspector | None = None,
    ) -> None:
        self.profile = profile
        self.inspector = inspector or CapabilityInspector(profile.project_root)

    @property
    def junit_path(self) -> Path:
        return (self.profile.working_directory / self.profile.pytest.junit_xml).resolve()

    def junit_path_for(self, suite_ids: Sequence[str] | None = None) -> Path:
        if not suite_ids:
            return self.junit_path
        selected_ids = tuple(suite.suite_id for suite in self.profile.select_suites(suite_ids))
        suffix = "-".join(selected_ids)
        return self.junit_path.with_name(f"{self.junit_path.stem}.{suffix}{self.junit_path.suffix}")

    def preflight(self, suite_ids: Sequence[str] | None = None) -> tuple[SuitePreflight, ...]:
        return tuple(self.inspector.inspect(suite) for suite in self.profile.select_suites(suite_ids))

    def build_command(self, suite_ids: Sequence[str] | None = None) -> tuple[str, ...]:
        suites = self.profile.select_suites(suite_ids)
        targets = [target for suite in suites for target in suite.targets]
        deselect = [f"--deselect={target}" for suite in suites for target in suite.deselect]
        return (
            sys.executable,
            "-m",
            "pytest",
            *self.profile.pytest.args,
            f"--junitxml={self.junit_path_for(suite_ids)}",
            *targets,
            *deselect,
        )

    def build_environment(self) -> dict[str, str]:
        environment = os.environ.copy()
        environment.update(self.profile.environment)
        return environment

    def prepare_run(self, suite_ids: Sequence[str] | None = None) -> Path:
        """Reset and return the JUnit destination for one acceptance run."""
        junit_path = self.junit_path_for(suite_ids)
        junit_path.parent.mkdir(parents=True, exist_ok=True)
        junit_path.unlink(missing_ok=True)
        return junit_path

    def failed_result(
        self,
        returncode: int,
        suite_ids: Sequence[str] | None,
        preflight: tuple[SuitePreflight, ...],
    ) -> AcceptanceRunResult:
        return AcceptanceRunResult(
            returncode=returncode,
            command=self.build_command(suite_ids),
            junit_path=self.junit_path_for(suite_ids),
            junit=None,
            preflight=preflight,
            successful=False,
        )

    def evaluate_result(
        self,
        returncode: int,
        suite_ids: Sequence[str] | None,
        preflight: tuple[SuitePreflight, ...],
    ) -> AcceptanceRunResult:
        """Evaluate a completed pytest process against the selected suite thresholds."""
        suites = self.profile.select_suites(suite_ids)
        junit_path = self.junit_path_for(suite_ids)
        junit = parse_junit_summary(junit_path) if junit_path.is_file() else None
        minimum_tests = sum(suite.minimum_tests for suite in suites)
        successful = bool(
            returncode == 0
            and junit is not None
            and junit.tests >= minimum_tests
            and junit.failures == 0
            and junit.errors == 0
            and junit.skipped <= self.profile.pytest.maximum_skipped
        )
        return AcceptanceRunResult(
            returncode=returncode,
            command=self.build_command(suite_ids),
            junit_path=junit_path,
            junit=junit,
            preflight=preflight,
            successful=successful,
        )

    def _failed_result(
        self,
        returncode: int,
        suite_ids: Sequence[str] | None,
        preflight: tuple[SuitePreflight, ...],
    ) -> AcceptanceRunResult:
        """Backward-compatible private alias for callers from earlier releases."""
        return self.failed_result(returncode, suite_ids, preflight)

    def run(self, suite_ids: Sequence[str] | None = None) -> AcceptanceRunResult:
        self.profile.select_suites(suite_ids)
        preflight = self.preflight(suite_ids)
        if any(not item.available for item in preflight):
            return self.failed_result(2, suite_ids, preflight)

        self.prepare_run(suite_ids)
        command = prepare_subprocess_command(self.build_command(suite_ids))
        try:
            completed = subprocess.run(  # noqa: S603 - executable resolved above
                command,
                cwd=self.profile.working_directory,
                env=self.build_environment(),
                check=False,
                timeout=self.profile.pytest.timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            return self.failed_result(124, suite_ids, preflight)

        return self.evaluate_result(completed.returncode, suite_ids, preflight)


__all__ = ["AcceptanceRunResult", "JUnitSummary", "SimulationAcceptanceRunner", "parse_junit_summary"]
