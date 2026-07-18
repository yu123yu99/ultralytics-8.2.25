"""Cancellable subprocess execution for simulation acceptance."""

from __future__ import annotations

from dataclasses import dataclass
import locale
import os
import subprocess
import time
from typing import Callable, Sequence

import psutil

from yolov8.simulation.runner import AcceptanceRunResult, SimulationAcceptanceRunner


PREFLIGHT_FAILED_EXIT_CODE = 2
TIMEOUT_EXIT_CODE = 124
CANCELLED_EXIT_CODE = 130


@dataclass(frozen=True)
class AcceptanceExecutionSettings:
    """Process lifecycle settings supplied by the unified configuration layer."""

    poll_interval_seconds: float
    terminate_timeout_seconds: float
    output_max_chars: int

    def __post_init__(self) -> None:
        if self.poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds must be positive")
        if self.terminate_timeout_seconds < 0:
            raise ValueError("terminate_timeout_seconds must not be negative")
        if self.output_max_chars < 1:
            raise ValueError("output_max_chars must be positive")


@dataclass(frozen=True)
class AcceptanceExecutionResult:
    """Acceptance result plus process-level cancellation and output state."""

    acceptance: AcceptanceRunResult
    cancelled: bool
    timed_out: bool
    output: str


def terminate_process_tree(process: subprocess.Popen, timeout_seconds: float) -> None:
    """Terminate a process and every descendant it owns, then force-kill survivors."""
    try:
        root = psutil.Process(process.pid)
        descendants = root.children(recursive=True)
    except psutil.NoSuchProcess:
        return
    except psutil.AccessDenied:
        process.terminate()
        try:
            process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=timeout_seconds)
        return

    targets = [*reversed(descendants), root]
    for target in targets:
        try:
            target.terminate()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    _, alive = psutil.wait_procs(targets, timeout=timeout_seconds)
    for target in alive:
        try:
            target.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    if alive:
        psutil.wait_procs(alive, timeout=timeout_seconds)
    try:
        process.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=timeout_seconds)


class CancellableAcceptanceExecutor:
    """Run pytest without a shell while supporting cooperative cancellation."""

    def __init__(
        self,
        runner: SimulationAcceptanceRunner,
        settings: AcceptanceExecutionSettings,
        *,
        popen_factory: Callable[..., subprocess.Popen] = subprocess.Popen,
        terminate_tree: Callable[[subprocess.Popen, float], None] = terminate_process_tree,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.runner = runner
        self.settings = settings
        self._popen_factory = popen_factory
        self._terminate_tree = terminate_tree
        self._monotonic = monotonic

    def _trim_output(self, output: str | bytes | None) -> str:
        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")
        text = str(output or "").strip()
        return text[-self.settings.output_max_chars :]

    def _stopped_result(
        self,
        exit_code: int,
        suite_ids: Sequence[str] | None,
        preflight,
        *,
        cancelled: bool = False,
        timed_out: bool = False,
        output: str | bytes | None = None,
    ) -> AcceptanceExecutionResult:
        return AcceptanceExecutionResult(
            acceptance=self.runner.failed_result(exit_code, suite_ids, preflight),
            cancelled=cancelled,
            timed_out=timed_out,
            output=self._trim_output(output),
        )

    def run(
        self,
        suite_ids: Sequence[str] | None = None,
        *,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> AcceptanceExecutionResult:
        """Execute selected suites and return evaluated JUnit counters."""
        cancelled = is_cancelled or (lambda: False)
        preflight = self.runner.preflight(suite_ids)
        if any(not item.available for item in preflight):
            return self._stopped_result(PREFLIGHT_FAILED_EXIT_CODE, suite_ids, preflight)
        if cancelled():
            return self._stopped_result(CANCELLED_EXIT_CODE, suite_ids, preflight, cancelled=True)

        self.runner.prepare_run(suite_ids)
        creation_flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0
        process = self._popen_factory(
            self.runner.build_command(suite_ids),
            cwd=self.runner.profile.working_directory,
            env=self.runner.build_environment(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding=locale.getpreferredencoding(False),
            errors="replace",
            creationflags=creation_flags,
        )
        deadline = self._monotonic() + self.runner.profile.pytest.timeout_seconds
        output: str | bytes | None = None

        while True:
            if cancelled():
                self._terminate_tree(process, self.settings.terminate_timeout_seconds)
                output, _ = process.communicate()
                return self._stopped_result(
                    CANCELLED_EXIT_CODE,
                    suite_ids,
                    preflight,
                    cancelled=True,
                    output=output,
                )

            remaining = deadline - self._monotonic()
            if remaining <= 0:
                self._terminate_tree(process, self.settings.terminate_timeout_seconds)
                output, _ = process.communicate()
                return self._stopped_result(
                    TIMEOUT_EXIT_CODE,
                    suite_ids,
                    preflight,
                    timed_out=True,
                    output=output,
                )

            try:
                output, _ = process.communicate(timeout=min(self.settings.poll_interval_seconds, remaining))
                break
            except subprocess.TimeoutExpired:
                continue

        acceptance = self.runner.evaluate_result(process.returncode, suite_ids, preflight)
        return AcceptanceExecutionResult(
            acceptance=acceptance,
            cancelled=False,
            timed_out=False,
            output=self._trim_output(output),
        )


__all__ = [
    "AcceptanceExecutionResult",
    "AcceptanceExecutionSettings",
    "CancellableAcceptanceExecutor",
    "terminate_process_tree",
]
