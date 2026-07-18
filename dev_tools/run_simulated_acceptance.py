#!/usr/bin/env python3
"""Run the configuration-backed acceptance profile without physical devices."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from yolov8.simulation.acceptance import (  # noqa: E402
    SimulationAcceptanceRunner,
    SimulationProfileError,
    load_simulation_acceptance_profile,
)


DEFAULT_PROFILE = PROJECT_ROOT / "config" / "simulation_acceptance.yaml"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run hardware-free acceptance tests")
    parser.add_argument("--config", type=Path, default=DEFAULT_PROFILE, help="Simulation profile YAML")
    parser.add_argument("--suite", action="append", dest="suites", help="Run only one named suite; repeatable")
    parser.add_argument("--preflight", action="store_true", help="Check dependencies and assets without running pytest")
    parser.add_argument("--dry-run", action="store_true", help="Print the pytest command without running it")
    return parser


def _print_preflight(runner: SimulationAcceptanceRunner, suites: list[str] | None) -> bool:
    ready = True
    for item in runner.preflight(suites):
        state = "READY" if item.available else "BLOCKED"
        print(f"[{state}] {item.suite_id}", flush=True)
        for issue in item.issues:
            print(f"  - {issue}", flush=True)
        ready = ready and item.available
    return ready


def _print_retained_gaps(runner: SimulationAcceptanceRunner) -> None:
    print("Retained non-simulated gaps:", flush=True)
    for gap in runner.profile.retained_gaps:
        print(
            f"  - {gap.gap_id} [{gap.category}]: {gap.reason} ({len(gap.targets)} test(s))",
            flush=True,
        )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        profile = load_simulation_acceptance_profile(args.config)
        runner = SimulationAcceptanceRunner(profile)
        ready = _print_preflight(runner, args.suites)
        _print_retained_gaps(runner)
        if not ready:
            return 2
        command = runner.build_command(args.suites)
        if args.preflight:
            return 0
        if args.dry_run:
            print(subprocess.list2cmdline(command))
            return 0
        result = runner.run(args.suites)
    except (OSError, SimulationProfileError) as exc:
        print(f"Simulation acceptance configuration error: {exc}", file=sys.stderr)
        return 2

    if result.junit is not None:
        summary = result.junit
        print(
            "Simulation acceptance summary: "
            f"tests={summary.tests}, failures={summary.failures}, errors={summary.errors}, "
            f"skipped={summary.skipped}, duration={summary.duration_seconds:.2f}s"
        )
        print(f"JUnit: {result.junit_path}")
    if not result.successful:
        print(f"Simulation acceptance failed (pytest return code {result.returncode}).", file=sys.stderr)
        return result.returncode or 1
    print(f"Simulation acceptance profile '{profile.name}' passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
