#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run the project test suite and generate text and HTML coverage reports."""

from pathlib import Path
import subprocess
import sys


def _run_coverage(command: list[str], *, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(command, cwd=cwd, check=False)  # noqa: S603 - command is constructed internally


def run_tests_with_coverage() -> int:
    project_root = Path(__file__).resolve().parents[2]
    tests_dir = Path(__file__).resolve().parent
    rcfile = tests_dir / ".coveragerc"

    print("=" * 80)
    print("Running tests with coverage")
    print("=" * 80)

    test_result = _run_coverage(
        [
            sys.executable,
            "-m",
            "coverage",
            "run",
            "--source",
            str(project_root),
            "--rcfile",
            str(rcfile),
            str(tests_dir / "run_all_tests.py"),
        ],
        cwd=project_root,
    )
    if test_result.returncode != 0:
        print(f"Test execution failed with exit code {test_result.returncode}")
        return test_result.returncode

    stages = (
        (
            "text coverage report",
            [sys.executable, "-m", "coverage", "report", "--rcfile", str(rcfile)],
        ),
        (
            "HTML coverage report",
            [sys.executable, "-m", "coverage", "html", "--rcfile", str(rcfile)],
        ),
    )
    for label, command in stages:
        result = _run_coverage(command, cwd=project_root)
        if result.returncode != 0:
            print(f"Failed to generate {label}: exit code {result.returncode}")
            return result.returncode

    print("Coverage reports generated successfully")
    print(f"HTML report: {tests_dir / 'coverage_html' / 'index.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(run_tests_with_coverage())
