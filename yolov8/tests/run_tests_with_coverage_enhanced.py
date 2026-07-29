#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run tests and generate coverage artifacts for local or CI use."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
from typing import Optional


def _run_coverage(
    command: list[str],
    *,
    cwd: Path,
    capture_output: bool = False,
) -> subprocess.CompletedProcess:
    return subprocess.run(  # noqa: S603 - command is constructed internally
        command,
        cwd=cwd,
        capture_output=capture_output,
        text=capture_output,
        check=False,
    )


def _print_process_output(result: subprocess.CompletedProcess) -> None:
    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print(result.stderr)


def run_tests_with_coverage_enhanced(
    coverage_threshold: float = 70.0,
    generate_html: bool = True,
    generate_xml: bool = True,
    generate_json: bool = True,
    fail_under: Optional[float] = None,
) -> int:
    project_root = Path(__file__).resolve().parents[2]
    tests_dir = Path(__file__).resolve().parent
    rcfile = tests_dir / ".coveragerc"
    fail_under = coverage_threshold if fail_under is None else fail_under

    print("=" * 80)
    print("Running enhanced coverage analysis")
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
        capture_output=True,
    )
    if test_result.returncode != 0:
        _print_process_output(test_result)
        print(f"Test execution failed with exit code {test_result.returncode}")
        return test_result.returncode

    report_result = _run_coverage(
        [
            sys.executable,
            "-m",
            "coverage",
            "report",
            "--rcfile",
            str(rcfile),
            "--fail-under",
            str(fail_under),
        ],
        cwd=project_root,
        capture_output=True,
    )
    _print_process_output(report_result)
    failed = report_result.returncode != 0
    if failed:
        print(f"Coverage threshold check failed with exit code {report_result.returncode}")

    artifact_commands: list[tuple[str, list[str]]] = []
    if generate_html:
        artifact_commands.append(
            (
                "HTML",
                [sys.executable, "-m", "coverage", "html", "--rcfile", str(rcfile)],
            )
        )
    if generate_xml:
        artifact_commands.append(
            (
                "XML",
                [
                    sys.executable,
                    "-m",
                    "coverage",
                    "xml",
                    "--rcfile",
                    str(rcfile),
                    "-o",
                    str(tests_dir / "coverage.xml"),
                ],
            )
        )
    for label, command in artifact_commands:
        artifact_result = _run_coverage(command, cwd=project_root, capture_output=True)
        if artifact_result.returncode != 0:
            _print_process_output(artifact_result)
            print(f"Failed to generate {label} coverage report")
            failed = True
        else:
            print(f"Generated {label} coverage report")

    if generate_json:
        json_path = tests_dir / "coverage.json"
        json_result = _run_coverage(
            [
                sys.executable,
                "-m",
                "coverage",
                "json",
                "--rcfile",
                str(rcfile),
                "-o",
                str(json_path),
            ],
            cwd=project_root,
            capture_output=True,
        )
        if json_result.returncode != 0:
            _print_process_output(json_result)
            print("Failed to generate JSON coverage report")
            failed = True
        else:
            try:
                coverage_data = json.loads(json_path.read_text(encoding="utf-8"))
                totals = coverage_data["totals"]
                total_coverage = float(totals["percent_covered"])
                summary = {
                    "timestamp": datetime.now().isoformat(),
                    "total_coverage": total_coverage,
                    "threshold": coverage_threshold,
                    "passed": total_coverage >= coverage_threshold,
                    "files_covered": int(totals["covered_lines"]),
                    "files_total": int(totals["num_statements"]),
                }
                (tests_dir / "coverage_summary.json").write_text(
                    json.dumps(summary, indent=2),
                    encoding="utf-8",
                )
                print(f"Total coverage: {total_coverage:.2f}%")
            except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
                print(f"Failed to analyze JSON coverage report: {exc}")
                failed = True

    modules_result = _run_coverage(
        [
            sys.executable,
            "-m",
            "coverage",
            "report",
            "--rcfile",
            str(rcfile),
            "--show-missing",
        ],
        cwd=project_root,
        capture_output=True,
    )
    if modules_result.returncode != 0:
        _print_process_output(modules_result)
        print("Failed to generate module coverage report")
        failed = True
    else:
        (tests_dir / "coverage_modules.txt").write_text(
            modules_result.stdout,
            encoding="utf-8",
        )

    if failed:
        print("Coverage analysis completed with failures")
        return 1
    print("Coverage analysis completed successfully")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate project coverage reports")
    parser.add_argument("--threshold", type=float, default=70.0)
    parser.add_argument("--fail-under", type=float, default=None)
    parser.add_argument("--no-html", action="store_true")
    parser.add_argument("--no-xml", action="store_true")
    parser.add_argument("--no-json", action="store_true")
    args = parser.parse_args()
    sys.exit(
        run_tests_with_coverage_enhanced(
            coverage_threshold=args.threshold,
            fail_under=args.fail_under,
            generate_html=not args.no_html,
            generate_xml=not args.no_xml,
            generate_json=not args.no_json,
        )
    )
