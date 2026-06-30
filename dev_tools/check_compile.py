#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Backward-compatible compile checker for local developer diagnostics."""

from __future__ import annotations

import argparse
import py_compile
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.compile_project import DEFAULT_ROOTS, iter_python_sources  # noqa: E402


def compile_sources(project_root: Path, roots: tuple[str, ...]) -> list[tuple[Path, str]]:
    errors: list[tuple[Path, str]] = []
    for path in iter_python_sources(project_root, roots):
        try:
            py_compile.compile(str(path), doraise=True)
        except Exception as exc:
            errors.append((path, str(exc)))
    return errors


def write_error_report(project_root: Path, errors: list[tuple[Path, str]]) -> None:
    report_path = project_root / "compile_errors.txt"
    with report_path.open("w", encoding="utf-8") as handle:
        for path, error in errors:
            handle.write(f"FILE: {path}\nERROR: {error}\n{'-' * 40}\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compile project Python sources.")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--roots", nargs="*", default=list(DEFAULT_ROOTS))
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    errors = compile_sources(args.root, tuple(args.roots))
    write_error_report(args.root, errors)
    if not args.quiet:
        for path, error in errors:
            print(f"compile failed: {path}\n{error}")
    print(f"Total error files: {len(errors)}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
