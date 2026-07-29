#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compile project Python sources while skipping generated local artifacts."""

from __future__ import annotations

import argparse
import py_compile
from pathlib import Path


DEFAULT_ROOTS = ("yolov8", "tests", "tools")
EXCLUDED_DIR_NAMES = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    "htmlcov",
}
EXCLUDED_DIR_PREFIXES = (".pytest_basetemp", ".pytest_tmp", "pytest_tmp")
EXCLUDED_PREFIXES = (
    "tests/.pytest_basetemp",
    "tests/.pytest_tmp",
    "tests/pytest_tmp",
    "tests/.tmp_config_resolution",
    "tests/.tmp_doctor_smoke",
    "yolov8/test_assets",
    "yolov8/test_data",
    "yolov8/weights/hub",
)


def _relative_posix(path: Path, project_root: Path) -> str:
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def is_excluded_python_source(path: Path, project_root: str | Path) -> bool:
    root = Path(project_root)
    relative = _relative_posix(path, root)
    parts = set(Path(relative).parts)
    if parts & EXCLUDED_DIR_NAMES:
        return True
    if any(
        part.startswith(prefix)
        for part in Path(relative).parts[:-1]
        for prefix in EXCLUDED_DIR_PREFIXES
    ):
        return True
    return any(relative == prefix or relative.startswith(f"{prefix}/") for prefix in EXCLUDED_PREFIXES)


def iter_python_sources(
    project_root: str | Path,
    roots: tuple[str, ...] = DEFAULT_ROOTS,
) -> list[Path]:
    root = Path(project_root)
    sources: list[Path] = []
    for root_name in roots:
        candidate = root / root_name
        if candidate.is_file() and candidate.suffix == ".py":
            if not is_excluded_python_source(candidate, root):
                sources.append(candidate)
            continue
        if not candidate.is_dir():
            continue
        for path in candidate.rglob("*.py"):
            if not is_excluded_python_source(path, root):
                sources.append(path)
    return sorted({path.resolve(): path for path in sources}.values())


def compile_project(
    project_root: str | Path,
    roots: tuple[str, ...] = DEFAULT_ROOTS,
    *,
    quiet: bool = False,
) -> bool:
    ok = True
    for path in iter_python_sources(project_root, roots):
        try:
            py_compile.compile(str(path), doraise=True)
        except py_compile.PyCompileError as exc:
            ok = False
            if not quiet:
                print(f"compile failed: {path}\n{exc.msg}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile formal project Python sources.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--roots", nargs="*", default=list(DEFAULT_ROOTS))
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    return 0 if compile_project(args.root, tuple(args.roots), quiet=args.quiet) else 1


if __name__ == "__main__":
    raise SystemExit(main())
