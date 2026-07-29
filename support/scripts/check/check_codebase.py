#!/usr/bin/env python3
"""Validate formal project sources and importable application modules."""

from __future__ import annotations

import ast
import importlib
import sys
import tokenize
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dev_tools.code_scanner import iter_python_files  # noqa: E402

ImportChecker = Callable[[str], tuple[bool, str | None]]


def check_syntax(file_path: str | Path) -> tuple[bool, str | None]:
    """Parse one source file using Python's declared-encoding rules."""

    path = Path(file_path)
    try:
        with tokenize.open(path) as source_file:
            ast.parse(source_file.read(), filename=str(path))
        return True, None
    except Exception as exc:
        return False, str(exc)


def check_import(module_name: str) -> tuple[bool, str | None]:
    """Import one module while converting module-level exits into failures."""

    try:
        importlib.import_module(module_name)
        return True, None
    except KeyboardInterrupt:
        raise
    except BaseException as exc:
        return False, f"{type(exc).__name__}: {exc}"


def iter_importable_modules(
    root_dir: str | Path,
    python_files: Iterable[Path],
    *,
    package_name: str = "yolov8",
) -> Iterable[tuple[Path, str]]:
    """Yield formal package files and their canonical import names."""

    root = Path(root_dir).resolve()
    package_root = root / package_name
    for file_path in python_files:
        try:
            relative = file_path.resolve().relative_to(package_root)
        except ValueError:
            continue

        if "tests" in relative.parts:
            continue

        module_parts = relative.with_suffix("").parts
        if module_parts[-1] == "__init__":
            module_parts = module_parts[:-1]
        if not module_parts:
            yield file_path, package_name
            continue
        if not all(part.isidentifier() for part in module_parts):
            continue
        yield file_path, ".".join((package_name, *module_parts))


def find_module_name_conflicts(
    importable_modules: Iterable[tuple[Path, str]],
) -> dict[str, list[Path]]:
    """Return import names backed by more than one formal source file."""

    files_by_module: dict[str, list[Path]] = defaultdict(list)
    for file_path, module_name in importable_modules:
        files_by_module[module_name].append(file_path)
    return {
        module_name: paths
        for module_name, paths in files_by_module.items()
        if len(paths) > 1
    }


def scan_directory(
    root_dir: str | Path,
    *,
    import_checker: ImportChecker = check_import,
) -> dict[str, object]:
    """Run syntax checks over formal sources and imports over app modules."""

    root = Path(root_dir).resolve()
    python_files = sorted(iter_python_files(root))
    syntax_errors: list[tuple[str, str]] = []
    import_errors: list[tuple[str, str]] = []

    print(f"Scanning formal project sources in: {root}")
    print(f"Found {len(python_files)} Python files.")
    print("\n--- Phase 1: Syntax Check ---")
    for file_path in python_files:
        success, error = check_syntax(file_path)
        if not success:
            relative = str(file_path.relative_to(root))
            syntax_errors.append((relative, error or "unknown syntax error"))
            print(f"Syntax Error in {relative}: {error}")

    if syntax_errors:
        print(f"FAILED: Found {len(syntax_errors)} syntax errors.")
    else:
        print("[PASS] All formal source files passed syntax checks.")

    importable_modules = list(iter_importable_modules(root, python_files))
    module_name_conflicts = find_module_name_conflicts(importable_modules)
    print("\n--- Phase 2: Import Check (yolov8 package) ---")
    for module_name, paths in module_name_conflicts.items():
        relative_paths = ", ".join(str(path.relative_to(root)) for path in paths)
        print(f"Module Name Conflict for {module_name}: {relative_paths}")
    for file_path, module_name in importable_modules:
        success, error = import_checker(module_name)
        if not success:
            relative = str(file_path.relative_to(root))
            import_errors.append((relative, error or "unknown import error"))
            print(f"Import Error in {relative}: {error}")

    print("\n--- Analysis Report ---")
    if not syntax_errors and not import_errors and not module_name_conflicts:
        print("SUCCESS: Formal sources are structurally importable.")
    else:
        print(
            f"ISSUES FOUND: {len(syntax_errors)} syntax errors, "
            f"{len(import_errors)} import/runtime errors, "
            f"{len(module_name_conflicts)} module name conflicts."
        )

    return {
        "root": str(root),
        "files_checked": len(python_files),
        "modules_checked": len(importable_modules),
        "syntax_errors": syntax_errors,
        "import_errors": import_errors,
        "module_name_conflicts": module_name_conflicts,
    }


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    root = Path(args[0]).resolve() if args else PROJECT_ROOT
    result = scan_directory(root)
    return (
        1
        if result["syntax_errors"]
        or result["import_errors"]
        or result["module_name_conflicts"]
        else 0
    )


if __name__ == "__main__":
    raise SystemExit(main())
