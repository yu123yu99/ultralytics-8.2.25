#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lightweight Python syntax and import scanner."""

from __future__ import annotations

import argparse
import ast
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable

SKIP_ANYWHERE_DIR_NAMES = {
    "__pycache__",
    ".git",
    ".mypy_cache",
    ".pytest_basetemp",
    ".pytest_cache",
    ".pytest_tmp",
    ".ruff_cache",
    ".venv",
    "build",
    "cache",
    "datasets",
    "dist",
    "env",
    "htmlcov",
    "logs",
    "node_modules",
    "pytest_tmp",
    "runs",
    "site-packages",
    "temp",
    "test_runs",
    "tmp",
    "venv",
    "weights",
}
SKIP_ROOT_DIR_NAMES = {
    ".agent",
    ".cache",
    ".codegraph",
    ".idea",
    ".vscode",
    "blackbox_records",
    "deploy_package",
    "ecosystem_runtimes",
    "legacy_runtimes",
    "models",
    "scratch",
    "workspace",
}


def _read_python_text(file_path: Path) -> str:
    try:
        return file_path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return file_path.read_text(encoding="utf-8")


def check_syntax(file_path: str | Path) -> tuple[bool, str | None]:
    """Check whether a Python file can be parsed by ast."""

    path = Path(file_path)
    try:
        ast.parse(_read_python_text(path))
        return True, None
    except SyntaxError as exc:
        return False, f"语法错误，第 {exc.lineno} 行：{exc.msg}"
    except Exception as exc:
        return False, f"解析失败：{exc}"


def extract_imports(file_path: str | Path) -> list[tuple[str, str]]:
    """Extract import statements from a Python file without executing it."""

    path = Path(file_path)
    imports: list[tuple[str, str]] = []
    try:
        tree = ast.parse(_read_python_text(path))
    except Exception:
        return imports

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(("import", alias.name))
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for alias in node.names:
                imports.append(("from", f"{module}.{alias.name}" if module else alias.name))
    return imports


def iter_python_files(root_path: str | Path) -> Iterable[Path]:
    """Yield Python files under root_path while skipping transient directories."""

    root = Path(root_path)
    for py_file in root.rglob("*.py"):
        rel_parts = py_file.relative_to(root).parts
        if any(part in SKIP_ANYWHERE_DIR_NAMES for part in rel_parts):
            continue
        if rel_parts and rel_parts[0] in SKIP_ROOT_DIR_NAMES:
            continue
        yield py_file


def scan_directory(root_path: str | Path) -> dict:
    """Scan Python syntax and import inventory under a directory."""

    root = Path(root_path).resolve()
    results = {
        "root": str(root),
        "total": 0,
        "valid": 0,
        "invalid": 0,
        "errors": [],
        "imports": defaultdict(list),
        "files": [],
    }

    for py_file in iter_python_files(root):
        results["total"] += 1
        rel_path = py_file.relative_to(root)
        rel_text = str(rel_path)
        results["files"].append(rel_text)

        is_valid, error = check_syntax(py_file)
        if is_valid:
            results["valid"] += 1
            imports = extract_imports(py_file)
            if imports:
                results["imports"][rel_text] = imports
        else:
            results["invalid"] += 1
            results["errors"].append({"file": rel_text, "error": error})

    return results


def _default_root() -> Path:
    cwd = Path.cwd()
    package_root = cwd / "yolov8"
    return package_root if package_root.exists() else cwd


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="扫描 Python 文件语法和导入依赖。")
    parser.add_argument("root", nargs="?", type=Path, default=_default_root(), help="要扫描的目录，默认扫描当前仓库的 yolov8 目录。")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    root = args.root.resolve()
    results = scan_directory(root)

    print("代码扫描完成")
    print(f"扫描目录: {root}")
    print(f"文件总数: {results['total']}")
    print(f"语法有效: {results['valid']}")
    print(f"语法错误: {results['invalid']}")

    if results["errors"]:
        print("\n语法错误详情:")
        for item in results["errors"]:
            print(f"  {item['file']}: {item['error']}")
    else:
        print("\n所有 Python 文件语法检查通过。")

    external_imports: set[str] = set()
    internal_imports: set[str] = set()
    for imports in results["imports"].values():
        for _, import_name in imports:
            root_module = import_name.split(".")[0]
            if root_module == "yolov8":
                parts = import_name.split(".")
                if len(parts) > 1:
                    internal_imports.add(parts[1])
            elif root_module and not root_module.startswith(("_", ".")):
                external_imports.add(root_module)

    print(f"\n外部依赖数量: {len(external_imports)}")
    print(", ".join(sorted(external_imports)[:30]) or "无")
    print(f"\n内部模块引用数量: {len(internal_imports)}")
    print(", ".join(sorted(internal_imports)[:30]) or "无")
    return 1 if results["invalid"] else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
