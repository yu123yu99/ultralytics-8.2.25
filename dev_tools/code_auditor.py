#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Focused Python code auditor for syntax and simple source smells."""

from __future__ import annotations

import argparse
import ast
import io
import json
import sys
import tokenize
from collections import defaultdict
from pathlib import Path
from typing import Any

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


class ComprehensiveCodeAuditor:
    """Scan Python files without importing project modules."""

    def __init__(self, root_dir: str | Path):
        self.root_dir = Path(root_dir).resolve()
        self.issues: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.stats: dict[str, int] = defaultdict(int)
        self.modules_checked = 0
        self.imports_map: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def analyze_file(self, file_path: str | Path) -> None:
        """Analyze a single Python file."""

        path = Path(file_path)
        try:
            content = _read_python_text(path)
        except Exception as exc:
            self.issues["read_errors"].append({"file": str(path), "error": str(exc)})
            self.stats["read_errors"] += 1
            return

        try:
            tree = ast.parse(content, filename=str(path))
        except SyntaxError as exc:
            self.issues["syntax_errors"].append(
                {"file": str(path), "line": exc.lineno, "msg": str(exc.msg), "text": exc.text}
            )
            self.stats["syntax_errors"] += 1
            return

        self.stats["syntactically_valid"] += 1
        self._record_imports(tree, path)
        self._check_common_issues(content, path)
        self.modules_checked += 1

    def scan_directory(self, directory: str | Path | None = None) -> int:
        """Scan all Python files under a directory."""

        root = Path(directory).resolve() if directory else self.root_dir
        py_files = list(_iter_python_files(root))
        print(f"发现 {len(py_files)} 个 Python 文件")

        for index, py_file in enumerate(py_files, 1):
            if index % 100 == 0:
                print(f"进度: {index}/{len(py_files)}")
            self.analyze_file(py_file)
        return len(py_files)

    def generate_report(self) -> dict[str, Any]:
        """Generate a JSON-serializable audit report."""

        return {
            "summary": {
                "root": str(self.root_dir),
                "files_checked": self.modules_checked,
                "syntactically_valid": self.stats["syntactically_valid"],
                "syntax_errors": self.stats["syntax_errors"],
                "read_errors": self.stats["read_errors"],
                "long_lines": self.stats["long_lines"],
            },
            "issue_counts": {
                "syntax_errors": len(self.issues["syntax_errors"]),
                "bare_except": len(self.issues["bare_except"]),
                "todo_markers": len(self.issues["todos"]),
                "read_errors": len(self.issues["read_errors"]),
            },
            "issues": {key: value[:20] for key, value in self.issues.items()},
        }

    def _record_imports(self, tree: ast.AST, file_path: Path) -> None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.imports_map[str(file_path)].append(
                        {"type": "import", "module": alias.name, "line": node.lineno}
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.imports_map[str(file_path)].append(
                    {
                        "type": "from",
                        "module": node.module,
                        "names": [name.name for name in node.names],
                        "line": node.lineno,
                    }
                )

    def _check_common_issues(self, content: str, file_path: Path) -> None:
        for line_number, line in enumerate(content.splitlines(), 1):
            stripped = line.strip()
            if stripped == "except:":
                self.issues["bare_except"].append(
                    {"file": str(file_path), "line": line_number, "content": stripped}
                )
            if len(line) > 120:
                self.stats["long_lines"] += 1

        try:
            tokens = tokenize.generate_tokens(io.StringIO(content).readline)
            for token in tokens:
                if token.type != tokenize.COMMENT:
                    continue
                if any(marker in token.string for marker in ("TODO", "FIXME", "XXX")):
                    self.issues["todos"].append(
                        {"file": str(file_path), "line": token.start[0], "content": token.string.strip()}
                    )
        except tokenize.TokenError as exc:
            self.issues["tokenize_errors"].append({"file": str(file_path), "error": str(exc)})


def _read_python_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return path.read_text(encoding="utf-8")


def _iter_python_files(root: Path):
    for py_file in root.rglob("*.py"):
        rel_parts = py_file.relative_to(root).parts
        if any(part in SKIP_ANYWHERE_DIR_NAMES for part in rel_parts):
            continue
        if rel_parts and rel_parts[0] in SKIP_ROOT_DIR_NAMES:
            continue
        yield py_file


def _default_root() -> Path:
    cwd = Path.cwd()
    package_root = cwd / "yolov8"
    return package_root if package_root.exists() else cwd


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="审计 Python 语法和常见源码问题。")
    parser.add_argument("root", nargs="?", type=Path, default=_default_root(), help="要审计的目录，默认扫描当前仓库的 yolov8 目录。")
    parser.add_argument("--json-file", type=Path, default=None, help="可选：将审计报告写入指定 JSON 文件。")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    auditor = ComprehensiveCodeAuditor(args.root)
    total_files = auditor.scan_directory()
    report = auditor.generate_report()

    print("\n" + "=" * 60)
    print(f"审计完成，扫描 {total_files} 个文件")
    print("=" * 60)
    for key, value in report["summary"].items():
        print(f"{key}: {value}")
    print("\n问题分类:")
    for key, value in report["issue_counts"].items():
        print(f"{key}: {value}")

    if args.json_file:
        args.json_file.parent.mkdir(parents=True, exist_ok=True)
        args.json_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nJSON 报告已写入: {args.json_file}")

    return 1 if report["summary"]["syntax_errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
