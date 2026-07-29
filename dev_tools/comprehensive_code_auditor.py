#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Repository Python code auditor.

The tool parses Python files without importing project code. By default it only
prints a report to stdout; files are written only when explicit output paths are
provided.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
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


class CodeAuditor:
    """Collect syntax, structure and dependency inventory for Python files."""

    def __init__(self, root_path: str | Path):
        self.root_path = Path(root_path).resolve()
        self.results: dict[str, Any] = {
            "summary": {
                "root": str(self.root_path),
                "total_files": 0,
                "total_lines": 0,
                "valid_files": 0,
                "invalid_files": 0,
            },
            "modules": {},
            "dependencies": {
                "internal": defaultdict(set),
                "external": set(),
                "missing": [],
            },
            "issues": {
                "syntax_errors": [],
                "file_errors": [],
            },
        }

    def scan_all_files(self) -> dict[str, Any]:
        for py_file in self._iter_python_files():
            rel_path = py_file.relative_to(self.root_path)
            file_info = self._analyze_file(py_file)
            self.results["modules"][str(rel_path)] = file_info
            self.results["summary"]["total_files"] += 1
            self.results["summary"]["total_lines"] += file_info.get("lines", 0)
            if file_info.get("is_valid", False):
                self.results["summary"]["valid_files"] += 1
            else:
                self.results["summary"]["invalid_files"] += 1
        return self.results

    def analyze_dependencies(self) -> None:
        for file_path, file_info in self.results["modules"].items():
            for _, import_name in file_info.get("imports", []):
                root_module = str(import_name).split(".")[0]
                if not root_module or root_module.startswith(("_", ".")):
                    continue
                if root_module == "yolov8":
                    parts = str(import_name).split(".")
                    target = parts[1] if len(parts) > 1 else root_module
                    self.results["dependencies"]["internal"][target].add(file_path)
                else:
                    self.results["dependencies"]["external"].add(root_module)

    def generate_report(self) -> str:
        summary = self.results["summary"]
        syntax_errors = self.results["issues"]["syntax_errors"]
        total_files = int(summary["total_files"] or 0)
        valid_files = int(summary["valid_files"] or 0)
        validity_rate = (valid_files / total_files * 100) if total_files else 0.0

        module_stats: dict[str, dict[str, int]] = defaultdict(
            lambda: {"files": 0, "lines": 0, "classes": 0, "functions": 0}
        )
        for file_path, file_info in self.results["modules"].items():
            module = file_path.split("\\")[0] if "\\" in file_path else file_path.split("/")[0]
            module_stats[module]["files"] += 1
            module_stats[module]["lines"] += int(file_info.get("lines", 0))
            module_stats[module]["classes"] += len(file_info.get("classes", []))
            module_stats[module]["functions"] += len(file_info.get("functions", []))

        lines = [
            "=" * 80,
            "YOLOv8 项目 Python 代码审计报告",
            "=" * 80,
            "",
            "## 一、总体统计",
            f"扫描目录: {summary['root']}",
            f"文件总数: {summary['total_files']}",
            f"总代码行数: {summary['total_lines']:,}",
            f"语法有效文件: {summary['valid_files']}",
            f"语法错误文件: {summary['invalid_files']}",
            f"语法有效率: {validity_rate:.1f}%",
            "",
            f"## 二、语法错误 ({len(syntax_errors)} 个)",
        ]

        if syntax_errors:
            for item in syntax_errors[:20]:
                lines.append(f"- {item['file']}:{item.get('line', '-')}: {item['message']}")
            if len(syntax_errors) > 20:
                lines.append(f"- 其余 {len(syntax_errors) - 20} 个语法错误已省略")
        else:
            lines.append("- 未发现语法错误")

        lines.extend(["", "## 三、模块统计"])
        for module, stats in sorted(module_stats.items(), key=lambda item: item[1]["lines"], reverse=True)[:40]:
            lines.append(
                f"- {module}: 文件 {stats['files']}，代码行 {stats['lines']:,}，类 {stats['classes']}，函数 {stats['functions']}"
            )

        external_deps = sorted(self.results["dependencies"]["external"])
        lines.extend(["", f"## 四、外部依赖 ({len(external_deps)} 个)"])
        lines.append(", ".join(external_deps[:60]) or "无")
        if len(external_deps) > 60:
            lines.append(f"其余 {len(external_deps) - 60} 个依赖已省略")

        internal_deps = self.results["dependencies"]["internal"]
        lines.extend(["", f"## 五、内部模块引用 ({len(internal_deps)} 个)"])
        for module, files in sorted(internal_deps.items(), key=lambda item: len(item[1]), reverse=True)[:40]:
            lines.append(f"- {module}: 被 {len(files)} 个文件引用")

        lines.extend(["", "## 六、质量结论"])
        if validity_rate == 100:
            lines.append("- 所有 Python 文件语法检查通过")
        elif validity_rate >= 95:
            lines.append("- 大部分文件语法正常，仍需优先处理少量语法错误")
        else:
            lines.append("- 存在较多语法错误，建议暂停功能开发并先修复基础质量问题")
        return "\n".join(lines)

    def to_jsonable_results(self) -> dict[str, Any]:
        return {
            "summary": self.results["summary"],
            "issues": self.results["issues"],
            "dependencies": {
                "internal": {key: sorted(value) for key, value in self.results["dependencies"]["internal"].items()},
                "external": sorted(self.results["dependencies"]["external"]),
                "missing": self.results["dependencies"]["missing"],
            },
        }

    def _iter_python_files(self):
        for py_file in self.root_path.rglob("*.py"):
            rel_parts = py_file.relative_to(self.root_path).parts
            if any(part in SKIP_ANYWHERE_DIR_NAMES for part in rel_parts):
                continue
            if rel_parts and rel_parts[0] in SKIP_ROOT_DIR_NAMES:
                continue
            yield py_file

    def _analyze_file(self, file_path: Path) -> dict[str, Any]:
        info: dict[str, Any] = {
            "path": str(file_path),
            "is_valid": False,
            "lines": 0,
            "imports": [],
            "classes": [],
            "functions": [],
            "issues": [],
        }
        try:
            content = _read_python_text(file_path)
            info["lines"] = len(content.splitlines())
            tree = ast.parse(content)
            info["is_valid"] = True
        except SyntaxError as exc:
            issue = {"type": "syntax_error", "line": exc.lineno, "message": exc.msg}
            info["issues"].append(issue)
            self.results["issues"]["syntax_errors"].append(
                {"file": str(file_path.relative_to(self.root_path)), "line": exc.lineno, "message": exc.msg}
            )
            return info
        except Exception as exc:
            issue = {"type": "file_error", "message": str(exc)}
            info["issues"].append(issue)
            self.results["issues"]["file_errors"].append(
                {
                    "file": str(file_path.relative_to(self.root_path)),
                    "message": str(exc),
                }
            )
            return info

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    info["imports"].append(("import", alias.name))
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                for alias in node.names:
                    import_path = f"{module}.{alias.name}" if module else alias.name
                    info["imports"].append(("from", import_path))
            elif isinstance(node, ast.ClassDef):
                info["classes"].append(node.name)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                info["functions"].append(node.name)
        return info


def _read_python_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return path.read_text(encoding="utf-8")


def _default_root() -> Path:
    cwd = Path.cwd()
    package_root = cwd / "yolov8"
    return package_root if package_root.exists() else cwd


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="审计 Python 代码语法、结构与依赖。")
    parser.add_argument("root", nargs="?", type=Path, default=_default_root(), help="要审计的目录，默认扫描当前仓库的 yolov8 目录。")
    parser.add_argument("--report-file", type=Path, default=None, help="可选：将文本报告写入指定路径。")
    parser.add_argument("--json-file", type=Path, default=None, help="可选：将 JSON 摘要写入指定路径。")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    auditor = CodeAuditor(args.root)
    auditor.scan_all_files()
    auditor.analyze_dependencies()
    report = auditor.generate_report()
    print(report)

    if args.report_file:
        args.report_file.parent.mkdir(parents=True, exist_ok=True)
        args.report_file.write_text(report + "\n", encoding="utf-8")
        print(f"\n文本报告已写入: {args.report_file}")

    if args.json_file:
        args.json_file.parent.mkdir(parents=True, exist_ok=True)
        args.json_file.write_text(
            json.dumps(auditor.to_jsonable_results(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"JSON 摘要已写入: {args.json_file}")

    return 1 if auditor.results["summary"]["invalid_files"] else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
