"""Encoding-aware and thread-safe static analysis for Python modules."""

from __future__ import annotations

import ast
import threading
import tokenize
from pathlib import Path
from typing import TypeAlias

from yolov8.utils.common.hashing import hash_text
from yolov8.utils.model.module_registry_types import FunctionInfo

FunctionNode: TypeAlias = ast.FunctionDef | ast.AsyncFunctionDef
AnalysisResult: TypeAlias = tuple[
    list[FunctionInfo],
    list[str],
    set[str],
    set[str],
    int,
]


class ModuleAnalysisError(RuntimeError):
    """Raised when a Python source file cannot be decoded or parsed."""


class _ComplexityVisitor(ast.NodeVisitor):
    """Calculate complexity without charging nested callables to their parent."""

    def __init__(self, root: FunctionNode) -> None:
        self.root = root
        self.complexity = 1

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if node is self.root:
            self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        if node is self.root:
            self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        return

    def visit_Lambda(self, node: ast.Lambda) -> None:
        return

    def visit_If(self, node: ast.If) -> None:
        self.complexity += 1
        self.generic_visit(node)

    def visit_IfExp(self, node: ast.IfExp) -> None:
        self.complexity += 1
        self.generic_visit(node)

    def visit_For(self, node: ast.For) -> None:
        self.complexity += 1
        self.generic_visit(node)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self.complexity += 1
        self.generic_visit(node)

    def visit_While(self, node: ast.While) -> None:
        self.complexity += 1
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        self.complexity += 1
        self.generic_visit(node)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        self.complexity += max(len(node.values) - 1, 0)
        self.generic_visit(node)

    def visit_comprehension(self, node: ast.comprehension) -> None:
        self.complexity += 1 + len(node.ifs)
        self.generic_visit(node)

    def visit_Match(self, node: ast.Match) -> None:
        self.complexity += len(node.cases)
        self.generic_visit(node)


class ModuleAnalyzer:
    """Analyze Python source without importing or executing it."""

    def __init__(self) -> None:
        self.ast_cache: dict[str, ast.AST] = {}
        self._lock = threading.RLock()

    def analyze_file(self, file_path: str | Path) -> AnalysisResult:
        """Decode, parse, and statically analyze one Python source file."""
        path = Path(file_path)
        cache_key = str(path.resolve())
        try:
            with tokenize.open(path) as stream:
                content = stream.read()
            tree = ast.parse(content, filename=str(path), type_comments=True)
        except (OSError, SyntaxError, UnicodeError, LookupError) as exc:
            raise ModuleAnalysisError(f"无法分析 Python 文件 {path}: {exc}") from exc

        functions: list[FunctionInfo] = []
        classes: list[str] = []
        dependencies: set[str] = set()
        imports: set[str] = set()

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                functions.append(self._analyze_function(node))
            elif isinstance(node, ast.ClassDef):
                classes.append(node.name)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    imports.add(alias.name)
                    dependencies.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                prefix = "." * node.level
                imported_module = f"{prefix}{node.module or ''}"
                if node.module:
                    imports.add(imported_module)
                    dependencies.add(imported_module)
                else:
                    for alias in node.names:
                        relative_name = (
                            prefix if alias.name == "*" else f"{prefix}{alias.name}"
                        )
                        imports.add(relative_name)
                        dependencies.add(relative_name)

        functions.sort(key=lambda item: (item.line_number, item.name))
        lines_of_code = sum(
            1
            for line in content.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
        with self._lock:
            self.ast_cache[cache_key] = tree
        return functions, classes, dependencies, imports, lines_of_code

    def get_module_description(self, file_path: str | Path) -> str:
        """Return the cached module docstring after a successful analysis."""
        cache_key = str(Path(file_path).resolve())
        with self._lock:
            tree = self.ast_cache.get(cache_key)
        return (ast.get_docstring(tree) or "") if tree is not None else ""

    def clear_cache(self, file_path: str | Path | None = None) -> None:
        """Release one cached tree or all analyzer state."""
        with self._lock:
            if file_path is None:
                self.ast_cache.clear()
            else:
                self.ast_cache.pop(str(Path(file_path).resolve()), None)

    def _analyze_function(self, node: FunctionNode) -> FunctionInfo:
        semantic_tree = ast.dump(
            node,
            annotate_fields=True,
            include_attributes=False,
        )
        normalized_source = "\n".join(ast.unparse(statement) for statement in node.body)
        return FunctionInfo(
            name=node.name,
            signature=self._get_function_signature(node),
            docstring=ast.get_docstring(node),
            line_number=node.lineno,
            complexity=self._calculate_complexity(node),
            hash_value=hash_text(semantic_tree),
            normalized_source=normalized_source,
            end_line_number=getattr(node, "end_lineno", node.lineno),
            is_async=isinstance(node, ast.AsyncFunctionDef),
        )

    @staticmethod
    def _get_function_signature(node: FunctionNode) -> str:
        try:
            arguments = ast.unparse(node.args)
            return_annotation = (
                f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
            )
        except (AttributeError, ValueError):
            arguments = ", ".join(arg.arg for arg in node.args.args)
            return_annotation = ""
        return f"{node.name}({arguments}){return_annotation}"

    @staticmethod
    def _calculate_complexity(node: FunctionNode) -> int:
        visitor = _ComplexityVisitor(node)
        visitor.visit(node)
        return visitor.complexity


__all__ = ["AnalysisResult", "ModuleAnalysisError", "ModuleAnalyzer"]
