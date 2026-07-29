"""Single-pass AST scanning primitives for the code analyzer."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Any


_MODULE_TYPES = ("utils", "core", "gui", "deployment", "optimization", "data")
_LOG_METHODS = {
    "critical",
    "debug",
    "error",
    "exception",
    "info",
    "log",
    "warning",
}
_CONFIG_NAMES = {
    "ConfigManager",
    "config",
    "get_config",
    "get_config_manager",
    "settings",
}
_ERROR_HANDLER_NAMES = {"ErrorHandler", "error_handler", "handle_error"}
_COMMON_INIT_NAMES = {"common_init", "init_common_modules"}
_TRY_NODES: tuple[type[ast.AST], ...] = tuple(
    filter(None, (ast.Try, getattr(ast, "TryStar", None)))
)


@dataclass(frozen=True, slots=True)
class FileAnalysis:
    path: Path
    module_type: str
    line_count: int
    class_count: int = 0
    function_count: int = 0
    import_count: int = 0
    parsed: bool = False
    error_handling: bool = False
    logging_usage: bool = False
    docstrings: bool = False
    type_hints: bool = False
    context_managers: bool = False
    statistics_tracking: bool = False
    config_usage: bool = False
    logger_usage: bool = False
    error_handler_usage: bool = False
    common_init_usage: bool = False
    create_pattern: bool = False
    issue: dict[str, Any] | None = None


def classify_module(file_path: Path, root_dir: Path) -> str:
    try:
        parts = file_path.resolve().relative_to(root_dir.resolve()).parts
    except ValueError:
        parts = file_path.parts
    lowered = tuple(part.lower() for part in parts)
    for module_type in _MODULE_TYPES:
        if module_type in lowered:
            return module_type
    return "other"


def is_test_file(file_path: Path, root_dir: Path) -> bool:
    try:
        relative = file_path.resolve().relative_to(root_dir.resolve())
    except ValueError:
        relative = Path(file_path.name)
    lowered_parts = tuple(part.lower() for part in relative.parts)
    name = file_path.name.lower()
    return (
        "tests" in lowered_parts
        or name.startswith("test_")
        or name.endswith("_test.py")
    )


def _issue(
    path: Path,
    issue_type: str,
    severity: str,
    description: str,
    *,
    line: int | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "type": issue_type,
        "file": str(path),
        "severity": severity,
        "description": description,
    }
    if line is not None:
        result["line"] = line
    return result


def _function_has_annotations(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    arguments = [
        *node.args.posonlyargs,
        *node.args.args,
        *node.args.kwonlyargs,
    ]
    if node.args.vararg is not None:
        arguments.append(node.args.vararg)
    if node.args.kwarg is not None:
        arguments.append(node.args.kwarg)
    return node.returns is not None or any(arg.annotation is not None for arg in arguments)


def _has_docstring(tree: ast.AST) -> bool:
    return any(
        isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        and ast.get_docstring(node, clean=False) is not None
        for node in ast.walk(tree)
    )


def analyze_source_file(
    file_path: Path,
    root_dir: Path,
    *,
    max_source_file_bytes: int,
) -> FileAnalysis:
    module_type = classify_module(file_path, root_dir)
    try:
        size = file_path.stat().st_size
    except OSError as exc:
        return FileAnalysis(
            file_path,
            module_type,
            0,
            issue=_issue(
                file_path,
                "read_error",
                "high",
                f"无法读取文件元数据: {exc}",
            ),
        )
    if size > max_source_file_bytes:
        return FileAnalysis(
            file_path,
            module_type,
            0,
            issue=_issue(
                file_path,
                "source_too_large",
                "medium",
                f"源码文件超过扫描上限 {max_source_file_bytes} 字节",
            ),
        )

    try:
        content = file_path.read_bytes().decode("utf-8-sig")
    except (OSError, UnicodeError) as exc:
        return FileAnalysis(
            file_path,
            module_type,
            0,
            issue=_issue(
                file_path,
                "read_error",
                "high",
                f"无法按 UTF-8 读取源码: {exc}",
            ),
        )

    line_count = len(content.splitlines())
    try:
        tree = ast.parse(content, filename=str(file_path))
    except SyntaxError as exc:
        return FileAnalysis(
            file_path,
            module_type,
            line_count,
            issue=_issue(
                file_path,
                "syntax_error",
                "high",
                exc.msg,
                line=exc.lineno,
            ),
        )

    nodes = tuple(ast.walk(tree))
    functions = tuple(
        node
        for node in nodes
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    )
    names = {
        node.id for node in nodes if isinstance(node, ast.Name)
    } | {
        node.attr for node in nodes if isinstance(node, ast.Attribute)
    } | {
        node.asname or node.name.rsplit(".", 1)[-1]
        for node in nodes
        if isinstance(node, ast.alias)
    }
    function_names = {node.name for node in functions}
    logging_usage = any(
        isinstance(node, ast.Attribute) and node.attr in _LOG_METHODS
        for node in nodes
    ) or bool({"logger", "logging"} & names)
    context_manager_methods = {"__enter__", "__exit__"} <= function_names

    return FileAnalysis(
        path=file_path,
        module_type=module_type,
        line_count=line_count,
        class_count=sum(isinstance(node, ast.ClassDef) for node in nodes),
        function_count=len(functions),
        import_count=sum(
            isinstance(node, (ast.Import, ast.ImportFrom)) for node in nodes
        ),
        parsed=True,
        error_handling=any(isinstance(node, _TRY_NODES) for node in nodes),
        logging_usage=logging_usage,
        docstrings=_has_docstring(tree),
        type_hints=any(
            isinstance(node, ast.AnnAssign) for node in nodes
        )
        or any(_function_has_annotations(node) for node in functions),
        context_managers=context_manager_methods
        or any(isinstance(node, (ast.With, ast.AsyncWith)) for node in nodes),
        statistics_tracking={"get_statistics", "reset_statistics"} <= function_names,
        config_usage=bool(_CONFIG_NAMES & names),
        logger_usage=logging_usage,
        error_handler_usage=bool(_ERROR_HANDLER_NAMES & names),
        common_init_usage=bool(_COMMON_INIT_NAMES & names),
        create_pattern=any(name.startswith("create_") for name in function_names),
    )


__all__ = [
    "FileAnalysis",
    "analyze_source_file",
    "classify_module",
    "is_test_file",
]
