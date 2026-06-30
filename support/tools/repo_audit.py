"""
Repository-wide static audit (file-by-file).

Goal:
  - Enumerate *all* code/config files in the repo
  - For each file, run lightweight checks to assess:
      * syntax validity (Python)
      * obvious placeholder/incomplete implementations
      * suspicious patterns (TODO/FIXME, pass-only bodies, NotImplementedError, bare except, etc.)
      * import statements inventory (best-effort; does not execute imports)
  - Emit per-file findings to JSON and a human-readable Markdown report.

This script is intentionally conservative: it never imports project code.
"""

from __future__ import annotations

import ast
import io
import json
import os
import re
import sys
import tokenize
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


RE_FLAGS = re.IGNORECASE | re.MULTILINE

PLACEHOLDER_PATTERNS: list[tuple[str, str]] = [
    # NOTE: keep these as regex-only patterns for non-Python files.
    # For Python, prefer AST-based detection to avoid false positives inside strings/templates.
    ("TODO/FIXME", r"\b(TODO|FIXME|XXX)\b"),
    ("NotImplementedError", r"\bNotImplementedError\b"),
    ("debug breakpoint", r"\b(breakpoint\(\)|pdb\.set_trace\(\))\b"),
]


@dataclass
class Finding:
    kind: str
    message: str
    line: int | None = None
    column: int | None = None
    excerpt: str | None = None


@dataclass
class FileReport:
    path: str
    rel_path: str
    size_bytes: int
    kind: str
    findings: list[Finding] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)


def iter_files(root: Path) -> Iterable[Path]:
    # Define "code/config" surface we will audit.
    exts = {
        ".py",
        ".yaml",
        ".yml",
        ".json",
        ".ini",
        ".cfg",
        ".toml",
        ".md",  # docs presence and task markers
        ".ui",
        ".qrc",
        ".sh",
    }

    skip_anywhere_dirs = {
        ".git",
        "__pycache__",
        ".venv",
        "venv",
        "env",
    }
    skip_root_dirs = {
        ".agent",
        ".cache",
        ".codegraph",
        ".idea",
        ".pytest_cache",
        ".vscode",
        "blackbox_records",
        "build",
        "cache",
        "datasets",
        "deploy_package",
        "dist",
        "ecosystem_runtimes",
        "htmlcov",
        "legacy_runtimes",
        "runs",
        "temp",
        "logs",
        "models",
        "scratch",
        "weights",
        "workspace",
    }
    skip_prefixes = {
        ("tests", ".pytest_basetemp"),
        ("tests", ".pytest_tmp"),
        ("tests", "pytest_tmp"),
        ("yolov8", "runs"),
        ("yolov8", "temp"),
        ("yolov8", "test_assets"),
        ("yolov8", "test_data"),
        ("yolov8", "weights"),
    }

    for p in root.rglob("*"):
        if p.is_dir():
            continue
        rel_parts = p.relative_to(root).parts
        if any(part in skip_anywhere_dirs for part in rel_parts):
            continue
        if rel_parts and rel_parts[0] in skip_root_dirs:
            continue
        if any(rel_parts[: len(prefix)] == prefix for prefix in skip_prefixes):
            continue
        if p.suffix.lower() in exts:
            yield p


def read_text(p: Path) -> str | None:
    try:
        return p.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        try:
            return p.read_text(encoding="utf-8")
        except Exception:
            return None
    except Exception:
        return None


def add_regex_findings(text: str, report: FileReport) -> None:
    for kind, pat in PLACEHOLDER_PATTERNS:
        for m in re.finditer(pat, text, flags=RE_FLAGS):
            # compute line/col
            start = m.start()
            line = text.count("\n", 0, start) + 1
            col = start - (text.rfind("\n", 0, start) + 1)
            excerpt = text.splitlines()[line - 1].strip() if 0 <= line - 1 < len(text.splitlines()) else None
            report.findings.append(Finding(kind=kind, message=f"Matched pattern: {pat}", line=line, column=col, excerpt=excerpt))


def _name_of(node: ast.AST | None) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _name_of(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""


def _has_decorator(node: ast.FunctionDef | ast.AsyncFunctionDef, name: str) -> bool:
    return any(_name_of(decorator) == name or _name_of(decorator).endswith(f".{name}") for decorator in node.decorator_list)


def _is_protocol_class(node: ast.ClassDef) -> bool:
    return any(_name_of(base) == "Protocol" or _name_of(base).endswith(".Protocol") for base in node.bases)


def _is_not_implemented_raise(node: ast.Raise) -> bool:
    exc = node.exc
    if isinstance(exc, ast.Name):
        return exc.id == "NotImplementedError"
    if isinstance(exc, ast.Call):
        return _name_of(exc.func) == "NotImplementedError"
    return False


def _is_debug_breakpoint_call(node: ast.Call) -> bool:
    return _name_of(node.func) in {"breakpoint", "pdb.set_trace"}


def _enclosing_function(
    node: ast.AST,
    parent_by_id: dict[int, ast.AST],
) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    current = parent_by_id.get(id(node))
    while current is not None:
        if isinstance(current, ast.FunctionDef | ast.AsyncFunctionDef):
            return current
        current = parent_by_id.get(id(current))
    return None


def _add_python_comment_findings(text: str, report: FileReport) -> None:
    todo_fixme_pattern = re.compile(r"\b(?:TODO|FIXME)\b", flags=re.IGNORECASE)
    xxx_pattern = re.compile(r"\bXXX\b")

    try:
        tokens = tokenize.generate_tokens(io.StringIO(text).readline)
        for token in tokens:
            if token.type != tokenize.COMMENT:
                continue
            matches = list(todo_fixme_pattern.finditer(token.string)) + list(xxx_pattern.finditer(token.string))
            for match in sorted(matches, key=lambda item: item.start()):
                line, column = token.start[0], token.start[1] + match.start()
                report.findings.append(
                    Finding(
                        kind="TODO/FIXME",
                        message="Matched TODO/FIXME marker in Python comment",
                        line=line,
                        column=column,
                        excerpt=token.line.strip(),
                    )
                )
    except tokenize.TokenError:
        return


def audit_python(p: Path, text: str, report: FileReport) -> None:
    report.kind = "python"
    try:
        tree = ast.parse(text, filename=str(p))
        report.stats["syntax_ok"] = True
    except SyntaxError as e:
        report.stats["syntax_ok"] = False
        report.findings.append(
            Finding(
                kind="SyntaxError",
                message=str(e.msg),
                line=getattr(e, "lineno", None),
                column=getattr(e, "offset", None),
                excerpt=(e.text or "").strip() if getattr(e, "text", None) else None,
            )
        )
        return

    # Imports inventory (best-effort; purely syntactic)
    imports: list[str] = []
    from_imports: list[str] = []
    func_count = 0
    class_count = 0
    pass_count = 0
    raise_count = 0
    parent_by_id: dict[int, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_by_id[id(child)] = parent

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for n in node.names:
                imports.append(n.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            from_imports.append(mod)
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            func_count += 1
            # flag "empty" function bodies that are only `pass` or `...`
            body = node.body or []
            parent = parent_by_id.get(id(node))
            is_protocol_method = isinstance(parent, ast.ClassDef) and _is_protocol_class(parent)
            is_abstract_method = _has_decorator(node, "abstractmethod")
            is_contract_method = is_protocol_method or is_abstract_method
            if len(body) == 1 and isinstance(body[0], ast.Pass) and not is_contract_method:
                report.findings.append(
                    Finding(
                        kind="IncompleteImplementation",
                        message=f"Function '{node.name}' body is only 'pass'",
                        line=node.lineno,
                        column=node.col_offset,
                    )
                )
            if (
                len(body) == 1
                and isinstance(body[0], ast.Expr)
                and isinstance(getattr(body[0], "value", None), ast.Constant)
                and body[0].value.value is Ellipsis
                and not is_contract_method
            ):
                report.findings.append(
                    Finding(
                        kind="IncompleteImplementation",
                        message=f"Function '{node.name}' body is only '...'",
                        line=node.lineno,
                        column=node.col_offset,
                    )
                )
        elif isinstance(node, ast.ClassDef):
            class_count += 1
        elif isinstance(node, ast.Pass):
            pass_count += 1
        elif isinstance(node, ast.Raise):
            raise_count += 1
            enclosing_function = _enclosing_function(node, parent_by_id)
            is_abstract_raise = enclosing_function is not None and _has_decorator(enclosing_function, "abstractmethod")
            if _is_not_implemented_raise(node) and not is_abstract_raise:
                report.findings.append(
                    Finding(
                        kind="NotImplementedError",
                        message="Raises NotImplementedError",
                        line=getattr(node, "lineno", None),
                        column=getattr(node, "col_offset", None),
                    )
                )
        elif isinstance(node, ast.Call) and _is_debug_breakpoint_call(node):
            report.findings.append(
                Finding(
                    kind="debug breakpoint",
                    message="Debug breakpoint call left in Python code",
                    line=getattr(node, "lineno", None),
                    column=getattr(node, "col_offset", None),
                )
            )

        # More reliable "incomplete / risky" checks
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            report.findings.append(
                Finding(
                    kind="BareExcept",
                    message="Bare except handler (except:). Catch specific exceptions to avoid swallowing unexpected errors.",
                    line=getattr(node, "lineno", None),
                    column=getattr(node, "col_offset", None),
                )
            )
    report.stats.update(
        {
            "imports": sorted(set(imports)),
            "from_imports": sorted(set(from_imports)),
            "function_defs": func_count,
            "class_defs": class_count,
            "pass_nodes": pass_count,
            "raise_nodes": raise_count,
        }
    )

    _add_python_comment_findings(text, report)


def audit_textual(p: Path, text: str, report: FileReport) -> None:
    # Config/docs: only regex findings and basic sanity signals
    report.kind = p.suffix.lower().lstrip(".") or "text"
    report.stats["nonempty"] = bool(text.strip())
    add_regex_findings(text, report)


def audit_file(root: Path, p: Path) -> FileReport:
    rel = str(p.relative_to(root)).replace("\\", "/")
    report = FileReport(
        path=str(p),
        rel_path=rel,
        size_bytes=p.stat().st_size if p.exists() else 0,
        kind="unknown",
    )
    text = read_text(p)
    if text is None:
        report.kind = "binary_or_unreadable"
        report.findings.append(Finding(kind="ReadError", message="Could not decode file as UTF-8/UTF-8-SIG"))
        return report

    if p.suffix.lower() == ".py":
        audit_python(p, text, report)
    else:
        audit_textual(p, text, report)
    return report


def severity_score(rep: FileReport) -> int:
    # Higher = more urgent
    score = 0
    for f in rep.findings:
        if f.kind in {"SyntaxError", "ReadError"}:
            score += 100
        elif f.kind == "IncompleteImplementation":
            score += 50
        elif f.kind in {"NotImplementedError"}:
            score += 40
        elif f.kind == "BareExcept":
            score += 20
        elif f.kind in {"debug breakpoint"}:
            score += 20
        elif f.kind in {"TODO/FIXME", "pass statement"}:
            score += 5
        else:
            score += 1
    # empty configs/docs are mildly suspicious
    if rep.kind in {"yaml", "yml", "json", "ini", "cfg", "toml"} and rep.stats.get("nonempty") is False:
        score += 10
    return score


def write_reports(out_dir: Path, reports: list[FileReport]) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = out_dir / f"audit_{ts}.json"
    md_path = out_dir / f"audit_{ts}.md"

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "root": str(Path.cwd()),
        "file_count": len(reports),
        "reports": [
            {
                **asdict(r),
                "severity": severity_score(r),
            }
            for r in reports
        ],
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown summary
    top = sorted(reports, key=lambda r: severity_score(r), reverse=True)
    lines: list[str] = []
    lines.append(f"# Repo Audit Report\n")
    lines.append(f"- Generated: `{payload['generated_at']}`\n")
    lines.append(f"- Files audited: **{len(reports)}**\n")
    lines.append("\n## Top issues (by severity)\n")
    for r in top[:200]:
        sev = severity_score(r)
        if sev <= 0:
            continue
        lines.append(f"### {r.rel_path} (severity {sev})\n")
        for f in r.findings[:50]:
            loc = ""
            if f.line is not None:
                loc = f" (L{f.line}" + (f":{f.column}" if f.column is not None else "") + ")"
            ex = f" — `{f.excerpt}`" if f.excerpt else ""
            lines.append(f"- **{f.kind}**{loc}: {f.message}{ex}\n")
        if len(r.findings) > 50:
            lines.append(f"- ... {len(r.findings) - 50} more findings\n")
        lines.append("\n")

    lines.append("\n## Per-file index\n")
    for r in sorted(reports, key=lambda x: x.rel_path):
        sev = severity_score(r)
        lines.append(f"- `{r.rel_path}` — kind={r.kind}, size={r.size_bytes}, findings={len(r.findings)}, severity={sev}\n")

    md_path.write_text("".join(lines), encoding="utf-8")
    return json_path, md_path


def main(argv: list[str]) -> int:
    root = Path(argv[1]).resolve() if len(argv) > 1 else Path.cwd().resolve()
    out_dir = Path(argv[2]).resolve() if len(argv) > 2 else (root / "temp" / "audit_reports")

    files = list(iter_files(root))
    reports: list[FileReport] = []
    for i, p in enumerate(files, start=1):
        rep = audit_file(root, p)
        reports.append(rep)
        if i % 200 == 0:
            print(f"[audit] {i}/{len(files)} files scanned...", file=sys.stderr)

    json_path, md_path = write_reports(out_dir, reports)
    print(f"[audit] done. json={json_path} md={md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
