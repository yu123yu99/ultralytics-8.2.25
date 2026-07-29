import re
from pathlib import Path
from urllib.parse import unquote

from yolov8.utils.common.repo_hygiene import (
    iter_text_encoding_issues,
    load_text_encoding_guard_config,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MARKDOWN_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
MARKDOWN_LINK_ROOTS = (
    PROJECT_ROOT / "README.md",
    PROJECT_ROOT / "docs",
    PROJECT_ROOT / "support",
)

def test_pytest_configuration_uses_single_ini_source():
    pyproject_text = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    pytest_text = (PROJECT_ROOT / "pytest.ini").read_text(encoding="utf-8")

    assert "[tool.pytest.ini_options]" not in pyproject_text
    assert "[pytest]" in pytest_text
    assert "qt_api = pyside6" in pytest_text.lower()
    assert "--strict-markers" in pytest_text


def test_project_text_files_have_no_known_mojibake_or_private_use_chars():
    config = load_text_encoding_guard_config(PROJECT_ROOT / "config" / "repo_hygiene.yaml")
    issues = list(iter_text_encoding_issues(PROJECT_ROOT, config))

    formatted = [
        f"{issue.path.relative_to(PROJECT_ROOT)}:{issue.line_number or '-'}: {issue.kind} {issue.detail}".rstrip()
        for issue in issues
    ]
    assert formatted == []


def _iter_project_markdown_files():
    for root in MARKDOWN_LINK_ROOTS:
        if root.is_file():
            yield root
            continue
        for path in root.rglob("*.md"):
            yield path


def test_project_markdown_local_links_resolve():
    hits: list[str] = []

    for path in _iter_project_markdown_files():
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            for match in MARKDOWN_LINK_RE.finditer(line):
                target = unquote(match.group(1).split("#", 1)[0].strip())
                if (
                    not target
                    or re.match(r"^[a-z][a-z0-9+.-]*:", target, flags=re.IGNORECASE)
                    or target.startswith("#")
                ):
                    continue
                if target.startswith("<") and target.endswith(">"):
                    target = target[1:-1]
                if not (path.parent / target).resolve().exists():
                    hits.append(f"{path.relative_to(PROJECT_ROOT)}:{lineno}: {target}")

    assert hits == []


def test_dev_scanners_skip_pytest_tmp_syntax_fixtures(tmp_path, capsys):
    from dev_tools.code_auditor import ComprehensiveCodeAuditor
    from dev_tools.code_scanner import scan_directory
    from dev_tools.comprehensive_code_auditor import CodeAuditor

    root = tmp_path / "repo"
    fixture_dir = root / "tests" / "pytest_tmp" / "intentional_bad_syntax"
    package_models_dir = root / "yolov8" / "models"
    root_models_dir = root / "models"
    packaged_dir = root / "deploy_package" / "YOLO_Vision_Center"
    fixture_dir.mkdir(parents=True)
    package_models_dir.mkdir(parents=True)
    root_models_dir.mkdir(parents=True)
    packaged_dir.mkdir(parents=True)
    (root / "good.py").write_text("value = 1\n", encoding="utf-8")
    (package_models_dir / "model.py").write_text("MODEL = 1\n", encoding="utf-8")
    (fixture_dir / "bad.py").write_text("    broken\n", encoding="utf-8")
    (root_models_dir / "artifact.py").write_text("    packaged\n", encoding="utf-8")
    (packaged_dir / "vendored.py").write_text("    vendored\n", encoding="utf-8")

    scanner_results = scan_directory(root)
    focused_auditor = ComprehensiveCodeAuditor(root)
    focused_auditor.scan_directory()
    focused_report = focused_auditor.generate_report()
    comprehensive_results = CodeAuditor(root).scan_all_files()
    capsys.readouterr()

    assert scanner_results["invalid"] == 0
    assert scanner_results["valid"] == 2
    assert all("pytest_tmp" not in file_path for file_path in scanner_results["files"])
    assert focused_report["summary"]["syntax_errors"] == 0
    assert focused_report["summary"]["files_checked"] == 2
    assert comprehensive_results["summary"]["invalid_files"] == 0
    assert comprehensive_results["summary"]["valid_files"] == 2
    assert all("pytest_tmp" not in file_path for file_path in comprehensive_results["modules"])
    assert any("yolov8" in file_path and "models" in file_path for file_path in scanner_results["files"])
    assert all(not file_path.startswith("models") for file_path in scanner_results["files"])
    assert all(not file_path.startswith("deploy_package") for file_path in scanner_results["files"])


def test_requests_dependency_bounds_prevent_runtime_warning():
    requirements = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8")
    compact = re.sub(r"\s+", "", requirements)

    assert "requests>=2.28.0" in compact
    assert "urllib3>=1.21.1,<3.0.0" in compact
    assert "charset-normalizer>=2.0.0,<4.0.0" in compact
    assert "chardet>=3.0.2,<6.0.0" in compact
