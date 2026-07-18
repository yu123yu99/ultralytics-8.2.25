import re
from pathlib import Path
from urllib.parse import unquote

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = PROJECT_ROOT / "yolov8"

SKIP_DIR_NAMES = {
    "__pycache__",
    ".git",
    ".idea",
    ".pytest_cache",
    ".vscode",
    "cache",
    "datasets",
    "htmlcov",
    "logs",
    "models",
    "runs",
    "temp",
    "tmp",
    "weights",
}

TEXT_SUFFIXES = {".py", ".ini", ".toml", ".yaml", ".yml", ".md", ".txt", ".ps1"}
MARKDOWN_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
MARKDOWN_LINK_ROOTS = (
    PROJECT_ROOT / "README.md",
    PROJECT_ROOT / "docs",
    PROJECT_ROOT / "support",
)

KNOWN_MOJIBAKE_TOKENS = (
    "\u9225",
    "\u9234",
    "\u9242",
    "\u95b3",
    "\u95b4",
    "\u93cd\u56e7",
    "\u93bd\u52eb",
    "\u934d\u5fd5\u792c",
    "\u95c1",
    "\u6d93\u3126",
    "\u9359\u5fd5",
    "\u9429\ue1bd\u7223\u59ab\u20ac\u5a34?",
    "\ufffd",
)


def _iter_text_files():
    roots = (SOURCE_ROOT, PROJECT_ROOT / "main.py", PROJECT_ROOT / "pytest.ini", PROJECT_ROOT / "pyproject.toml")
    for root in roots:
        if root.is_file():
            yield root
            continue

        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
                continue
            if any(part in SKIP_DIR_NAMES for part in path.relative_to(PROJECT_ROOT).parts):
                continue
            yield path


def test_pytest_configuration_uses_single_ini_source():
    pyproject_text = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    pytest_text = (PROJECT_ROOT / "pytest.ini").read_text(encoding="utf-8")

    assert "[tool.pytest.ini_options]" not in pyproject_text
    assert "[pytest]" in pytest_text
    assert "qt_api = pyside6" in pytest_text.lower()
    assert "--strict-markers" in pytest_text


def test_project_text_files_have_no_known_mojibake_or_private_use_chars():
    hits: list[str] = []

    for path in _iter_text_files():
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            hits.append(f"{path.relative_to(PROJECT_ROOT)}: 不是 UTF-8 文本")
            continue

        for lineno, line in enumerate(text.splitlines(), 1):
            bad_tokens = [token for token in KNOWN_MOJIBAKE_TOKENS if token in line]
            has_private_use_char = any(0xE000 <= ord(char) <= 0xF8FF for char in line)
            if bad_tokens or has_private_use_char:
                escaped_tokens = [token.encode("unicode_escape").decode("ascii") for token in bad_tokens]
                hits.append(
                    f"{path.relative_to(PROJECT_ROOT)}:{lineno}: "
                    f"tokens={escaped_tokens}, private_use={has_private_use_char}"
                )

    assert hits == []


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
