from pathlib import Path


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
