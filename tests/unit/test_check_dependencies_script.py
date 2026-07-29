from pathlib import Path

import pytest

from support.scripts.check import check_dependencies as check_module


def test_check_dependencies_uses_project_relative_requirements(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)

    requirements = check_module.check_requirements()

    assert requirements["ultralytics"] == "==8.4.19"
    assert requirements["aiofiles"] == ">=23.0.0"
    assert requirements["PySide6-Fluent-Widgets"] == ">=1.0.0"


def test_check_requirements_parses_extras_comments_and_markers(tmp_path: Path) -> None:
    requirements_file = tmp_path / "requirements.txt"
    requirements_file.write_text(
        "demo[full]>=1.2,<2  # enabled\n"
        "windows-only>=3; sys_platform == 'win32'\n"
        "linux-only>=4; sys_platform == 'linux'\n",
        encoding="utf-8",
    )

    requirements = check_module.check_requirements(requirements_file)

    assert requirements["demo"] == "<2,>=1.2"
    assert ("windows-only" in requirements) is check_module.Requirement(
        "windows-only; sys_platform == 'win32'"
    ).marker.evaluate()
    assert ("linux-only" in requirements) is check_module.Requirement(
        "linux-only; sys_platform == 'linux'"
    ).marker.evaluate()


def test_check_requirements_rejects_invalid_lines(tmp_path: Path) -> None:
    requirements_file = tmp_path / "requirements.txt"
    requirements_file.write_text("not a valid requirement !!!\n", encoding="utf-8")

    with pytest.raises(ValueError, match="invalid requirement"):
        check_module.check_requirements(requirements_file)


def test_dependency_version_status_uses_distribution_metadata(monkeypatch) -> None:
    monkeypatch.setattr(check_module.metadata, "version", lambda name: "6.10.1")

    installed = check_module.get_installed_version("colorlog")
    compatible, status = check_module._version_status(installed, ">=6.0.0")

    assert installed == "6.10.1"
    assert compatible is True
    assert status == "[OK]"


def test_dependency_version_status_rejects_missing_or_incompatible_versions() -> None:
    assert check_module._version_status("not installed", ">=1") == (
        False,
        "[ERROR] 未安装",
    )
    assert check_module._version_status("1.0", ">=2") == (
        False,
        "[ERROR] 版本不兼容",
    )
