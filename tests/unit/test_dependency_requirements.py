from __future__ import annotations

from importlib import metadata
from pathlib import Path

import pytest
from packaging.requirements import Requirement

from yolov8.utils.system import dependency_requirements as dependency_module


def test_load_requirements_supports_nested_files_markers_and_comments(tmp_path: Path) -> None:
    nested = tmp_path / "nested.txt"
    nested.write_text("demo[full]>=1.2,<2  # enabled\n", encoding="utf-8")
    root = tmp_path / "requirements.txt"
    root.write_text(
        "-r nested.txt\n"
        "windows-only>=3; sys_platform == 'win32'\n"
        "linux-only>=4; sys_platform == 'linux'\n",
        encoding="utf-8",
    )

    requirements = {requirement.name: requirement for requirement in dependency_module.load_requirements(root)}

    assert str(requirements["demo"].specifier) == "<2,>=1.2"
    assert ("windows-only" in requirements) is Requirement(
        "windows-only; sys_platform == 'win32'"
    ).marker.evaluate()
    assert ("linux-only" in requirements) is Requirement(
        "linux-only; sys_platform == 'linux'"
    ).marker.evaluate()


def test_load_requirements_rejects_recursive_includes(tmp_path: Path) -> None:
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text("-r second.txt\n", encoding="utf-8")
    second.write_text("-r first.txt\n", encoding="utf-8")

    with pytest.raises(ValueError, match="recursive requirements include"):
        dependency_module.load_requirements(first)


def test_inspect_requirement_checks_version_and_import(monkeypatch) -> None:
    monkeypatch.setattr(dependency_module.metadata, "version", lambda _name: "1.5.0")
    monkeypatch.setattr(dependency_module.importlib, "import_module", lambda _name: object())

    status = dependency_module.inspect_requirement(Requirement("demo>=1,<2"), import_name="demo_api")

    assert status.is_satisfied is True
    assert status.installed_version == "1.5.0"
    assert status.import_name == "demo_api"


def test_inspect_requirement_reports_missing_distribution_and_broken_import(monkeypatch) -> None:
    def missing(_name: str) -> str:
        raise metadata.PackageNotFoundError

    def broken(_name: str):
        raise OSError("missing runtime DLL")

    monkeypatch.setattr(dependency_module.metadata, "version", missing)
    monkeypatch.setattr(dependency_module.importlib, "import_module", broken)

    status = dependency_module.inspect_requirement(Requirement("demo>=2"))

    assert status.is_satisfied is False
    assert "not installed" in status.issue
    assert "missing runtime DLL" in status.issue


def test_default_import_names_cover_non_matching_distributions() -> None:
    assert dependency_module.default_import_name("opencv-python") == "cv2"
    assert dependency_module.default_import_name("Pillow") == "PIL"
    assert dependency_module.default_import_name("PySide6") == "PySide6"
    assert dependency_module.default_import_name("PySide6-Fluent-Widgets") == "qfluentwidgets"
    assert dependency_module.default_import_name("grpcio") == "grpc"
    assert dependency_module.default_import_name("paho-mqtt") == "paho.mqtt.client"
    assert dependency_module.default_import_name("scikit-learn") == "sklearn"
    assert dependency_module.default_import_name("umap-learn") == "umap"
    assert dependency_module.default_import_name("ordinary-package") == "ordinary_package"
