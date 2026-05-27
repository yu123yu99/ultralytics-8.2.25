from __future__ import annotations

from pathlib import Path

from yolov8.cli import VERSION


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROJECT_VERSION = "8.4.19"
OPENVINO_REQUIREMENT = "openvino>=2024.0.0"


def _read(relative_path: str) -> str:
    return (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")


def test_project_version_is_aligned_across_user_facing_files() -> None:
    assert VERSION == PROJECT_VERSION
    assert f"Ultralytics {PROJECT_VERSION}" in _read("README.md")
    assert f"version: {PROJECT_VERSION}" in _read("config.yaml")
    assert f"version: {PROJECT_VERSION}" in _read("yolov8/config.yaml")


def test_install_manifests_pin_supported_ultralytics_version() -> None:
    requirement_files = [
        "requirements.txt",
        "requirements-cpu.txt",
        "yolov8/requirements.txt",
        "yolov8/deployment/package/requirements.txt",
    ]

    for relative_path in requirement_files:
        content = _read(relative_path)
        assert f"ultralytics=={PROJECT_VERSION}" in content
        assert "ultralytics>=8.0.0" not in content


def test_openvino_requirement_wording_uses_current_runtime_package() -> None:
    checked_files = [
        "requirements-full.txt",
        "yolov8/requirements.txt",
        "yolov8/deployment/package/requirements.txt",
        "yolov8/utils/system/auto_setup.py",
        "yolov8/deployment/validation_utils.py",
        "yolov8/models/yolov5/backend.py",
        "yolov8/optimization/exporter.py",
        "yolov8/utils/openvino_availability.py",
    ]

    combined = "\n".join(_read(path) for path in checked_files)
    assert OPENVINO_REQUIREMENT in combined
    assert "openvino-dev" not in combined
    assert "2022.1.0" not in combined
    assert "openvino>=2023.0" not in combined
