from __future__ import annotations

import builtins
import importlib.util
import sys
from pathlib import Path

import pytest


class DictConfig:
    def __init__(self, values: dict[str, object] | None = None) -> None:
        self.values = values or {}

    def get(self, key: str, default=None):
        return self.values.get(key, default)

    def save(self, path: str | Path) -> None:
        Path(path).write_text("deployment: {}\n", encoding="utf-8")


class TestLogger:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.infos: list[str] = []
        self.warnings: list[str] = []

    def error(self, message, *args, **_kwargs) -> None:
        self.errors.append(str(message) % args if args else str(message))

    def info(self, message, *args, **_kwargs) -> None:
        self.infos.append(str(message) % args if args else str(message))

    def warning(self, message, *args, **_kwargs) -> None:
        self.warnings.append(str(message) % args if args else str(message))


def _make_packager(tmp_path):
    from yolov8.deployment.packaging_utils import DeploymentPackager

    return DeploymentPackager(
        DictConfig(
            {
                "deployment.package_dir": str(tmp_path / "packages"),
                "project_health.expected_ultralytics_version": "8.4.19",
            }
        ),
        TestLogger(),
    )


def _import_run_script(script_path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_packager_rejects_missing_model_before_creating_package(tmp_path):
    packager = _make_packager(tmp_path)

    with pytest.raises(FileNotFoundError, match="Model artifact not found"):
        packager.create_package(
            str(tmp_path / "missing.onnx"),
            package_name="missing_pkg",
        )

    with pytest.raises(ValueError, match="optimized_model"):
        packager.create_package("", package_name="empty_model_pkg")

    assert not (tmp_path / "packages" / "missing_pkg").exists()
    assert not (tmp_path / "packages" / "empty_model_pkg").exists()


def test_generated_run_script_import_is_inert_and_checks_model_first(
    monkeypatch,
    tmp_path,
    capsys,
):
    packager = _make_packager(tmp_path)
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"onnx")
    package_dir = Path(
        packager.create_package(
            model_path,
            package_name="edge_pkg",
            include_dependencies=False,
        )
    )
    run_script = package_dir / "scripts" / "run_deployment.py"
    original_sys_path = list(sys.path)
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "ultralytics" or name.startswith("ultralytics."):
            raise AssertionError(
                "ultralytics must not be imported at import time"
            )
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    module = _import_run_script(run_script, "generated_deployment_script")
    captured = capsys.readouterr()

    assert captured.out == ""
    assert captured.err == ""
    assert sys.path == original_sys_path
    assert hasattr(module, "load_yolo")

    (package_dir / "models" / "model.onnx").unlink()
    monkeypatch.setattr(
        module,
        "load_yolo",
        lambda: pytest.fail("load_yolo should not run when model is missing"),
    )

    assert module.main() == 1
    assert "Model file not found" in capsys.readouterr().out


def test_generated_run_script_load_yolo_reports_missing_dependency(
    monkeypatch,
    tmp_path,
    capsys,
):
    packager = _make_packager(tmp_path)
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"pt")
    package_dir = Path(
        packager.create_package(
            model_path,
            package_name="torch_pkg",
            include_dependencies=False,
        )
    )
    module = _import_run_script(
        package_dir / "scripts" / "run_deployment.py",
        "generated_deployment_script_missing_dep",
    )
    original_import = builtins.__import__

    def missing_ultralytics(name, *args, **kwargs):
        if name == "ultralytics" or name.startswith("ultralytics."):
            raise ImportError("no ultralytics here")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_ultralytics)

    assert module.load_yolo() is None
    output = capsys.readouterr().out
    assert "Failed to import ultralytics" in output
    assert "pip install -r requirements.txt" in output
