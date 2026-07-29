from pathlib import Path

import yaml

from yolov8.utils.common import runtime_paths


def _create_installed_package(tmp_path: Path) -> Path:
    package_root = tmp_path / "site-packages" / "yolov8"
    weights_dir = package_root / "weights"
    weights_dir.mkdir(parents=True)
    (package_root / "__init__.py").write_text("", encoding="utf-8")
    (weights_dir / "yolov8n.pt").write_bytes(b"model")
    (package_root / "config.yaml").write_text(
        yaml.safe_dump(
            {"prediction": {"model_path": "yolov8/weights/yolov8n.pt"}},
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return package_root


def test_runtime_root_uses_source_checkout_without_explicit_override(
    tmp_path,
    monkeypatch,
):
    source_root = tmp_path / "source"
    package_root = source_root / "yolov8"
    package_root.mkdir(parents=True)
    (source_root / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    (package_root / "__init__.py").write_text("", encoding="utf-8")

    monkeypatch.setattr(runtime_paths, "PACKAGE_ROOT", package_root)
    monkeypatch.delenv(runtime_paths.PROJECT_ROOT_ENV, raising=False)
    monkeypatch.delenv(runtime_paths.RUNTIME_HOME_ENV, raising=False)

    assert runtime_paths.is_source_checkout()
    assert runtime_paths.get_runtime_root() == source_root.resolve()


def test_installed_runtime_uses_configured_home_and_packaged_asset(
    tmp_path,
    monkeypatch,
):
    package_root = _create_installed_package(tmp_path)
    runtime_home = tmp_path / "runtime-home"
    monkeypatch.setattr(runtime_paths, "PACKAGE_ROOT", package_root)
    monkeypatch.delenv(runtime_paths.PROJECT_ROOT_ENV, raising=False)
    monkeypatch.setenv(runtime_paths.RUNTIME_HOME_ENV, str(runtime_home))

    resolved = runtime_paths.resolve_runtime_path(
        "yolov8/weights/yolov8n.pt",
    )

    assert not runtime_paths.is_source_checkout()
    assert runtime_paths.get_runtime_root() == runtime_home.resolve()
    assert resolved == (package_root / "weights" / "yolov8n.pt").resolve()


def test_installed_health_checks_do_not_require_source_tree(
    tmp_path,
    monkeypatch,
):
    package_root = _create_installed_package(tmp_path)
    runtime_home = tmp_path / "runtime-home"
    monkeypatch.setattr(runtime_paths, "PACKAGE_ROOT", package_root)
    monkeypatch.delenv(runtime_paths.PROJECT_ROOT_ENV, raising=False)
    monkeypatch.setenv(runtime_paths.RUNTIME_HOME_ENV, str(runtime_home))

    from yolov8.utils.health_check.config_checks import find_missing_config_paths
    from yolov8.utils.health_check.runtime_checks import (
        _check_model_assets,
        _check_project_root,
        _check_pytest_config,
        _check_requirement_files,
    )

    assert _check_project_root(runtime_home).status == "ok"
    assert _check_pytest_config(runtime_home).status == "ok"
    assert _check_requirement_files(runtime_home).status == "ok"
    assert _check_model_assets(runtime_home).status == "ok"
    assert find_missing_config_paths(runtime_home) == []


def test_installed_config_path_health_accepts_packaged_default_model(
    tmp_path,
    monkeypatch,
):
    package_root = _create_installed_package(tmp_path)
    (package_root / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "vision": {
                    "depth": {
                        "model_path": "yolov8/weights/missing_midas.pt",
                    }
                }
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    runtime_home = tmp_path / "runtime-home"
    monkeypatch.setattr(runtime_paths, "PACKAGE_ROOT", package_root)
    monkeypatch.delenv(runtime_paths.PROJECT_ROOT_ENV, raising=False)
    monkeypatch.setenv(runtime_paths.RUNTIME_HOME_ENV, str(runtime_home))

    from yolov8.utils.health_check.config_checks import _check_config_paths

    result = _check_config_paths(runtime_home)

    assert result.status == "ok"
    assert "可选能力未启用：深度模型" in result.detail
