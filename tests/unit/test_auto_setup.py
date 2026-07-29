from __future__ import annotations

import logging
from pathlib import Path

import yaml

from yolov8.utils.system import auto_setup as auto_setup_module
from yolov8.utils.system.dependency_requirements import DependencyStatus


class _Config:
    def __init__(self, values: dict[str, object], config_file: Path | None = None) -> None:
        self.values = values
        self._config_file = config_file

    def get(self, key: str, default=None):
        return self.values.get(key, default)


def _setup(tmp_path: Path, values: dict[str, object]) -> auto_setup_module.AutoSetup:
    config_file = tmp_path / "config.yaml"
    return auto_setup_module.AutoSetup(
        _Config(values, config_file),
        logging.getLogger("test-auto-setup"),
        project_root=tmp_path,
    )


def test_auto_setup_resolves_paths_from_project_not_current_directory(monkeypatch, tmp_path: Path) -> None:
    project_root = tmp_path / "project"
    foreign_cwd = tmp_path / "elsewhere"
    project_root.mkdir()
    foreign_cwd.mkdir()
    monkeypatch.chdir(foreign_cwd)
    setup = _setup(project_root, {"paths.root": ".", "auto_setup.directories": ["runs", "logs"]})

    results = setup.ensure_directories()

    assert setup.base_dir == project_root.resolve()
    assert all(results.values())
    assert (project_root / "runs").is_dir()
    assert (project_root / "logs").is_dir()
    assert not (foreign_cwd / "runs").exists()


def test_ensure_directories_rejects_existing_file(tmp_path: Path) -> None:
    collision = tmp_path / "runs"
    collision.write_text("not a directory", encoding="utf-8")
    setup = _setup(tmp_path, {"auto_setup.directories": ["runs"]})

    assert setup.ensure_directories() == {"runs": False}


def test_model_download_targets_project_path_without_changing_cwd(monkeypatch, tmp_path: Path) -> None:
    foreign_cwd = tmp_path / "foreign"
    project_root = tmp_path / "project"
    foreign_cwd.mkdir()
    project_root.mkdir()
    monkeypatch.chdir(foreign_cwd)
    requested_paths = []

    class _YOLO:
        def __init__(self, model_path: str) -> None:
            requested_paths.append(Path(model_path))
            Path(model_path).write_bytes(b"model")

    monkeypatch.setattr(auto_setup_module, "_load_yolo_class", lambda: _YOLO)
    setup = _setup(project_root, {})

    assert setup.ensure_model_file("weights/demo.pt") is True
    expected = (project_root / "weights" / "demo.pt").resolve()
    assert requested_paths == [expected]
    assert expected.is_file()
    assert not (foreign_cwd / "demo.pt").exists()
    assert setup.get_statistics()["models_downloaded"] == 1


def test_ensure_config_file_uses_unified_schema_defaults(tmp_path: Path) -> None:
    target = tmp_path / "fresh" / "config.yaml"
    setup = auto_setup_module.AutoSetup(
        _Config({}, target),
        logging.getLogger("test-auto-setup-config"),
        project_root=tmp_path,
    )

    assert setup.ensure_config_file() is True
    payload = yaml.safe_load(target.read_text(encoding="utf-8"))
    assert payload["version"] == "8.4.19"
    assert payload["model"]["path"]
    assert setup.get_statistics()["config_files_created"] == 1


def test_check_dependencies_reads_configured_manifest(monkeypatch, tmp_path: Path) -> None:
    requirements_file = tmp_path / "requirements.txt"
    requirements_file.write_text("demo>=2\n", encoding="utf-8")
    setup = _setup(tmp_path, {"auto_setup.requirements_file": str(requirements_file)})
    monkeypatch.setattr(
        auto_setup_module,
        "inspect_requirement",
        lambda requirement: DependencyStatus(requirement, "demo", "2.1.0"),
    )

    assert setup.check_dependencies() == {"demo": True}


def test_check_dependencies_rejects_invalid_manifest(tmp_path: Path) -> None:
    requirements_file = tmp_path / "requirements.txt"
    requirements_file.write_text("not a valid requirement !!!\n", encoding="utf-8")
    setup = _setup(tmp_path, {"auto_setup.requirements_file": str(requirements_file)})

    assert setup.check_dependencies() == {"requirements_file": False}


def test_optional_dependency_install_uses_valid_requirement_only(monkeypatch, tmp_path: Path) -> None:
    setup = _setup(
        tmp_path,
        {
            "auto_setup.optional_dependencies.gui": [
                {
                    "requirement": "pyttsx3>=2.90,<3",
                    "import_name": "pyttsx3",
                    "auto_install": True,
                },
                {"requirement": "not valid !!!", "import_name": "broken"},
            ]
        },
    )
    monkeypatch.setattr(
        auto_setup_module,
        "inspect_requirement",
        lambda requirement, import_name=None: DependencyStatus(
            requirement,
            import_name or requirement.name,
            None,
            version_error="not installed",
        ),
    )
    captured: list[list[str]] = []

    def fail_install(requirements: list[str]) -> bool:
        captured.append(requirements)
        return False

    monkeypatch.setattr(setup, "_install_requirements", fail_install)

    results = setup.check_optional_dependencies(check_gui=True, auto_install_gui=True)

    assert results["gui"]["pyttsx3"] is False
    assert results["gui"]["configuration[1]"] is False
    assert captured == [["pyttsx3<3,>=2.90"]]


def test_dependency_installer_uses_active_interpreter_and_configured_timeout(monkeypatch, tmp_path: Path) -> None:
    setup = _setup(tmp_path, {"auto_setup.install_timeout_sec": 12.5})
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))

    monkeypatch.setattr(auto_setup_module.subprocess, "run", fake_run)

    assert setup._install_requirements(["demo>=2"]) is True
    command, kwargs = calls[0]
    assert command == [auto_setup_module.sys.executable, "-m", "pip", "install", "demo>=2"]
    assert kwargs == {"check": True, "timeout": 12.5}


def test_missing_dataset_config_is_not_created(tmp_path: Path) -> None:
    missing = tmp_path / "datasets" / "missing.yaml"
    setup = _setup(tmp_path, {})

    assert setup.ensure_dataset_config(missing) is False
    assert not missing.exists()


def test_full_setup_reports_required_step_failure(monkeypatch, tmp_path: Path) -> None:
    setup = _setup(tmp_path, {})
    monkeypatch.setattr(setup, "check_dependencies", lambda auto_install=False: {"demo": False})
    monkeypatch.setattr(setup, "ensure_config_file", lambda: True)
    monkeypatch.setattr(setup, "ensure_directories", lambda: {})

    assert setup.full_setup(auto_download_models=False) is False


def test_full_setup_never_creates_placeholder_dataset(monkeypatch, tmp_path: Path) -> None:
    setup = _setup(tmp_path, {})
    monkeypatch.setattr(setup, "check_dependencies", lambda auto_install=False: {"demo": True})
    monkeypatch.setattr(setup, "ensure_config_file", lambda: True)
    monkeypatch.setattr(setup, "ensure_directories", lambda: {})
    monkeypatch.setattr(
        setup,
        "ensure_dataset_config",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("must not be called")),
    )

    assert setup.full_setup(auto_download_models=False) is True
