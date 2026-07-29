from dataclasses import replace
from pathlib import Path

import pytest

from yolov8.deployment.isolated_install.models import (
    IsolatedInstallReport,
    IsolatedInstallSettings,
)
from yolov8.deployment.isolated_install.verifier import (
    IsolatedInstallVerificationError,
    _find_gui_launcher,
    _prepare_target_root,
    _probe_environment,
)


class DictConfig:
    def __init__(self, values):
        self.values = values

    def get(self, key, default=None):
        return self.values.get(key, default)


def _settings_values():
    prefix = "release.isolated_install"
    return {
        f"{prefix}.pip_timeout_seconds": 10,
        f"{prefix}.probe_timeout_seconds": 20,
        f"{prefix}.terminate_timeout_seconds": 1,
        f"{prefix}.output_max_chars": 500,
        f"{prefix}.minimum_stylesheet_characters": 100,
        f"{prefix}.max_wheel_bytes": 1024 * 1024,
        f"{prefix}.max_report_bytes": 1024 * 1024,
        f"{prefix}.stylesheet_name": "command_center",
        f"{prefix}.qt_platform": "offscreen",
        f"{prefix}.site_packages_directory": "site-packages",
        f"{prefix}.runtime_directory": "runtime",
        f"{prefix}.report_filename": "report.json",
        f"{prefix}.temporary_prefix": "isolated-test-",
        f"{prefix}.required_gui_entrypoint": "yolov8-industrial",
        f"{prefix}.required_gui_entrypoint_target": "yolov8.gui.main:main",
        f"{prefix}.required_navigation_pages": ["project_health"],
        f"{prefix}.event_process_iterations": 2,
        f"{prefix}.event_process_interval_ms": 0,
        f"{prefix}.disable_auto_install": True,
        f"{prefix}.enable_system_tray": False,
    }


@pytest.fixture
def settings():
    return IsolatedInstallSettings.from_config(DictConfig(_settings_values()))


def _passing_report(expected_root: Path) -> IsolatedInstallReport:
    package_file = expected_root / "yolov8" / "__init__.py"
    probe_file = (
        expected_root
        / "yolov8"
        / "deployment"
        / "isolated_install"
        / "probe.py"
    )
    package_file.parent.mkdir(parents=True, exist_ok=True)
    probe_file.parent.mkdir(parents=True, exist_ok=True)
    package_file.write_text("# package\n", encoding="utf-8")
    probe_file.write_text("# probe\n", encoding="utf-8")
    return IsolatedInstallReport(
        successful=True,
        package_file=str(package_file),
        probe_file=str(probe_file),
        gui_entrypoints=(("yolov8-industrial", "yolov8.gui.main:main"),),
        stylesheet_characters=200,
        config_theme="dark",
        main_window_visible=True,
        main_window_closed=True,
        navigation_page_ids=("home", "project_health", "settings"),
        project_health_loaded=True,
        simulation_acceptance_state="source_required",
        simulation_acceptance_message="仅在源码工作区中可运行",
        non_daemon_threads_after_close=(),
        child_processes_after_close=(),
        errors=(),
    )


def test_settings_reject_nested_runtime_directory():
    values = _settings_values()
    values["release.isolated_install.runtime_directory"] = "nested/runtime"

    with pytest.raises(ValueError, match="single relative directory"):
        IsolatedInstallSettings.from_config(DictConfig(values))


def test_prepare_target_root_creates_isolated_layout(tmp_path, settings):
    target = tmp_path / "target"

    site_packages, runtime = _prepare_target_root(target, settings)

    assert site_packages == target / "site-packages"
    assert runtime == target / "runtime"
    assert site_packages.is_dir()
    assert runtime.is_dir()


def test_prepare_target_root_rejects_nonempty_directory(tmp_path, settings):
    target = tmp_path / "target"
    target.mkdir()
    (target / "existing.txt").write_text("occupied", encoding="utf-8")

    with pytest.raises(IsolatedInstallVerificationError, match="must be empty"):
        _prepare_target_root(target, settings)


def test_probe_environment_replaces_pythonpath_and_sets_acceptance_flags(tmp_path, settings, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "D:/source-tree")
    site_packages = tmp_path / "site-packages"

    environment = _probe_environment(site_packages, settings)

    assert environment["PYTHONPATH"] == str(site_packages)
    assert environment["PYTHONNOUSERSITE"] == "1"
    assert environment["QT_QPA_PLATFORM"] == "offscreen"
    assert environment["YOLOV8_DISABLE_AUTO_INSTALL"] == "1"
    assert environment["YOLOV8_ENABLE_SYSTEM_TRAY"] == "0"


def test_find_gui_launcher_accepts_pip_target_bin_layout(tmp_path, settings):
    launcher = tmp_path / "bin" / "yolov8-industrial.exe"
    launcher.parent.mkdir()
    launcher.write_bytes(b"launcher")

    assert _find_gui_launcher(tmp_path, settings) == launcher


def test_find_gui_launcher_rejects_missing_entrypoint_file(tmp_path, settings):
    with pytest.raises(IsolatedInstallVerificationError, match="did not install GUI launcher"):
        _find_gui_launcher(tmp_path, settings)


def test_report_validation_accepts_complete_isolated_lifecycle(tmp_path, settings):
    report = _passing_report(tmp_path)

    report.validate(tmp_path, settings)


def test_report_validation_rejects_source_import_and_residual_process(tmp_path, settings):
    report = replace(
        _passing_report(tmp_path),
        package_file=str(tmp_path.parent / "source" / "yolov8" / "__init__.py"),
        child_processes_after_close=(1234,),
    )

    with pytest.raises(ValueError) as exc_info:
        report.validate(tmp_path, settings)

    message = str(exc_info.value)
    assert "imported outside isolated target" in message
    assert "child processes remained" in message


def test_report_validation_rejects_gui_entrypoint_with_wrong_target(tmp_path, settings):
    report = replace(
        _passing_report(tmp_path),
        gui_entrypoints=(("yolov8-industrial", "yolov8.gui.wrong:main"),),
    )

    with pytest.raises(ValueError, match="invalid GUI entrypoint"):
        report.validate(tmp_path, settings)
