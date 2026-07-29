from __future__ import annotations

from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import sys

import pytest
import yaml

from yolov8.deployment.isolated_install import probe as probe_module
from yolov8.deployment.isolated_install import verifier as verifier_module
from yolov8.deployment.isolated_install.models import (
    IsolatedInstallReport,
    IsolatedInstallSettings,
)
from yolov8.deployment.isolated_install.verifier import (
    IsolatedInstallVerificationError,
    IsolatedInstallVerificationResult,
    _find_gui_launcher,
    _prepare_target_root,
    _run_process,
    verify_isolated_install,
)


class DictConfig:
    def __init__(self, values) -> None:
        self.values = values

    def get(self, key, default=None):
        return self.values.get(key, default)


def _settings_values(**overrides):
    prefix = "release.isolated_install"
    values = {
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
    values.update(overrides)
    return values


def _settings(**overrides) -> IsolatedInstallSettings:
    return IsolatedInstallSettings.from_config(
        DictConfig(_settings_values(**overrides))
    )


def _report(root: Path) -> IsolatedInstallReport:
    package = root / "yolov8" / "__init__.py"
    probe = root / "yolov8" / "deployment" / "isolated_install" / "probe.py"
    package.parent.mkdir(parents=True, exist_ok=True)
    probe.parent.mkdir(parents=True, exist_ok=True)
    package.write_text("# package\n", encoding="utf-8")
    probe.write_text("# probe\n", encoding="utf-8")
    return IsolatedInstallReport(
        successful=True,
        package_file=str(package),
        probe_file=str(probe),
        gui_entrypoints=(("yolov8-industrial", "yolov8.gui.main:main"),),
        stylesheet_characters=200,
        config_theme="dark",
        main_window_visible=True,
        main_window_closed=True,
        navigation_page_ids=("project_health",),
        project_health_loaded=True,
        simulation_acceptance_state="source_required",
        simulation_acceptance_message="source workspace required",
        non_daemon_threads_after_close=(),
        child_processes_after_close=(),
        errors=(),
    )


def test_boolean_strings_are_parsed_by_value() -> None:
    settings = _settings(
        **{
            "release.isolated_install.disable_auto_install": "false",
            "release.isolated_install.enable_system_tray": "true",
        }
    )
    assert settings.disable_auto_install is False
    assert settings.enable_system_tray is True


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("release.isolated_install.pip_timeout_seconds", float("nan")),
        ("release.isolated_install.probe_timeout_seconds", float("inf")),
        ("release.isolated_install.output_max_chars", True),
        ("release.isolated_install.max_wheel_bytes", 1.5),
        ("release.isolated_install.max_report_bytes", 0),
        ("release.isolated_install.event_process_iterations", -1),
        ("release.isolated_install.disable_auto_install", "maybe"),
        ("release.isolated_install.required_navigation_pages", "project_health"),
        ("release.isolated_install.runtime_directory", ".."),
        ("release.isolated_install.report_filename", "../report.json"),
        ("release.isolated_install.temporary_prefix", "../escape-"),
    ],
)
def test_settings_reject_invalid_scalar_and_path_values(key, value) -> None:
    with pytest.raises(ValueError):
        _settings(**{key: value})


def test_site_packages_and_runtime_directories_must_differ() -> None:
    with pytest.raises(ValueError, match="must differ"):
        _settings(**{"release.isolated_install.site_packages_directory": ("runtime")})


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("successful", "false"),
        ("main_window_visible", 1),
        ("stylesheet_characters", True),
        ("navigation_page_ids", "project_health"),
        ("child_processes_after_close", ["123"]),
        ("gui_entrypoints", [["only-one-value"]]),
    ],
)
def test_report_from_dict_rejects_permissive_coercions(tmp_path, key, value) -> None:
    payload = asdict(_report(tmp_path))
    payload[key] = value
    with pytest.raises(ValueError):
        IsolatedInstallReport.from_dict(payload)


def test_report_validation_requires_real_nonempty_files(tmp_path) -> None:
    report = _report(tmp_path)
    Path(report.package_file).unlink()
    Path(report.probe_file).write_bytes(b"")

    with pytest.raises(ValueError) as exc_info:
        report.validate(tmp_path, _settings())

    message = str(exc_info.value)
    assert "package import path does not exist" in message
    assert "probe import file is empty" in message


def test_report_validation_rejects_symlink_import_when_supported(
    tmp_path,
    monkeypatch,
) -> None:
    report = _report(tmp_path)
    original = Path(report.package_file)
    target = original.with_name("real_init.py")
    original.replace(target)
    try:
        os.symlink(target, original)
    except OSError:
        original.write_bytes(target.read_bytes())
        path_type = type(original)
        original_is_symlink = path_type.is_symlink
        monkeypatch.setattr(
            path_type,
            "is_symlink",
            lambda path: path == original or original_is_symlink(path),
        )

    with pytest.raises(ValueError, match="symlink"):
        report.validate(tmp_path, _settings())


def test_prepare_target_rejects_file_and_symlink(tmp_path) -> None:
    target_file = tmp_path / "target-file"
    target_file.write_text("occupied", encoding="utf-8")
    with pytest.raises(IsolatedInstallVerificationError, match="not a directory"):
        _prepare_target_root(target_file, _settings())

    target_directory = tmp_path / "real-target"
    target_directory.mkdir()
    target_link = tmp_path / "target-link"
    try:
        os.symlink(target_directory, target_link, target_is_directory=True)
    except OSError:
        return
    with pytest.raises(IsolatedInstallVerificationError, match="symlink"):
        _prepare_target_root(target_link, _settings())


def test_launcher_must_be_nonempty_regular_file(tmp_path) -> None:
    launcher = tmp_path / "Scripts" / "yolov8-industrial.exe"
    launcher.parent.mkdir()
    launcher.touch()
    with pytest.raises(IsolatedInstallVerificationError, match="did not install"):
        _find_gui_launcher(tmp_path, _settings())


def test_process_output_is_bounded_without_in_memory_capture(tmp_path) -> None:
    settings = replace(_settings(), output_max_chars=80)
    result = _run_process(
        [sys.executable, "-c", "print('x' * 100000)"],
        cwd=tmp_path,
        env=None,
        timeout_seconds=5,
        settings=settings,
    )
    assert result.returncode == 0
    assert len(result.output) == 80
    assert result.output == "x" * 80


def test_wheel_preflight_rejects_empty_and_oversized_files(tmp_path) -> None:
    empty = tmp_path / "empty.whl"
    empty.touch()
    with pytest.raises(IsolatedInstallVerificationError, match="empty"):
        verifier_module._verify_in_target(
            empty,
            Path(sys.executable),
            tmp_path / "target-empty",
            _settings(),
        )

    oversized = tmp_path / "large.whl"
    oversized.write_bytes(b"1234")
    with pytest.raises(IsolatedInstallVerificationError, match="size limit"):
        verifier_module._verify_in_target(
            oversized,
            Path(sys.executable),
            tmp_path / "target-large",
            replace(_settings(), max_wheel_bytes=3),
        )


def test_verify_rejects_non_path_inputs() -> None:
    with pytest.raises(IsolatedInstallVerificationError, match="filesystem paths"):
        verify_isolated_install(None, settings=_settings())
    with pytest.raises(IsolatedInstallVerificationError, match="target_root"):
        verify_isolated_install(
            "missing.whl",
            target_root=object(),
            settings=_settings(),
        )


def test_temporary_verification_result_does_not_expose_deleted_paths(
    monkeypatch,
) -> None:
    report = IsolatedInstallReport.from_dict({"successful": False})
    observed_target = []

    def fake_verify(_wheel, _python, target, _settings):
        observed_target.append(target)
        assert target.is_dir()
        return IsolatedInstallVerificationResult(
            report=report,
            target_root=target,
            launcher_path=target / "launcher.exe",
            install_output="installed",
            probe_output="probed",
        )

    monkeypatch.setattr(verifier_module, "_verify_in_target", fake_verify)
    result = verify_isolated_install(
        "placeholder.whl",
        settings=_settings(),
    )

    assert result.artifacts_preserved is False
    assert result.target_root is None
    assert result.launcher_path is None
    assert len(observed_target) == 1
    assert not observed_target[0].exists()


def test_probe_main_writes_report_atomically_and_enforces_size(
    tmp_path, monkeypatch
) -> None:
    report_path = tmp_path / "report.json"
    settings = replace(_settings(), max_report_bytes=120)
    monkeypatch.setattr(
        probe_module.IsolatedInstallSettings,
        "from_config",
        classmethod(lambda cls: settings),
    )
    monkeypatch.setattr(
        probe_module,
        "run_probe",
        lambda _settings: {
            "successful": True,
            "large": "x" * 1000,
        },
    )

    assert probe_module.main(["--report", str(report_path)]) == 1
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["successful"] is False
    assert "size limit" in payload["errors"][0]
    assert list(tmp_path.glob(".report.json.staging-*")) == []


def test_all_shipped_configs_define_isolated_install_resource_limits() -> None:
    root = Path(__file__).resolve().parents[2]
    expected = {
        "max_wheel_bytes": 4_294_967_296,
        "max_report_bytes": 1_048_576,
    }
    for relative in (
        "config.example.yaml",
        "config.yaml",
        "config.yaml.stable",
        "yolov8/config.yaml",
        "yolov8/config/default_config.yaml",
    ):
        payload = yaml.safe_load((root / relative).read_text(encoding="utf-8"))
        section = payload["release"]["isolated_install"]
        assert {key: section[key] for key in expected} == expected
