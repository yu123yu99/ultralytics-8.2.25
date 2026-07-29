from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from yolov8.deployment.isolated_install import probe as probe_module
from yolov8.deployment.isolated_install import verifier as verifier_module
from yolov8.deployment.isolated_install.models import IsolatedInstallSettings
from yolov8.deployment.isolated_install.verifier import (
    IsolatedInstallVerificationError,
    _ProcessResult,
    _run_process,
)


def _settings(**overrides) -> IsolatedInstallSettings:
    values = {
        "pip_timeout_seconds": 10.0,
        "probe_timeout_seconds": 10.0,
        "terminate_timeout_seconds": 0.2,
        "output_max_chars": 500,
        "minimum_stylesheet_characters": 10,
        "max_wheel_bytes": 1024 * 1024,
        "max_report_bytes": 1024 * 1024,
        "stylesheet_name": "command_center",
        "qt_platform": "offscreen",
        "site_packages_directory": "site-packages",
        "runtime_directory": "runtime",
        "report_filename": "report.json",
        "temporary_prefix": "isolated-test-",
        "required_gui_entrypoint": "yolov8-industrial",
        "required_gui_entrypoint_target": "yolov8.gui.main:main",
        "required_navigation_pages": ("project_health",),
        "event_process_iterations": 2,
        "event_process_interval_ms": 0,
        "disable_auto_install": True,
        "enable_system_tray": False,
    }
    values.update(overrides)
    settings = IsolatedInstallSettings(**values)
    settings.validate()
    return settings


class _FakeApplication:
    _instance = None

    def __init__(self, _args) -> None:
        type(self)._instance = self
        self.name = ""
        self.events = 0
        self.quit_called = False

    @classmethod
    def instance(cls):
        return cls._instance

    def setApplicationName(self, name) -> None:
        self.name = name

    def processEvents(self) -> None:
        self.events += 1

    def quit(self) -> None:
        self.quit_called = True
        type(self)._instance = None


class _FakeLabel:
    @staticmethod
    def text() -> str:
        return "source workspace required"


class _FakeProjectHealth:
    _simulation_profile = None
    _simulation_profile_source_required = True
    _simulation_summary_lbl = _FakeLabel()


class _FakeLayoutManager:
    def __init__(self, fail_switch=False) -> None:
        self._pages = {"project_health": _FakeProjectHealth()}
        self.switched = []
        self.fail_switch = fail_switch

    def switch_page(self, page_id) -> None:
        self.switched.append(page_id)
        if self.fail_switch:
            raise RuntimeError("injected page switch failure")


class _FakeWindow:
    instances = []
    fail_switch = False

    def __init__(self) -> None:
        self.visible = False
        self._layout_manager = _FakeLayoutManager(self.fail_switch)
        self.instances.append(self)

    def show(self) -> None:
        self.visible = True

    def close(self) -> None:
        self.visible = False

    def isVisible(self) -> bool:
        return self.visible


def _patch_probe_gui(monkeypatch, tmp_path) -> None:
    import PySide6.QtWidgets as qt_widgets
    import yolov8
    import yolov8.config.config_utils as config_utils
    import yolov8.gui.main_window.window as window_module
    import yolov8.gui.utils.qss_loader as qss_loader

    package_file = tmp_path / "site-packages" / "yolov8" / "__init__.py"
    package_file.parent.mkdir(parents=True)
    package_file.write_text("# installed package\n", encoding="utf-8")
    monkeypatch.setattr(yolov8, "__file__", str(package_file))
    monkeypatch.setattr(qt_widgets, "QApplication", _FakeApplication)
    monkeypatch.setattr(
        config_utils,
        "GUIConfigManager",
        lambda: SimpleNamespace(get=lambda _key, _default="": "dark"),
    )
    monkeypatch.setattr(window_module, "MainWindow", _FakeWindow)
    monkeypatch.setattr(qss_loader, "load_stylesheet", lambda _name: "x" * 100)
    monkeypatch.setattr(
        probe_module,
        "_gui_entrypoints",
        lambda: (("yolov8-industrial", "yolov8.gui.main:main"),),
    )
    monkeypatch.setattr(probe_module, "_running_child_pids", lambda: ())
    main_thread = object()
    monkeypatch.setattr(probe_module.threading, "main_thread", lambda: main_thread)
    monkeypatch.setattr(probe_module.threading, "enumerate", lambda: [main_thread])


def test_probe_runs_full_gui_lifecycle_with_controlled_pyside(
    tmp_path, monkeypatch
) -> None:
    _FakeWindow.instances.clear()
    _FakeWindow.fail_switch = False
    _patch_probe_gui(monkeypatch, tmp_path)

    payload = probe_module.run_probe(_settings())

    assert payload["successful"] is True
    assert payload["main_window_visible"] is True
    assert payload["main_window_closed"] is True
    assert payload["navigation_page_ids"] == ("project_health",)
    assert payload["simulation_acceptance_state"] == "source_required"
    assert payload["non_daemon_threads_after_close"] == ()
    assert payload["child_processes_after_close"] == ()
    assert _FakeWindow.instances[-1].visible is False
    assert _FakeApplication._instance is None


def test_probe_closes_window_and_application_after_page_failure(
    tmp_path, monkeypatch
) -> None:
    _FakeWindow.instances.clear()
    _FakeWindow.fail_switch = True
    _patch_probe_gui(monkeypatch, tmp_path)

    with pytest.raises(RuntimeError, match="page switch failure"):
        probe_module.run_probe(_settings())

    assert _FakeWindow.instances[-1].visible is False
    assert _FakeApplication._instance is None
    _FakeWindow.fail_switch = False


def test_probe_entrypoint_discovery_filters_gui_scripts(monkeypatch) -> None:
    distribution = SimpleNamespace(
        entry_points=[
            SimpleNamespace(
                group="gui_scripts",
                name="z-entry",
                value="z:main",
            ),
            SimpleNamespace(
                group="console_scripts",
                name="ignored",
                value="ignored:main",
            ),
            SimpleNamespace(
                group="gui_scripts",
                name="a-entry",
                value="a:main",
            ),
        ]
    )
    monkeypatch.setattr(
        probe_module,
        "distribution",
        lambda name: distribution,
    )
    assert probe_module._gui_entrypoints() == (
        ("a-entry", "a:main"),
        ("z-entry", "z:main"),
    )


def test_running_child_pid_probe_tolerates_process_races(monkeypatch) -> None:
    class RunningChild:
        pid = 123

        @staticmethod
        def is_running():
            return True

    class GoneChild:
        pid = 456

        @staticmethod
        def is_running():
            raise probe_module.psutil.NoSuchProcess(456)

    monkeypatch.setattr(
        probe_module.psutil,
        "Process",
        lambda: SimpleNamespace(
            children=lambda recursive: [RunningChild(), GoneChild()]
        ),
    )
    assert probe_module._running_child_pids() == (123,)

    monkeypatch.setattr(
        probe_module.psutil,
        "Process",
        lambda: (_ for _ in ()).throw(probe_module.psutil.Error()),
    )
    assert probe_module._running_child_pids() == ()


def _installed_report(site_packages: Path) -> dict:
    package = site_packages / "yolov8" / "__init__.py"
    probe = site_packages / "yolov8" / "deployment" / "isolated_install" / "probe.py"
    package.parent.mkdir(parents=True, exist_ok=True)
    probe.parent.mkdir(parents=True, exist_ok=True)
    package.write_text("# package\n", encoding="utf-8")
    probe.write_text("# probe\n", encoding="utf-8")
    return {
        "successful": True,
        "package_file": str(package),
        "probe_file": str(probe),
        "gui_entrypoints": [["yolov8-industrial", "yolov8.gui.main:main"]],
        "stylesheet_characters": 100,
        "config_theme": "dark",
        "main_window_visible": True,
        "main_window_closed": True,
        "navigation_page_ids": ["project_health"],
        "project_health_loaded": True,
        "simulation_acceptance_state": "source_required",
        "simulation_acceptance_message": "source workspace required",
        "non_daemon_threads_after_close": [],
        "child_processes_after_close": [],
        "errors": [],
    }


def test_verify_in_target_drives_install_probe_and_report_validation(
    tmp_path, monkeypatch
) -> None:
    wheel = tmp_path / "package.whl"
    wheel.write_bytes(b"wheel")
    target = tmp_path / "isolated"
    calls = []

    def fake_run(command, *, cwd, env, timeout_seconds, settings):
        calls.append((command, cwd, env, timeout_seconds, settings))
        if "pip" in command:
            site_packages = Path(command[command.index("--target") + 1])
            launcher = site_packages / "Scripts" / "yolov8-industrial.exe"
            launcher.parent.mkdir(parents=True)
            launcher.write_bytes(b"launcher")
            return _ProcessResult(0, "installed")
        report_path = Path(command[command.index("--report") + 1])
        site_packages = Path(env["PYTHONPATH"])
        report_path.write_text(
            json.dumps(_installed_report(site_packages)),
            encoding="utf-8",
        )
        return _ProcessResult(0, "probed")

    monkeypatch.setattr(verifier_module, "_run_process", fake_run)
    result = verifier_module._verify_in_target(
        wheel,
        Path(sys.executable),
        target,
        _settings(),
    )

    assert result.report.successful is True
    assert result.target_root == target.resolve()
    assert result.launcher_path is not None
    assert result.launcher_path.read_bytes() == b"launcher"
    assert result.install_output == "installed"
    assert result.probe_output == "probed"
    assert result.artifacts_preserved is True
    assert len(calls) == 2
    assert calls[1][2]["PYTHONNOUSERSITE"] == "1"


def test_verify_in_target_reports_install_and_probe_failures(
    tmp_path, monkeypatch
) -> None:
    wheel = tmp_path / "package.whl"
    wheel.write_bytes(b"wheel")

    monkeypatch.setattr(
        verifier_module,
        "_run_process",
        lambda *_args, **_kwargs: _ProcessResult(1, "pip failed"),
    )
    with pytest.raises(
        IsolatedInstallVerificationError,
        match="Wheel installation failed",
    ):
        verifier_module._verify_in_target(
            wheel,
            Path(sys.executable),
            tmp_path / "install-failure",
            _settings(),
        )

    call_count = 0

    def fail_probe(command, *, env, **_kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            site_packages = Path(command[command.index("--target") + 1])
            launcher = site_packages / "Scripts" / "yolov8-industrial.exe"
            launcher.parent.mkdir(parents=True)
            launcher.write_bytes(b"launcher")
            return _ProcessResult(0, "installed")
        report_path = Path(command[command.index("--report") + 1])
        payload = _installed_report(Path(env["PYTHONPATH"]))
        payload["successful"] = False
        payload["errors"] = ["probe failed"]
        report_path.write_text(json.dumps(payload), encoding="utf-8")
        return _ProcessResult(3, "probe output")

    monkeypatch.setattr(verifier_module, "_run_process", fail_probe)
    with pytest.raises(
        IsolatedInstallVerificationError,
        match="exited with 3: probe failed",
    ):
        verifier_module._verify_in_target(
            wheel,
            Path(sys.executable),
            tmp_path / "probe-failure",
            _settings(),
        )


def test_run_process_timeout_terminates_child_and_keeps_tail(
    tmp_path,
) -> None:
    with pytest.raises(
        IsolatedInstallVerificationError,
        match="Process timed out",
    ) as exc_info:
        _run_process(
            [
                sys.executable,
                "-c",
                ("import time; print('started', flush=True); time.sleep(10)"),
            ],
            cwd=tmp_path,
            env=None,
            timeout_seconds=0.05,
            settings=_settings(),
        )
    assert "started" in str(exc_info.value)
