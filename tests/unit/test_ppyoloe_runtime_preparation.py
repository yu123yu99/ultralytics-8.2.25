from __future__ import annotations

from pathlib import Path
import subprocess
import sys

from yolov8.utils import ppyoloe_runtime as runtime_module
from yolov8.utils.ppyoloe_runtime_models import (
    PPYOLOEPrepareSettings,
    PPYOLOERequiredPackage,
    PPYOLOERuntimeState,
    PPYOLOERuntimeStatus,
)
from yolov8.utils.ppyoloe_runtime_process import (
    PPYOLOECommandRunner,
    PPYOLOEPreparationCancelled,
)


def _settings() -> PPYOLOEPrepareSettings:
    return PPYOLOEPrepareSettings(
        python_executable=sys.executable,
        repository_url="https://example.invalid/PaddleDetection.git",
        branch="release/test",
        required_packages=(PPYOLOERequiredPackage("paddlepaddle", "paddle"),),
        install_missing_dependencies=True,
        install_full_requirements=False,
        command_timeout_seconds=30.0,
        probe_timeout_seconds=10.0,
        poll_interval_seconds=0.01,
        terminate_timeout_seconds=0.1,
        registration_filename="test_ppyoloe_runtime.pth",
        gui_shutdown_timeout_ms=100,
    )


def _create_runtime(root: Path) -> None:
    (root / "ppdet").mkdir(parents=True)
    (root / "tools").mkdir()
    (root / "setup.py").write_text("# setup\n", encoding="utf-8")
    (root / "ppdet" / "__init__.py").write_text("from . import core\n", encoding="utf-8")
    (root / "tools" / "train.py").write_text("# train\n", encoding="utf-8")
    (root / "tools" / "eval.py").write_text("# eval\n", encoding="utf-8")


class _Config:
    def __init__(self, root: Path):
        self.values = {"ecosystem_runtime.ppyoloe.root": str(root)}
        self.saved = False

    def get(self, key, default=None):
        return self.values.get(key, default)

    def set(self, key, value):
        self.values[key] = value

    def save(self):
        self.saved = True


def test_inspect_ppyoloe_runtime_reports_absent_source(tmp_path):
    root = tmp_path / "missing"

    status = runtime_module.inspect_ppyoloe_runtime(
        config=_Config(root),
        project_root=tmp_path,
        settings=_settings(),
    )

    assert status.state is PPYOLOERuntimeState.ABSENT
    assert status.source_available is False


def test_prepare_existing_ppyoloe_registers_and_verifies(tmp_path, monkeypatch):
    root = tmp_path / "PaddleDetection"
    site_packages = tmp_path / "site-packages"
    _create_runtime(root)
    config = _Config(root)
    ready = PPYOLOERuntimeStatus(
        PPYOLOERuntimeState.READY,
        str(root),
        "verified",
        source_available=True,
        registered=True,
        paddle_version="3.3.0",
    )
    monkeypatch.setattr(runtime_module, "_missing_modules", lambda *args, **kwargs: ())
    monkeypatch.setattr(runtime_module, "_site_packages_dir", lambda *args, **kwargs: site_packages)
    monkeypatch.setattr(runtime_module, "inspect_ppyoloe_runtime", lambda **kwargs: ready)

    result = runtime_module.prepare_ppyoloe_runtime(
        config=config,
        project_root=tmp_path,
        settings=_settings(),
    )

    registration = site_packages / _settings().registration_filename
    assert result.success is True
    assert result.runtime_ready is True
    assert registration.read_text(encoding="utf-8").strip() == str(root.resolve())
    assert "prime_torch_runtime" in (root / "ppdet" / "__init__.py").read_text(encoding="utf-8")
    assert (root / "ppdet" / "version.py").is_file()
    assert (root / "ext_op.py").is_file()
    assert config.saved is False


def test_prepare_failure_restores_existing_runtime_and_registration(tmp_path, monkeypatch):
    root = tmp_path / "PaddleDetection"
    site_packages = tmp_path / "site-packages"
    _create_runtime(root)
    original_init = (root / "ppdet" / "__init__.py").read_bytes()
    failed = PPYOLOERuntimeStatus(
        PPYOLOERuntimeState.IMPORT_FAILED,
        str(root),
        "probe failed",
        source_available=True,
        registered=True,
    )
    monkeypatch.setattr(runtime_module, "_missing_modules", lambda *args, **kwargs: ())
    monkeypatch.setattr(runtime_module, "_site_packages_dir", lambda *args, **kwargs: site_packages)
    monkeypatch.setattr(runtime_module, "inspect_ppyoloe_runtime", lambda **kwargs: failed)

    result = runtime_module.prepare_ppyoloe_runtime(
        config=_Config(root),
        project_root=tmp_path,
        settings=_settings(),
    )

    assert result.success is False
    assert result.rolled_back is True
    assert root.is_dir()
    assert (root / "ppdet" / "__init__.py").read_bytes() == original_init
    assert not (root / "ppdet" / "version.py").exists()
    assert not (root / "ext_op.py").exists()
    assert not (site_packages / _settings().registration_filename).exists()


def test_prepare_rejects_invalid_existing_target_without_deleting_it(tmp_path):
    root = tmp_path / "PaddleDetection"
    root.mkdir()
    marker = root / "user-file.txt"
    marker.write_text("keep", encoding="utf-8")

    result = runtime_module.prepare_ppyoloe_runtime(
        config=_Config(root),
        project_root=tmp_path,
        settings=_settings(),
    )

    assert result.success is False
    assert result.rolled_back is False
    assert marker.read_text(encoding="utf-8") == "keep"


def test_prepare_failed_new_clone_removes_only_controlled_target(tmp_path, monkeypatch):
    root = tmp_path / "PaddleDetection"
    site_packages = tmp_path / "site-packages"

    class _Runner:
        def run(self, command, **kwargs):
            if "clone" in command:
                _create_runtime(Path(command[-1]))
            return type("Result", (), {"returncode": 0, "output": "ok"})()

    failed = PPYOLOERuntimeStatus(
        PPYOLOERuntimeState.IMPORT_FAILED,
        str(root),
        "probe failed",
        source_available=True,
        registered=True,
    )
    monkeypatch.setattr(runtime_module.shutil, "which", lambda name: "git")
    monkeypatch.setattr(runtime_module, "_missing_modules", lambda *args, **kwargs: ())
    monkeypatch.setattr(runtime_module, "_site_packages_dir", lambda *args, **kwargs: site_packages)
    monkeypatch.setattr(runtime_module, "inspect_ppyoloe_runtime", lambda **kwargs: failed)

    result = runtime_module.prepare_ppyoloe_runtime(
        config=_Config(root),
        project_root=tmp_path,
        settings=_settings(),
        runner=_Runner(),
    )

    assert result.success is False
    assert result.rolled_back is True
    assert not root.exists()
    assert list(tmp_path.glob(".ppyoloe.prepare-*")) == []


def test_command_runner_cancels_and_terminates_process_tree(tmp_path):
    class _Process:
        pid = 123
        returncode = 130

        def communicate(self, timeout=None):
            if timeout is not None:
                raise subprocess.TimeoutExpired("probe", timeout)
            return "cancelled", None

    process = _Process()
    terminated = []
    checks = iter((False, True))
    runner = PPYOLOECommandRunner(
        poll_interval_seconds=0.01,
        terminate_timeout_seconds=0.2,
        popen_factory=lambda *args, **kwargs: process,
        terminate_tree=lambda target, timeout: terminated.append((target, timeout)),
    )

    try:
        runner.run(
            [sys.executable, "-c", "pass"],
            cwd=tmp_path,
            timeout_seconds=2.0,
            is_cancelled=lambda: next(checks),
        )
    except PPYOLOEPreparationCancelled:
        pass
    else:
        raise AssertionError("expected cancellation")

    assert terminated == [(process, 0.2)]


def test_command_runner_timeout_terminates_process_tree(tmp_path):
    class _Process:
        pid = 456
        returncode = 124

        def communicate(self, timeout=None):
            assert timeout is None
            return "timed out", None

    process = _Process()
    terminated = []
    clock = iter((0.0, 2.0))
    runner = PPYOLOECommandRunner(
        poll_interval_seconds=0.01,
        terminate_timeout_seconds=0.3,
        popen_factory=lambda *args, **kwargs: process,
        terminate_tree=lambda target, timeout: terminated.append((target, timeout)),
        monotonic=lambda: next(clock),
    )

    try:
        runner.run(
            [sys.executable, "-c", "pass"],
            cwd=tmp_path,
            timeout_seconds=1.0,
        )
    except TimeoutError:
        pass
    else:
        raise AssertionError("expected timeout")

    assert terminated == [(process, 0.3)]
