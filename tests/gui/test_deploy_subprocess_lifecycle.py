from __future__ import annotations

from pathlib import Path
import sys
import time

import psutil

from yolov8.gui.widgets import deploy_page_helpers


class _DeployConfig:
    def __init__(self, root: Path, model_path: Path, *, validate: bool = False) -> None:
        self.config_data = {
            "gui": {
                "defaults": {
                    "deploy_page": {
                        "process_poll_interval_ms": 25,
                        "process_terminate_timeout_ms": 500,
                        "subprocess_output_max_chars": 5000,
                        "staging_dir_name": ".yolov8_deploy_staging",
                    }
                }
            },
            "deployment": {
                "package_dir": str(root),
                "package_name": "edge_package",
                "include_dependencies": False,
                "compress": False,
                "validate_after_deploy": validate,
                "package_build": {
                    "lock_filename": ".package.lock",
                    "lock_timeout_ms": 1000,
                    "lock_poll_ms": 10,
                    "filesystem_retry_attempts": 1,
                    "filesystem_retry_delay_seconds": 0,
                },
                "optimization": {},
            },
            "optimization": {},
            "paths": {},
        }
        self._model_path = model_path

    def get(self, key: str, default=None):
        value = self.config_data
        for part in key.split("."):
            if not isinstance(value, dict) or part not in value:
                return default
            value = value[part]
        return value

    def get_model_path(self) -> str:
        return str(self._model_path)


def _write_old_package(root: Path) -> Path:
    package = root / "edge_package"
    for name in ("models", "scripts", "configs"):
        (package / name).mkdir(parents=True, exist_ok=True)
    (package / "models" / "model.onnx").write_bytes(b"stable")
    return package


def _cleanup_pid(pid: int | None) -> None:
    if pid is None:
        return
    try:
        process = psutil.Process(pid)
        process.kill()
        process.wait(timeout=2)
    except (psutil.NoSuchProcess, psutil.TimeoutExpired):
        pass


def test_deploy_cancellation_terminates_process_tree_and_preserves_old_package(
    qtbot,
    monkeypatch,
    tmp_path,
) -> None:
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"weights")
    delivery_root = tmp_path / "deliveries"
    old_package = _write_old_package(delivery_root)
    child_pid_file = tmp_path / "child.pid"
    script = tmp_path / "slow_deploy.py"
    script.write_text(
        "from pathlib import Path\n"
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', "
        "'import time; time.sleep(30)'])\n"
        "Path(sys.argv[1]).write_text(str(child.pid), encoding='utf-8')\n"
        "Path('partial-package').mkdir()\n"
        "print('DEPLOY_STARTED', flush=True)\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    config = _DeployConfig(delivery_root, model_path)
    monkeypatch.setattr(deploy_page_helpers, "GUIConfigManager", lambda: config)
    thread = deploy_page_helpers._DeployThread(
        str(model_path), "edge", True, False, False, False
    )
    monkeypatch.setattr(
        thread,
        "_build_subprocess_command",
        lambda _payload: [sys.executable, str(script), str(child_pid_file)],
    )
    cancelled: list[str] = []
    results: list[tuple[str, float]] = []
    errors: list[str] = []
    thread.cancelled.connect(cancelled.append)
    thread.finished_ok.connect(lambda path, size: results.append((path, size)))
    thread.error_occurred.connect(errors.append)
    child_pid: int | None = None

    try:
        thread.start()
        qtbot.waitUntil(child_pid_file.is_file, timeout=15_000)
        child_pid = int(child_pid_file.read_text(encoding="utf-8"))
        assert psutil.pid_exists(child_pid)

        started = time.perf_counter()
        thread.request_stop()
        qtbot.waitUntil(lambda: not thread.isRunning(), timeout=5_000)
        elapsed = time.perf_counter() - started
        qtbot.waitUntil(lambda: not psutil.pid_exists(child_pid), timeout=3_000)
        qtbot.waitUntil(lambda: bool(cancelled), timeout=1_000)

        assert elapsed < 3.0
        assert cancelled == [""]
        assert results == []
        assert errors == []
        assert (old_package / "models" / "model.onnx").read_bytes() == b"stable"
        assert not (delivery_root / ".yolov8_deploy_staging").exists()
    finally:
        if thread.isRunning():
            thread.request_stop()
            thread.wait(3_000)
        _cleanup_pid(child_pid)


def test_verification_failure_does_not_publish_over_old_package(
    monkeypatch,
    tmp_path,
) -> None:
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"weights")
    delivery_root = tmp_path / "deliveries"
    old_package = _write_old_package(delivery_root)
    script = tmp_path / "failed_verification.py"
    script.write_text(
        "import json, sys\n"
        "verification = {\n"
        "  'status': 'failed', 'exit_code': 7,\n"
        "  'summary': '[ERROR] runtime missing',\n"
        "  'output': '[ERROR] runtime missing',\n"
        "  'checks': [{'level': 'error', 'message': '[ERROR] runtime missing'}]\n"
        "}\n"
        "print('__YOLOV8_DEPLOY_VERIFICATION__|' + json.dumps(verification), flush=True)\n"
        "print('__YOLOV8_DEPLOY_ERROR__|' + json.dumps({\n"
        "  'message': 'runtime missing', 'type': 'VerificationError'\n"
        "}), flush=True)\n"
        "raise SystemExit(2)\n",
        encoding="utf-8",
    )
    config = _DeployConfig(delivery_root, model_path, validate=True)
    monkeypatch.setattr(deploy_page_helpers, "GUIConfigManager", lambda: config)
    thread = deploy_page_helpers._DeployThread(
        str(model_path), "edge", True, False, False, False
    )
    monkeypatch.setattr(
        thread,
        "_build_subprocess_command",
        lambda _payload: [sys.executable, str(script)],
    )
    verifications = []
    errors = []
    results = []
    thread.verification_ready.connect(verifications.append)
    thread.error_occurred.connect(errors.append)
    thread.finished_ok.connect(lambda path, size: results.append((path, size)))

    thread.run()

    assert verifications[0]["status"] == "failed"
    assert "runtime missing" in errors[0]
    assert results == []
    assert (old_package / "models" / "model.onnx").read_bytes() == b"stable"
    assert not (delivery_root / ".yolov8_deploy_staging").exists()


def test_request_preparation_failure_cleans_private_staging(
    monkeypatch,
    tmp_path,
) -> None:
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"weights")
    delivery_root = tmp_path / "deliveries"
    config = _DeployConfig(delivery_root, model_path)
    monkeypatch.setattr(deploy_page_helpers, "GUIConfigManager", lambda: config)
    monkeypatch.setattr(
        deploy_page_helpers,
        "build_deployment_config_snapshot",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            ValueError("invalid snapshot")
        ),
    )
    thread = deploy_page_helpers._DeployThread(
        str(model_path), "edge", True, False, False, False
    )
    errors = []
    thread.error_occurred.connect(errors.append)

    thread.run()

    assert errors == ["invalid snapshot"]
    assert not (delivery_root / ".yolov8_deploy_staging").exists()


def test_late_cancellation_publishes_completed_protocol_result(
    qtbot,
    monkeypatch,
    tmp_path,
) -> None:
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"weights")
    delivery_root = tmp_path / "deliveries"
    old_package = _write_old_package(delivery_root)
    result_marker = tmp_path / "result.ready"
    script = tmp_path / "completed_deploy.py"
    script.write_text(
        "from pathlib import Path\n"
        "import json, sys, time\n"
        "payload = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
        "package = Path(payload['request_dir']) / 'packages' / payload['package_name']\n"
        "for name in ('models', 'scripts', 'configs'):\n"
        "    (package / name).mkdir(parents=True, exist_ok=True)\n"
        "(package / 'models' / 'model.onnx').write_bytes(b'new')\n"
        "(package / 'scripts' / 'run_deployment.py').write_text('', encoding='utf-8')\n"
        "(package / 'scripts' / 'verify_deployment.py').write_text('', encoding='utf-8')\n"
        "(package / 'configs' / 'config.yaml').write_text('deployment: {}', encoding='utf-8')\n"
        "result = {'staged_package_dir': str(package), "
        "'staged_archive_path': '', 'size_bytes': 3}\n"
        "print('__YOLOV8_DEPLOY_RESULT__|' + json.dumps(result), flush=True)\n"
        "Path(sys.argv[2]).write_text('ready', encoding='utf-8')\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    config = _DeployConfig(delivery_root, model_path)
    monkeypatch.setattr(deploy_page_helpers, "GUIConfigManager", lambda: config)
    thread = deploy_page_helpers._DeployThread(
        str(model_path), "edge", True, False, False, False
    )
    monkeypatch.setattr(
        thread,
        "_build_subprocess_command",
        lambda payload: [
            sys.executable,
            str(script),
            str(payload),
            str(result_marker),
        ],
    )
    cancelled = []
    errors = []
    results = []
    thread.cancelled.connect(cancelled.append)
    thread.error_occurred.connect(errors.append)
    thread.finished_ok.connect(lambda path, size: results.append((path, size)))

    thread.start()
    try:
        qtbot.waitUntil(result_marker.is_file, timeout=10_000)
        thread.request_stop()
        qtbot.waitUntil(lambda: not thread.isRunning(), timeout=5_000)
        qtbot.waitUntil(lambda: bool(cancelled), timeout=1_000)

        assert cancelled == [str(old_package.resolve())]
        assert errors == []
        assert results == []
        assert (old_package / "models" / "model.onnx").read_bytes() == b"new"
        assert not (delivery_root / ".yolov8_deploy_staging").exists()
    finally:
        if thread.isRunning():
            thread.request_stop()
            thread.wait(5_000)
