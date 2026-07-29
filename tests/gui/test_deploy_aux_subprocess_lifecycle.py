from __future__ import annotations

from pathlib import Path
import sys
import time

import psutil
import pytest
from PySide6.QtCore import QTimer

from yolov8.gui.widgets import deploy_page as deploy_page_module
from yolov8.gui.widgets import deploy_page_helpers


class _Config:
    def __init__(self, root: Path) -> None:
        self.data = {
            "gui": {
                "defaults": {
                    "deploy_page": {
                        "process_poll_interval_ms": 25,
                        "process_terminate_timeout_ms": 500,
                        "subprocess_output_max_chars": 5000,
                        "auxiliary_staging_dir_name": ".aux-staging",
                    }
                }
            },
            "deployment": {
                "tensorrt_tuning": {
                    "workspace_sizes_gb": [2],
                    "warmup_runs": 0,
                },
                "field_package": {
                    "output_dir": str(root / "deliveries"),
                    "include_health": False,
                    "compress": True,
                },
                "upgrade_assistant": {
                    "report_dir": str(root / "upgrade-reports"),
                },
                "site_backup": {
                    "output_dir": str(root / "site-backups"),
                    "backup_staging_dir_name": ".site-backup-staging",
                    "restore_staging_dir": str(root / ".site-restore-staging"),
                    "lock_filename": ".site-backup.lock",
                    "lock_timeout_ms": 1000,
                    "lock_poll_ms": 10,
                    "max_backup_records": 10,
                    "max_restore_records": 10,
                    "compression_level": 1,
                    "include_weights_default": False,
                },
            },
            "vision": {
                "depth": {
                    "export": {
                        "repository": "example/repo",
                        "hub_model": "Small",
                        "model_name": "midas_small",
                        "input_size": [32, 32],
                        "opset": 12,
                        "fp16": True,
                        "workspace_gb": 2,
                        "export_dir": str(root / "depth"),
                    }
                }
            },
            "filesystem_persistence": {
                "retry_attempts": 1,
                "retry_delay_seconds": 0,
            },
        }

    def get(self, key: str, default=None):
        current = self.data
        for part in key.split("."):
            if not isinstance(current, dict) or part not in current:
                return default
            current = current[part]
        return current


def _cleanup_pid(pid: int | None) -> None:
    if pid is None:
        return
    try:
        process = psutil.Process(pid)
        process.kill()
        process.wait(timeout=2)
    except (psutil.NoSuchProcess, psutil.TimeoutExpired):
        pass


@pytest.mark.parametrize("kind", ["trt", "midas", "field"])
def test_auxiliary_cancellation_terminates_process_tree_and_preserves_outputs(
    kind,
    qtbot,
    monkeypatch,
    tmp_path,
) -> None:
    config = _Config(tmp_path)
    monkeypatch.setattr(deploy_page_helpers, "GUIConfigManager", lambda: config)
    model = tmp_path / "model.pt"
    image = tmp_path / "image.jpg"
    model.write_bytes(b"model")
    image.write_bytes(b"image")

    if kind == "trt":
        stable = tmp_path / "model.fp16.engine"
        stable.write_bytes(b"stable-engine")
        thread = deploy_page_helpers._TRTTuneThread(
            str(model), str(image), ["fp16"], 1
        )
        staging_root = tmp_path / ".aux-staging"
    elif kind == "midas":
        destination = tmp_path / "depth"
        destination.mkdir()
        stable = destination / "midas_small.onnx"
        stable.write_bytes(b"stable-onnx")
        thread = deploy_page_helpers._MidasExportThread()
        staging_root = destination / ".aux-staging"
    else:
        destination = tmp_path / "deliveries"
        destination.mkdir()
        stable = destination / "existing-package.txt"
        stable.write_bytes(b"stable-package")
        thread = deploy_page_helpers._FieldPackageThread(str(model))
        staging_root = destination / ".aux-staging"

    pid_file = tmp_path / f"{kind}.pid"
    script = tmp_path / f"slow_{kind}.py"
    script.write_text(
        "from pathlib import Path\n"
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', "
        "'import time; time.sleep(30)'])\n"
        "Path(sys.argv[1]).write_text(str(child.pid), encoding='utf-8')\n"
        "Path('partial-output').write_bytes(b'partial')\n"
        "print('AUX_STARTED', flush=True)\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        thread,
        "_build_subprocess_command",
        lambda _payload: [sys.executable, str(script), str(pid_file)],
    )
    cancelled = []
    errors = []
    thread.cancelled.connect(lambda: cancelled.append(True))
    thread.error_occurred.connect(errors.append)
    child_pid: int | None = None

    try:
        thread.start()
        qtbot.waitUntil(pid_file.is_file, timeout=10_000)
        child_pid = int(pid_file.read_text(encoding="utf-8"))
        assert psutil.pid_exists(child_pid)

        started = time.perf_counter()
        thread.request_stop()
        qtbot.waitUntil(lambda: not thread.isRunning(), timeout=5_000)
        elapsed = time.perf_counter() - started
        qtbot.waitUntil(lambda: not psutil.pid_exists(child_pid), timeout=3_000)
        qtbot.waitUntil(lambda: bool(cancelled), timeout=1_000)

        assert elapsed < 3.0
        assert cancelled == [True]
        assert errors == []
        assert stable.read_bytes().startswith(b"stable")
        assert not staging_root.exists()
    finally:
        if thread.isRunning():
            thread.request_stop()
            thread.wait(3_000)
        _cleanup_pid(child_pid)


def test_midas_late_cancellation_publishes_completed_onnx_and_removes_stale_engine(
    qtbot,
    monkeypatch,
    tmp_path,
) -> None:
    config = _Config(tmp_path)
    monkeypatch.setattr(deploy_page_helpers, "GUIConfigManager", lambda: config)
    destination = tmp_path / "depth"
    destination.mkdir()
    onnx = destination / "midas_small.onnx"
    engine = destination / "midas_small.engine"
    onnx.write_bytes(b"old-onnx")
    engine.write_bytes(b"stale-engine")
    marker = tmp_path / "result.ready"
    script = tmp_path / "completed_midas.py"
    script.write_text(
        "from pathlib import Path\n"
        "import json, sys, time\n"
        "payload = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
        "request_dir = Path(payload['request_dir'])\n"
        "artifact = request_dir / 'artifacts' / 'midas_small.onnx'\n"
        "artifact.parent.mkdir(parents=True)\n"
        "artifact.write_bytes(b'new-onnx')\n"
        "result = {'staged_onnx': str(artifact), 'staged_engine': '', "
        "'onnx_destination_name': 'midas_small.onnx', "
        "'engine_destination_name': 'midas_small.engine'}\n"
        "print('__YOLOV8_DEPLOY_AUX_RESULT__|' + json.dumps(result), flush=True)\n"
        "Path(sys.argv[2]).write_text('ready', encoding='utf-8')\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    thread = deploy_page_helpers._MidasExportThread()
    monkeypatch.setattr(
        thread,
        "_build_subprocess_command",
        lambda payload: [sys.executable, str(script), str(payload), str(marker)],
    )
    cancelled = []
    completed = []
    errors = []
    thread.cancelled.connect(lambda: cancelled.append(True))
    thread.finished_ok.connect(lambda: completed.append(True))
    thread.error_occurred.connect(errors.append)

    thread.start()
    try:
        qtbot.waitUntil(marker.is_file, timeout=10_000)
        thread.request_stop()
        qtbot.waitUntil(lambda: not thread.isRunning(), timeout=5_000)
        qtbot.waitUntil(lambda: bool(cancelled), timeout=1_000)

        assert cancelled == [True]
        assert completed == []
        assert errors == []
        assert onnx.read_bytes() == b"new-onnx"
        assert not engine.exists()
        assert not destination.joinpath(".aux-staging").exists()
    finally:
        if thread.isRunning():
            thread.request_stop()
            thread.wait(3_000)


@pytest.mark.parametrize(
    "kind",
    [
        "site_backup",
        "site_verify",
        "site_preview",
        "site_restore",
        "upgrade_assistant",
    ],
)
def test_site_operation_cancellation_terminates_process_tree_and_cleans_staging(
    kind,
    qtbot,
    monkeypatch,
    tmp_path,
) -> None:
    config = _Config(tmp_path)
    monkeypatch.setattr(deploy_page_helpers, "GUIConfigManager", lambda: config)
    stable = tmp_path / "stable.txt"
    stable.write_bytes(b"stable")
    thread = deploy_page_helpers._DeployOpsThread(kind, {})
    staging_parent = (
        tmp_path / "upgrade-reports"
        if kind == "upgrade_assistant"
        else tmp_path / "site-backups"
    )
    staging_root = staging_parent / ".aux-staging"
    pid_file = tmp_path / f"{kind}.pid"
    script = tmp_path / f"slow_{kind}.py"
    script.write_text(
        "from pathlib import Path\n"
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', "
        "'import time; time.sleep(30)'])\n"
        "Path(sys.argv[1]).write_text(str(child.pid), encoding='utf-8')\n"
        "Path('partial-output').write_bytes(b'partial')\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        thread,
        "_build_subprocess_command",
        lambda _payload: [sys.executable, str(script), str(pid_file)],
    )
    cancelled = []
    errors = []
    thread.cancelled.connect(lambda job, result: cancelled.append((job, result)))
    thread.error_occurred.connect(lambda job, error: errors.append((job, error)))
    child_pid: int | None = None

    try:
        thread.start()
        qtbot.waitUntil(pid_file.is_file, timeout=10_000)
        child_pid = int(pid_file.read_text(encoding="utf-8"))
        assert psutil.pid_exists(child_pid)

        thread.request_stop()
        qtbot.waitUntil(lambda: not thread.isRunning(), timeout=5_000)
        qtbot.waitUntil(lambda: not psutil.pid_exists(child_pid), timeout=3_000)
        qtbot.waitUntil(lambda: bool(cancelled), timeout=1_000)

        assert cancelled == [(kind, None)]
        assert errors == []
        assert stable.read_bytes() == b"stable"
        assert not staging_root.exists()
    finally:
        if thread.isRunning():
            thread.request_stop()
            thread.wait(3_000)
        _cleanup_pid(child_pid)


def test_site_operation_late_cancellation_retains_completed_verification(
    qtbot,
    monkeypatch,
    tmp_path,
) -> None:
    config = _Config(tmp_path)
    monkeypatch.setattr(deploy_page_helpers, "GUIConfigManager", lambda: config)
    marker = tmp_path / "verification.ready"
    script = tmp_path / "completed_verification.py"
    script.write_text(
        "from pathlib import Path\n"
        "import json, sys, time\n"
        "result = {'ok': True, 'issues': [], 'signature': 'abc', "
        "'file_count': 1, 'total_bytes': 10}\n"
        "print('__YOLOV8_DEPLOY_AUX_RESULT__|' + json.dumps(result), flush=True)\n"
        "Path(sys.argv[1]).write_text('ready', encoding='utf-8')\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    thread = deploy_page_helpers._DeployOpsThread(
        "site_verify",
        {"backup_dir": str(tmp_path / "unused")},
    )
    monkeypatch.setattr(
        thread,
        "_build_subprocess_command",
        lambda _payload: [sys.executable, str(script), str(marker)],
    )
    cancelled = []
    completed = []
    errors = []
    thread.cancelled.connect(lambda job, result: cancelled.append((job, result)))
    thread.finished_ok.connect(lambda job, result: completed.append((job, result)))
    thread.error_occurred.connect(lambda job, error: errors.append((job, error)))

    thread.start()
    try:
        qtbot.waitUntil(marker.is_file, timeout=10_000)
        thread.request_stop()
        qtbot.waitUntil(lambda: not thread.isRunning(), timeout=5_000)
        qtbot.waitUntil(lambda: bool(cancelled), timeout=1_000)

        assert completed == []
        assert errors == []
        assert cancelled[0][0] == "site_verify"
        assert cancelled[0][1]["ok"] is True
        assert not (tmp_path / "site-backups" / ".aux-staging").exists()
    finally:
        if thread.isRunning():
            thread.request_stop()
            thread.wait(3_000)


def test_deploy_page_site_operation_keeps_qt_event_loop_responsive(
    qtbot,
    monkeypatch,
    tmp_path,
) -> None:
    config = _Config(tmp_path)
    monkeypatch.setattr(deploy_page_helpers, "GUIConfigManager", lambda: config)
    monkeypatch.setattr(
        deploy_page_module.ToastNotification,
        "show_message",
        lambda *_args, **_kwargs: None,
    )
    marker = tmp_path / "slow-operation.started"
    script = tmp_path / "slow_operation.py"
    script.write_text(
        "from pathlib import Path\n"
        "import sys, time\n"
        "Path(sys.argv[1]).write_text('started', encoding='utf-8')\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        deploy_page_helpers._DeployOpsThread,
        "_build_subprocess_command",
        lambda _self, _payload: [sys.executable, str(script), str(marker)],
    )
    page = deploy_page_module.DeployPage()
    qtbot.addWidget(page)
    page._restore_backup_dir = "runs/site_backups/unused"

    started = time.perf_counter()
    page._on_verify_site_backup()
    elapsed = time.perf_counter() - started
    assert elapsed < 0.2
    qtbot.waitUntil(marker.is_file, timeout=10_000)

    timer_fired = []
    QTimer.singleShot(25, lambda: timer_fired.append(True))
    qtbot.waitUntil(lambda: bool(timer_fired), timeout=1_000)
    assert page._ops_thread is not None and page._ops_thread.isRunning()

    page._on_verify_site_backup()
    qtbot.waitUntil(lambda: page._ops_thread is None, timeout=5_000)
    assert page._btn_verify_restore.isEnabled() is True
    assert page._btn_verify_restore.text() == "校验备份"
    assert not (tmp_path / "site-backups" / ".aux-staging").exists()
