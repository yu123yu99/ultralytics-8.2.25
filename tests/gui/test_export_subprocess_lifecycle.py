from __future__ import annotations

import sys
import time

import psutil

from yolov8.gui.widgets.export_page_helpers import _ExportThread


def _cleanup_pid(pid: int | None) -> None:
    if pid is None:
        return
    try:
        process = psutil.Process(pid)
        process.kill()
        process.wait(timeout=2)
    except (psutil.NoSuchProcess, psutil.TimeoutExpired):
        pass


def test_export_cancellation_terminates_process_tree_and_preserves_old_artifact(
    qtbot,
    monkeypatch,
    tmp_path,
) -> None:
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"weights")
    existing_artifact = tmp_path / "model.onnx"
    existing_artifact.write_bytes(b"old-artifact")
    child_pid_file = tmp_path / "child.pid"
    script = tmp_path / "slow_export.py"
    script.write_text(
        "from pathlib import Path\n"
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', "
        "'import time; time.sleep(30)'])\n"
        "Path(sys.argv[1]).write_text(str(child.pid), encoding='utf-8')\n"
        "Path('partial.onnx').write_bytes(b'partial')\n"
        "print('EXPORT_STARTED', flush=True)\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )

    thread = _ExportThread(str(model_path), "onnx", 32, False)
    monkeypatch.setattr(
        thread,
        "_build_subprocess_command",
        lambda _payload: [sys.executable, str(script), str(child_pid_file)],
    )
    cancelled: list[str] = []
    results: list[str] = []
    errors: list[str] = []
    thread.cancelled.connect(cancelled.append)
    thread.result_ready.connect(results.append)
    thread.error_occurred.connect(errors.append)
    child_pid: int | None = None

    try:
        thread.start()
        qtbot.waitUntil(child_pid_file.is_file, timeout=10_000)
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
        assert existing_artifact.read_bytes() == b"old-artifact"
        assert not (tmp_path / ".yolov8_export_staging").exists()
    finally:
        if thread.isRunning():
            thread.request_stop()
            thread.wait(3_000)
        _cleanup_pid(child_pid)
