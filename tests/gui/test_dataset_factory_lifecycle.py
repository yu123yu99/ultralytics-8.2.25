from __future__ import annotations

from pathlib import Path

import psutil
import yaml

from yolov8.gui.dialogs import dataset_factory_dialog as dialog_module
from yolov8.gui.widgets.background_thread_lifecycle import thread_is_running


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)


def _write_process_tree_script(path: Path) -> None:
    path.write_text(
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', "
        "'import time; time.sleep(30)'])\n"
        "print(f'CHILD_PID:{child.pid}', flush=True)\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )


def _cleanup_pid(pid: int | None) -> None:
    if pid is None:
        return
    try:
        process = psutil.Process(pid)
        process.kill()
        process.wait(timeout=2)
    except (psutil.NoSuchProcess, psutil.TimeoutExpired):
        pass


def test_dataset_factory_dialog_shutdown_terminates_owned_process_tree(
    qtbot,
    tmp_path,
) -> None:
    script = tmp_path / "factory_process_tree.py"
    _write_process_tree_script(script)
    dialog = dialog_module.DatasetFactoryDialog()
    qtbot.addWidget(dialog)
    thread = dialog_module._FactoryThread(
        script,
        {},
        terminate_timeout_seconds=0.5,
        parent=dialog,
    )
    lines: list[str] = []
    cancelled: list[bool] = []
    completed: list[str] = []
    errors: list[str] = []
    thread.log_line.connect(lines.append)
    thread.cancelled.connect(lambda: cancelled.append(True))
    thread.finished_ok.connect(completed.append)
    thread.error_occurred.connect(errors.append)
    dialog._thread = thread
    child_pid: int | None = None

    try:
        thread.start()
        qtbot.waitUntil(
            lambda: any(line.startswith("CHILD_PID:") for line in lines),
            timeout=5_000,
        )
        child_pid = int(next(line.split(":", 1)[1] for line in lines if line.startswith("CHILD_PID:")))
        assert psutil.pid_exists(child_pid)

        assert dialog.shutdown_background_tasks(timeout_ms=5_000) is True
        qtbot.waitUntil(lambda: bool(cancelled), timeout=2_000)
        qtbot.waitUntil(lambda: not psutil.pid_exists(child_pid), timeout=2_000)

        assert dialog._thread is None
        assert thread_is_running(thread) is False
        assert completed == []
        assert errors == []
    finally:
        if thread_is_running(thread):
            thread.request_stop()
            thread.wait(2_000)
        _cleanup_pid(child_pid)


def test_dataset_factory_thread_routes_success_and_preview_path(qtbot, tmp_path) -> None:
    script = tmp_path / "factory_success.py"
    script.write_text(
        "print('预览图路径: generated/preview', flush=True)\n",
        encoding="utf-8",
    )
    thread = dialog_module._FactoryThread(
        script,
        {},
        terminate_timeout_seconds=0.5,
    )
    completed: list[str] = []
    errors: list[str] = []
    cancelled: list[bool] = []
    thread.finished_ok.connect(completed.append)
    thread.error_occurred.connect(errors.append)
    thread.cancelled.connect(lambda: cancelled.append(True))

    thread.start()
    assert thread.wait(5_000) is True
    qtbot.waitUntil(lambda: bool(completed), timeout=2_000)

    assert completed == ["generated/preview"]
    assert errors == []
    assert cancelled == []
    assert thread._process is None


def test_dataset_factory_thread_routes_nonzero_exit_as_error(qtbot, tmp_path) -> None:
    script = tmp_path / "factory_failure.py"
    script.write_text("raise SystemExit(7)\n", encoding="utf-8")
    thread = dialog_module._FactoryThread(
        script,
        {},
        terminate_timeout_seconds=0.5,
    )
    completed: list[str] = []
    errors: list[str] = []
    cancelled: list[bool] = []
    thread.finished_ok.connect(completed.append)
    thread.error_occurred.connect(errors.append)
    thread.cancelled.connect(lambda: cancelled.append(True))

    thread.start()
    assert thread.wait(5_000) is True
    qtbot.waitUntil(lambda: bool(errors), timeout=2_000)

    assert completed == []
    assert errors == ["脚本退出码 7"]
    assert cancelled == []
    assert thread._process is None


def test_dataset_factory_dialog_shutdown_retains_thread_after_timeout(qtbot) -> None:
    dialog = dialog_module.DatasetFactoryDialog()
    qtbot.addWidget(dialog)

    class ThreadStub:
        stop_requested = False

        @staticmethod
        def isRunning() -> bool:
            return True

        def request_stop(self) -> None:
            self.stop_requested = True

        @staticmethod
        def wait(_timeout_ms: int) -> bool:
            return False

    thread = ThreadStub()
    dialog._thread = thread

    assert dialog.shutdown_background_tasks(timeout_ms=0) is False
    assert thread.stop_requested is True
    assert dialog._thread is thread


def test_dataset_factory_dialog_lifecycle_config_is_synchronized() -> None:
    shutdown_values = []
    terminate_values = []
    for relative_path in CONFIG_FILES:
        document = yaml.safe_load(
            (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
        )
        settings = document["gui"]["defaults"]["dataset_factory_dialog"]
        shutdown_values.append(settings["background_thread_shutdown_timeout_ms"])
        terminate_values.append(settings["process_terminate_timeout_ms"])

    assert shutdown_values == [3000] * len(CONFIG_FILES)
    assert terminate_values == [1000] * len(CONFIG_FILES)
