from __future__ import annotations

import time
from pathlib import Path
from threading import Event

import yaml

from yolov8.gui.dialogs.model_optimizer_dialog import (
    ModelOptimizerDialog,
    ModelOptimizerThread,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)


def test_optimizer_thread_suppresses_success_after_cancellation(qtbot) -> None:
    started = Event()
    release = Event()

    def optimize(_model_path: str, **_kwargs):
        started.set()
        release.wait(timeout=2)
        return "model.onnx"

    thread = ModelOptimizerThread(
        "model.pt",
        "onnx",
        False,
        False,
        optimize_func=optimize,
    )
    successes: list[str] = []
    failures: list[str] = []
    cancelled: list[bool] = []
    thread.finished_signal.connect(successes.append)
    thread.failed_signal.connect(failures.append)
    thread.cancelled_signal.connect(lambda: cancelled.append(True))

    try:
        thread.start()
        qtbot.waitUntil(started.is_set, timeout=2_000)
        thread.request_stop()
        release.set()
        assert thread.wait(2_000) is True
        qtbot.waitUntil(lambda: bool(cancelled), timeout=2_000)

        assert successes == []
        assert failures == []
    finally:
        release.set()
        if thread.isRunning():
            thread.request_stop()
            thread.wait(2_000)


def test_optimizer_dialog_shutdown_waits_for_real_thread(qtbot) -> None:
    dialog = ModelOptimizerDialog()
    qtbot.addWidget(dialog)

    class BlockingThread(ModelOptimizerThread):
        def run(self) -> None:
            while not self.isInterruptionRequested():
                time.sleep(0.005)

    thread = BlockingThread(
        "model.pt",
        "onnx",
        False,
        False,
        parent=dialog,
    )
    dialog.process_thread = thread
    thread.start()
    qtbot.waitUntil(thread.isRunning, timeout=2_000)

    assert dialog.shutdown_background_tasks(timeout_ms=2_000) is True
    assert dialog.process_thread is None


def test_optimizer_dialog_shutdown_retains_thread_after_timeout(qtbot) -> None:
    dialog = ModelOptimizerDialog()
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
    dialog.process_thread = thread

    assert dialog.shutdown_background_tasks(timeout_ms=0) is False
    assert thread.stop_requested is True
    assert dialog.process_thread is thread


def test_optimizer_dialog_config_is_synchronized() -> None:
    values = []
    for relative_path in CONFIG_FILES:
        document = yaml.safe_load(
            (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
        )
        values.append(
            document["gui"]["defaults"]["model_optimizer_dialog"][
                "background_thread_shutdown_timeout_ms"
            ]
        )

    assert values == [3000] * len(CONFIG_FILES)
