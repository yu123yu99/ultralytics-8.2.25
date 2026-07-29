from __future__ import annotations

import time
from pathlib import Path
from threading import Event

import yaml

from yolov8.gui.dialogs import hardware_profiler_dialog as dialog_module
from yolov8.optimization import hardware_profiler as profiler_module


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)


def _make_thread(parent=None):
    return dialog_module._ProfileThread(
        model_path="model.pt",
        imgsz=8,
        device="cpu",
        start_batch=1,
        max_batch_limit=4,
        growth_factor=1.5,
        latency_iterations=2,
        latency_warmup_iterations=1,
        parent=parent,
    )


def test_hardware_profile_thread_cancels_without_emitting_result(
    qtbot,
    monkeypatch,
) -> None:
    started = Event()

    class FakeProfiler:
        def __init__(self, _model_path, device):
            assert device == "cpu"

        @staticmethod
        def profile_max_batch_size(*, should_cancel, **_kwargs):
            started.set()
            while not should_cancel():
                time.sleep(0.005)
            raise profiler_module.ProfilingCancelled()

        @staticmethod
        def profile_latency_breakdown(**_kwargs):
            raise AssertionError("取消后不应执行延迟分析")

    monkeypatch.setattr(profiler_module, "HardwareProfiler", FakeProfiler)
    thread = _make_thread()
    cancelled: list[bool] = []
    results: list[tuple[dict, dict]] = []
    errors: list[str] = []
    thread.cancelled.connect(lambda: cancelled.append(True))
    thread.result_ready.connect(lambda first, second: results.append((first, second)))
    thread.error_occurred.connect(errors.append)

    try:
        thread.start()
        qtbot.waitUntil(started.is_set, timeout=2_000)
        thread.request_stop()
        assert thread.wait(2_000) is True
        qtbot.waitUntil(lambda: bool(cancelled), timeout=2_000)

        assert results == []
        assert errors == []
    finally:
        if thread.isRunning():
            thread.request_stop()
            thread.wait(2_000)


def test_hardware_profiler_dialog_shutdown_waits_for_real_thread(qtbot) -> None:
    dialog = dialog_module.HardwareProfilerDialog()
    qtbot.addWidget(dialog)
    thread = _make_thread(parent=dialog)

    def cancellable_run() -> None:
        while not thread.isInterruptionRequested():
            time.sleep(0.005)

    thread.run = cancellable_run
    dialog.t = thread
    thread.start()
    qtbot.waitUntil(thread.isRunning, timeout=2_000)

    assert dialog.shutdown_background_tasks(timeout_ms=2_000) is True
    assert dialog.t is None


def test_hardware_profiler_dialog_shutdown_retains_thread_after_timeout(
    qtbot,
) -> None:
    dialog = dialog_module.HardwareProfilerDialog()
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
    dialog.t = thread

    assert dialog.shutdown_background_tasks(timeout_ms=0) is False
    assert thread.stop_requested is True
    assert dialog.t is thread


def test_hardware_profiler_dialog_config_is_synchronized() -> None:
    settings = []
    for relative_path in CONFIG_FILES:
        document = yaml.safe_load(
            (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
        )
        settings.append(document["gui"]["defaults"]["hardware_profiler_dialog"])

    assert all(value == settings[0] for value in settings)
    assert settings[0]["background_thread_shutdown_timeout_ms"] == 3000
    assert settings[0]["cpu_max_batch_limit"] < settings[0]["gpu_max_batch_limit"]
