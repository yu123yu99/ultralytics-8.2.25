from __future__ import annotations

import time
from pathlib import Path
from threading import Event

import yaml
from PySide6.QtCore import QThread

from yolov8.gui.dialogs import batch_process_dialog as dialog_module


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)


def test_batch_process_thread_cancels_between_images_and_keeps_output(
    qtbot,
    monkeypatch,
    tmp_path,
) -> None:
    prediction_started = Event()
    release_prediction = Event()
    model_calls: list[str] = []

    class FakeResult:
        @staticmethod
        def save(filename: str) -> None:
            Path(filename).write_bytes(b"prediction")

    class FakeModel:
        def predict(self, source: str, **_kwargs):
            model_calls.append(source)
            prediction_started.set()
            release_prediction.wait(timeout=2)
            return [FakeResult()]

    monkeypatch.setattr(
        dialog_module,
        "load_yolo_family_model",
        lambda _path: (FakeModel(), object()),
    )
    image_a = tmp_path / "a.jpg"
    image_b = tmp_path / "b.jpg"
    image_a.write_bytes(b"a")
    image_b.write_bytes(b"b")
    output_dir = tmp_path / "output"
    thread = dialog_module.BatchProcessThread(
        model_path="model.pt",
        files=[str(image_a), str(image_b)],
        output_dir=str(output_dir),
        source_root=str(tmp_path),
    )
    summaries: list[dict] = []
    cancelled: list[dict] = []
    completed: list[int] = []
    thread.summary_ready.connect(summaries.append)
    thread.cancelled_signal.connect(cancelled.append)
    thread.finished_signal.connect(completed.append)

    try:
        thread.start()
        qtbot.waitUntil(prediction_started.is_set, timeout=2_000)
        thread.request_stop()
        release_prediction.set()
        assert thread.wait(2_000) is True
        qtbot.waitUntil(lambda: bool(cancelled), timeout=2_000)

        assert len(model_calls) == 1
        assert summaries[-1]["cancelled"] is True
        assert summaries[-1]["processed"] == 1
        assert cancelled[-1] == summaries[-1]
        assert completed == []
        assert len(list(output_dir.glob("*.jpg"))) == 1
    finally:
        release_prediction.set()
        if thread.isRunning():
            thread.request_stop()
            assert thread.wait(2_000) is True


def test_batch_process_dialog_shutdown_waits_for_thread(qtbot) -> None:
    dialog = dialog_module.BatchProcessDialog()
    qtbot.addWidget(dialog)

    class BlockingThread(QThread):
        def request_stop(self) -> None:
            self.requestInterruption()

        def run(self) -> None:
            while not self.isInterruptionRequested():
                time.sleep(0.005)

    thread = BlockingThread(dialog)
    dialog.process_thread = thread

    thread.start()
    qtbot.waitUntil(thread.isRunning, timeout=2_000)

    assert dialog.shutdown_background_tasks(timeout_ms=2_000) is True
    assert dialog.process_thread is None
    assert thread.isRunning() is False


def test_batch_process_dialog_shutdown_retains_thread_after_timeout(
    qtbot,
) -> None:
    dialog = dialog_module.BatchProcessDialog()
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


def test_batch_process_dialog_shutdown_config_is_synchronized() -> None:
    values = []
    for relative_path in CONFIG_FILES:
        document = yaml.safe_load(
            (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
        )
        values.append(
            document["gui"]["defaults"]["batch_process_dialog"][
                "background_thread_shutdown_timeout_ms"
            ]
        )

    assert values == [3000] * len(CONFIG_FILES)
