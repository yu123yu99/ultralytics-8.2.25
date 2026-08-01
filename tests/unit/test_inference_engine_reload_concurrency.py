from __future__ import annotations

import threading
import time
from types import SimpleNamespace

from yolov8.core.inference.inference_engine import InferenceEngine
from yolov8.core.inference.inference_gateway import InferenceGateway
from yolov8.utils.inference_worker import (
    build_inference_worker_key,
    run_on_inference_worker,
    shutdown_inference_worker,
)


def test_model_reload_waits_before_queueing_old_worker_cleanup(monkeypatch) -> None:
    """A queued request must drain before reload retires its worker lane."""

    worker_key = build_inference_worker_key(
        "model.pt",
        "cpu",
        owner_key="reload-concurrency-test",
    )
    blocker_started = threading.Event()
    release_blocker = threading.Event()
    request_submitted = threading.Event()
    cleanup_executed = threading.Event()
    failures: list[BaseException] = []

    engine = InferenceEngine.__new__(InferenceEngine)
    engine.config = SimpleNamespace()
    engine._model = object()
    engine._release_requested = False
    engine._runtime_operation_lock = threading.RLock()
    engine._lock = threading.RLock()
    engine._stop_backend_recovery = lambda **_kwargs: None
    engine._stop_backend_observability = lambda: None
    engine._activate_backend_observability_if_needed = lambda: None
    engine._activate_backend_recovery_if_needed = lambda: None

    def execute_original(_source=None, **_kwargs):
        with engine._lock:
            return "source", [], 1.0

    def load_with_policy(_model_path, *, runtime_device=None):
        del runtime_device
        run_on_inference_worker(
            cleanup_executed.set,
            worker_key=worker_key,
        )

    engine._execute_predict_original = execute_original
    engine._load_model_with_policy = load_with_policy

    class _Gateway:
        @staticmethod
        def execute_predict(received_engine, source, **kwargs):
            request_submitted.set()
            return run_on_inference_worker(
                received_engine._execute_predict_original,
                source,
                worker_key=worker_key,
                **kwargs,
            )

    monkeypatch.setattr(
        InferenceGateway,
        "instance",
        classmethod(lambda cls, _config: _Gateway()),
    )

    def blocker() -> None:
        blocker_started.set()
        release_blocker.wait(timeout=2.0)

    def run_and_capture(callback) -> None:
        try:
            callback()
        except BaseException as exc:  # pragma: no cover - assertion evidence
            failures.append(exc)

    blocker_thread = threading.Thread(
        target=lambda: run_on_inference_worker(blocker, worker_key=worker_key),
        daemon=True,
    )
    request_thread = threading.Thread(
        target=lambda: run_and_capture(lambda: engine._execute_predict("image")),
        daemon=True,
    )
    reload_thread = threading.Thread(
        target=lambda: run_and_capture(engine.load_model),
        daemon=True,
    )
    try:
        blocker_thread.start()
        assert blocker_started.wait(timeout=1.0)
        request_thread.start()
        assert request_submitted.wait(timeout=1.0)
        reload_thread.start()
        time.sleep(0.05)
        assert cleanup_executed.is_set() is False

        release_blocker.set()
        request_thread.join(timeout=2.0)
        reload_thread.join(timeout=2.0)
        blocker_thread.join(timeout=2.0)

        assert request_thread.is_alive() is False
        assert reload_thread.is_alive() is False
        assert blocker_thread.is_alive() is False
        assert cleanup_executed.is_set() is True
        assert failures == []
    finally:
        release_blocker.set()
        shutdown_inference_worker(worker_key, wait=False)
