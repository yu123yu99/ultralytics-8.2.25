from concurrent.futures import Future
import logging
import queue
import threading

import pytest

from yolov8.vlm.batch_optimizer import SmartBatchScheduler
from yolov8.vlm.vlm_manager import MiniCPMBackend, OptimizedVLMManager


class _Backend:
    def __init__(self) -> None:
        self.closed = False

    @staticmethod
    def analyze_batch(images, prompts):
        return [f"{image}:{prompt}" for image, prompt in zip(images, prompts, strict=True)]

    def close(self) -> None:
        self.closed = True


class _Buffer:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


def test_smart_batch_scheduler_rejects_mismatched_priorities() -> None:
    scheduler = SmartBatchScheduler(initial_batch_size=2)

    with pytest.raises(ValueError, match="same length"):
        scheduler.schedule_batches(["a", "b"], priority_scores=[1.0])
    with pytest.raises(ValueError, match="greater than zero"):
        SmartBatchScheduler(initial_batch_size=0)


def test_smart_batch_scheduler_handles_equal_priorities_for_unorderable_items() -> None:
    scheduler = SmartBatchScheduler(initial_batch_size=2)
    items = [{"id": 1}, {"id": 2}]

    assert scheduler.schedule_batches(items, priority_scores=[1.0, 1.0]) == [(0, items)]


def test_minicpm_batch_rejects_mismatched_inputs_before_model_loading() -> None:
    backend = object.__new__(MiniCPMBackend)
    backend.model = None

    with pytest.raises(ValueError, match="same length"):
        MiniCPMBackend.analyze_batch(backend, ["a.jpg"], [])


def test_optimized_vlm_close_drains_queue_and_releases_resources() -> None:
    manager = object.__new__(OptimizedVLMManager)
    manager.config = {"shutdown_timeout_sec": 1.0}
    manager.logger = logging.getLogger("test.optimized_vlm_close")
    manager.backend = _Backend()
    manager.shm_buffer = _Buffer()
    manager._warmup_thread = None
    manager._vlm_closed = False
    manager._request_queue = queue.Queue()
    manager._batch_timeout = 0.01
    manager._max_batch_size = 4
    manager._stop_event = threading.Event()
    manager._queue_state_lock = threading.Lock()
    manager._queue_closing = False
    manager._queue_closed = False
    manager._worker_thread = threading.Thread(target=manager._inference_worker, daemon=True)
    manager._worker_thread.start()

    future: Future = manager.analyze_async("frame.jpg", "inspect")

    assert manager.close() is True
    assert future.result(timeout=0.1) == "frame.jpg:inspect"
    assert manager._worker_thread.is_alive() is False
    assert manager.backend.closed is True
    assert manager.shm_buffer.closed is True
    with pytest.raises(RuntimeError, match="closed"):
        manager.analyze_async("late.jpg", "inspect")


def test_vlm_worker_does_not_hide_unexpected_queue_errors() -> None:
    class BrokenQueue:
        @staticmethod
        def get(**kwargs):
            raise RuntimeError("queue storage failed")

    manager = object.__new__(OptimizedVLMManager)
    manager._stop_event = threading.Event()
    manager._request_queue = BrokenQueue()
    manager._batch_timeout = 0.01
    manager._max_batch_size = 1

    with pytest.raises(RuntimeError, match="queue storage failed"):
        manager._inference_worker()
