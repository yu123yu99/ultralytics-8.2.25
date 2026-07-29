import logging
import threading

from yolov8.vlm import vlm_manager as module


class _BlockingBatchBackend:
    def __init__(self):
        self.calls = []
        self.started = threading.Event()
        self.release = threading.Event()

    def analyze_batch(self, images, prompts):
        self.calls.append((list(images), list(prompts)))
        self.started.set()
        if not self.release.wait(timeout=2):
            raise TimeoutError("test backend was not released")
        return [
            f"{image}:{prompt}"
            for image, prompt in zip(images, prompts, strict=True)
        ]


def test_cancelled_future_does_not_stop_vlm_batch_worker(monkeypatch):
    backend = _BlockingBatchBackend()

    def fake_base_init(self, *_args, **_kwargs):
        self.config = {
            "batch_timeout": 0.02,
            "max_batch_size": 2,
            "shutdown_timeout_sec": 1.0,
        }
        self.backend = backend
        self.logger = logging.getLogger("test-vlm-queue")
        self._vlm_closed = False
        self._warmup_thread = None
        self.shm_buffer = None

    monkeypatch.setattr(module.VLMManager, "__init__", fake_base_init)
    manager = module.OptimizedVLMManager()
    try:
        cancelled = manager.analyze_async("cancelled.jpg", "cancel")
        survivor = manager.analyze_async("survivor.jpg", "keep")
        assert backend.started.wait(timeout=1)

        assert cancelled.cancel() is True
        backend.release.set()

        assert survivor.result(timeout=1) == "survivor.jpg:keep"
        assert manager._worker_thread.is_alive()
        assert manager.analyze_async("next.jpg", "next").result(timeout=1) == (
            "next.jpg:next"
        )
        assert backend.calls[0] == (
            ["cancelled.jpg", "survivor.jpg"],
            ["cancel", "keep"],
        )
    finally:
        backend.release.set()
        assert manager.close(timeout_sec=1.0) is True
