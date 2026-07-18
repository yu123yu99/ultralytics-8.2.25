import gc
import threading

import torch

from yolov8.utils.system.resource_context import MemoryOrchestrator


def test_force_collect_runs_python_gc_on_main_thread(monkeypatch):
    calls = []
    monkeypatch.setattr(gc, "collect", lambda: calls.append("gc") or 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    MemoryOrchestrator.force_collect()

    assert calls == ["gc"]


def test_force_collect_skips_python_gc_in_worker_but_keeps_cuda_cleanup(monkeypatch):
    calls = []
    monkeypatch.setattr(gc, "collect", lambda: calls.append("gc") or 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("empty_cache"))
    monkeypatch.setattr(torch.cuda, "ipc_collect", lambda: calls.append("ipc_collect"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: calls.append("synchronize"))

    worker = threading.Thread(target=MemoryOrchestrator.force_collect)
    worker.start()
    worker.join(timeout=5.0)

    assert not worker.is_alive()
    assert calls == ["empty_cache", "ipc_collect", "synchronize"]
