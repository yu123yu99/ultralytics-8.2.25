import threading
import time
from collections import OrderedDict
from types import SimpleNamespace

from yolov8.core import video_detector as video_detector_module
from yolov8.core.video_detector import BaseVideoDetector
from yolov8.utils import model_manager as manager_module


def test_shared_video_model_cache_serializes_load_and_inference(monkeypatch):
    created = []

    class FakeRuntime:
        def load(self, model_path, *, device=None):
            created.append((model_path, device))
            time.sleep(0.02)

        def close(self):
            return None

    monkeypatch.setattr(
        manager_module.model_manager,
        "_runtime_factory",
        lambda _config: FakeRuntime(),
    )
    monkeypatch.setattr(manager_module.model_manager, "_pool", OrderedDict())
    monkeypatch.setattr(manager_module.model_manager, "_max_models", 2)
    monkeypatch.setattr(manager_module.model_manager, "_clear_vram", lambda: None)
    BaseVideoDetector._model_cache.clear()
    BaseVideoDetector._model_inference_locks.clear()
    first = object.__new__(BaseVideoDetector)
    second = object.__new__(BaseVideoDetector)
    first.device = "cuda"
    first.conf_threshold = 0.25
    second.device = "0"
    second.conf_threshold = 0.90

    threads = [
        threading.Thread(target=detector._load_model, args=("shared.pt",))
        for detector in (first, second)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=1.0)

    assert all(not thread.is_alive() for thread in threads)
    assert created == [("shared.pt", "cuda:0")]
    assert first.model is second.model
    assert first._inference_lock is second._inference_lock


def test_compatibility_facade_consumes_model_path_once(monkeypatch) -> None:
    captured = {}

    class FakeDetector:
        def __init__(self, model_path, **kwargs):
            captured["model_path"] = model_path
            captured["init_kwargs"] = kwargs

        def detect_video(self, video_path, **kwargs):
            captured["video_path"] = video_path
            captured["detect_kwargs"] = kwargs
            return SimpleNamespace(completed=True)

    monkeypatch.setattr(video_detector_module, "VideoDetector", FakeDetector)

    result = video_detector_module.detect_video(
        "input.mp4",
        model_path="custom.pt",
        show_result=False,
    )

    assert result.completed is True
    assert captured == {
        "model_path": "custom.pt",
        "init_kwargs": {},
        "video_path": "input.mp4",
        "detect_kwargs": {"show_result": False},
    }
