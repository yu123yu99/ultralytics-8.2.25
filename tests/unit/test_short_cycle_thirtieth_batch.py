from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest


class DictConfig:
    def __init__(self, values: dict[str, object] | None = None) -> None:
        self.values = values or {}

    def get(self, key: str, default=None):
        return self.values.get(key, default)


class TestLogger:
    def __init__(self) -> None:
        self.error_messages: list[str] = []
        self.warning_messages: list[str] = []

    def error(self, message, *args, **_kwargs) -> None:
        self.error_messages.append(
            str(message) % args if args else str(message)
        )

    def warning(self, message, *args, **_kwargs) -> None:
        self.warning_messages.append(
            str(message) % args if args else str(message)
        )


class MemoryCache:
    def __init__(self, cached=None) -> None:
        self.cached = cached
        self.set_calls: list[tuple[str, str, str, str]] = []

    def get(self, image_path, prompt, model="default"):
        return self.cached

    def set(self, image_path, prompt, result, model="default"):
        self.set_calls.append((image_path, prompt, result, model))


def test_async_vlm_normalizes_inputs_and_coerces_results() -> None:
    from yolov8.vlm.async_manager import AsyncVLMManager

    manager = object.__new__(AsyncVLMManager)
    manager.config = {"max_concurrent": "3.8"}
    manager.cache = MemoryCache()
    manager._max_concurrent = AsyncVLMManager._read_max_concurrent(manager)
    manager._semaphore = None
    manager.analyze = lambda image_path, prompt: {
        "image": image_path,
        "prompt": prompt,
    }

    assert manager._max_concurrent == 3

    result = asyncio.run(manager.analyze_async("frame.jpg", "inspect"))

    assert json.loads(result) == {"image": "frame.jpg", "prompt": "inspect"}
    assert manager.cache.set_calls == [(
        "frame.jpg",
        "inspect",
        result,
        "default",
    )]

    with pytest.raises(ValueError, match="images"):
        asyncio.run(manager.analyze_batch_async("frame.jpg", "inspect"))
    with pytest.raises(ValueError, match="prompts"):
        asyncio.run(manager.analyze_batch_async(["frame.jpg"], object()))
    with pytest.raises(ValueError, match="prompt"):
        asyncio.run(manager.analyze_batch_async(["frame.jpg"], [" "]))
    with pytest.raises(ValueError, match="numeric"):
        AsyncVLMManager.set_max_concurrent(manager, "bad")

    AsyncVLMManager.set_max_concurrent(manager, "2")
    assert manager._max_concurrent == 2


def test_vlm_router_coerces_backend_and_retry_config(monkeypatch) -> None:
    from yolov8.vlm import vlm_router as module
    from yolov8.vlm.vlm_schema import VLMBackend, VLMRequest, VLMResponse

    monkeypatch.setattr(module.time, "sleep", lambda _seconds: None)

    class FailingBackend:
        def __init__(self) -> None:
            self.calls = 0

        def query(self, _request):
            self.calls += 1
            raise RuntimeError("primary unavailable")

    class FallbackBackend:
        def __init__(self) -> None:
            self.seen = []

        def query(self, request):
            self.seen.append(request)
            return VLMResponse(
                success=True,
                backend=VLMBackend.LLAVA,
                raw_text="fallback ok",
            )

    primary = FailingBackend()
    fallback = FallbackBackend()
    router = module.VLMRouter(
        DictConfig(
            {
                "vlm.default_backend": "GEMINI",
                "vlm.max_retries": "bad",
            }
        )
    )
    router._get_backend = lambda backend: (
        primary if backend == VLMBackend.GEMINI else fallback
    )
    request = VLMRequest(prompt="inspect", backend="gemini")

    response = router.query(request)

    assert response.success is True
    assert response.backend == VLMBackend.LLAVA
    assert primary.calls == 4
    assert fallback.seen[0].backend == VLMBackend.LLAVA
    assert request.backend == "gemini"

    bad_default = module.VLMRouter(
        DictConfig({"vlm.default_backend": "missing"})
    )
    assert bad_default._resolve_backend_enum() == VLMBackend.LLAVA


def test_optimized_vlm_cache_key_and_batch_contract(monkeypatch) -> None:
    from yolov8.vlm import optimized_manager as module

    class Backend:
        api_type = "gemini"

        def analyze_batch(self, images, prompts):
            return [
                f"{image}:{prompt}"
                for image, prompt in zip(images, prompts, strict=True)
            ]

    cache = MemoryCache()
    manager = object.__new__(module.OptimizedVLMManager)
    manager.backend = Backend()
    manager.use_cache = True
    manager.cache = cache
    manager.batch_size = 2
    manager.gpu_optimizer = SimpleNamespace(
        optimize_for_gpu=lambda **_kwargs: "bad"
    )
    manager.logger = TestLogger()

    monkeypatch.setattr(
        module.VLMManager,
        "analyze",
        lambda _self, image_path, prompt: f"fresh:{image_path}:{prompt}",
    )

    assert manager.analyze("frame.jpg", "inspect") == "fresh:frame.jpg:inspect"
    assert cache.set_calls[-1] == (
        "frame.jpg",
        "inspect",
        "fresh:frame.jpg:inspect",
        "gemini",
    )

    results = manager.analyze_batch(["a.jpg", "b.jpg"], ["pa", "pb"])

    assert results == ["a.jpg:pa", "b.jpg:pb"]
    assert cache.set_calls[-2:] == [
        ("a.jpg", "pa", "a.jpg:pa", "gemini"),
        ("b.jpg", "pb", "b.jpg:pb", "gemini"),
    ]

    class ShortBackend:
        def analyze_batch(self, _images, _prompts):
            return []

    manager.backend = ShortBackend()
    with pytest.raises(RuntimeError, match="0 responses for 1 requests"):
        manager.analyze_batch(["a.jpg"], ["pa"], use_cache=False)
