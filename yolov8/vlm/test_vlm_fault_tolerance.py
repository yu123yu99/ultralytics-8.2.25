#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fast pytest coverage for VLM fallback and resource-guard behavior."""
from __future__ import annotations

import sys
import types
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from yolov8.vlm.llava_backend import LLaVABackend
from yolov8.vlm.vlm_router import VLMRouter
from yolov8.vlm.vlm_schema import VLMBackend, VLMRequest, VLMResponse


class _DictConfig:
    def __init__(self, values: dict | None = None) -> None:
        self.values = values or {}

    def get(self, key: str, default=None):
        return self.values.get(key, default)

    def set(self, key: str, value) -> None:
        self.values[key] = value


class _FailingBackend:
    def __init__(self) -> None:
        self.calls = 0

    def query(self, request: VLMRequest) -> VLMResponse:
        self.calls += 1
        raise RuntimeError("primary backend unavailable")


class _SuccessfulBackend:
    def __init__(self, backend: VLMBackend) -> None:
        self.backend = backend
        self.calls = 0
        self.seen_requests: list[VLMRequest] = []

    def query(self, request: VLMRequest) -> VLMResponse:
        self.calls += 1
        self.seen_requests.append(request)
        return VLMResponse(
            success=True,
            backend=self.backend,
            raw_text=f"{self.backend.value} fallback ok",
        )


class _RouterWithFakes(VLMRouter):
    def __init__(self, cfg: _DictConfig, backends: dict[VLMBackend, object]) -> None:
        super().__init__(cfg)  # type: ignore[arg-type]
        self.fake_backends = backends

    def _get_backend(self, backend: VLMBackend):
        return self.fake_backends[backend]


def test_cloud_backend_falls_back_without_mutating_original_request(monkeypatch) -> None:
    import yolov8.vlm.vlm_router as router_module

    monkeypatch.setattr(router_module.time, "sleep", lambda seconds: None)
    primary = _FailingBackend()
    fallback = _SuccessfulBackend(VLMBackend.LLAVA)
    router = _RouterWithFakes(
        _DictConfig({"vlm.default_backend": "gemini", "vlm.max_retries": 2}),
        {VLMBackend.GEMINI: primary, VLMBackend.LLAVA: fallback},
    )
    request = VLMRequest(prompt="inspect frame", backend=VLMBackend.GEMINI)

    response = router.query(request)

    assert response.success is True
    assert response.backend == VLMBackend.LLAVA
    assert primary.calls == 3
    assert fallback.calls == 1
    assert fallback.seen_requests[0].backend == VLMBackend.LLAVA
    assert request.backend == VLMBackend.GEMINI


def test_llava_vram_guard_downgrades_before_transformers_load(monkeypatch) -> None:
    class _Cuda:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def mem_get_info() -> tuple[int, int]:
            return 1 * 1024**3, 8 * 1024**3

    fake_torch = types.SimpleNamespace(cuda=_Cuda(), float16=object())
    calls = {"processor": 0, "model": 0}

    class _AutoProcessor:
        @staticmethod
        def from_pretrained(model_path: str):
            calls["processor"] += 1
            raise AssertionError("transformers should not load when VRAM guard trips")

    class _LlavaModel:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            calls["model"] += 1
            raise AssertionError("model weights should not load when VRAM guard trips")

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoProcessor = _AutoProcessor
    fake_transformers.LlavaForConditionalGeneration = _LlavaModel

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    backend = LLaVABackend(
        _DictConfig(
            {
                "vlm.llava.device": "cuda",
                "vlm.llava.min_free_vram_gb": 999.0,
                "vlm.llava.model_path": "unused-local-model",
            }
        )
    )
    backend._init_model()

    assert backend.model == "MockLocalLLaVAInstance"
    assert calls == {"processor": 0, "model": 0}


def main() -> int:
    primary = _FailingBackend()
    fallback = _SuccessfulBackend(VLMBackend.LLAVA)
    router = _RouterWithFakes(
        _DictConfig({"vlm.default_backend": "gemini", "vlm.max_retries": 0}),
        {VLMBackend.GEMINI: primary, VLMBackend.LLAVA: fallback},
    )
    response = router.query(VLMRequest(prompt="inspect frame", backend=VLMBackend.GEMINI))
    assert response.success is True
    assert response.backend == VLMBackend.LLAVA
    print("[PASS] VLM fallback smoke check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
