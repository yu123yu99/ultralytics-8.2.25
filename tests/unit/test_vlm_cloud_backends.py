from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from yolov8.vlm.claude_backend import ClaudeBackend
from yolov8.vlm.gemini_backend import GeminiBackend
from yolov8.vlm.vlm_schema import VLMBackend, VLMResponse


class EmptyConfig:
    def get(self, key: str, default=None):
        return default


def test_gemini_backend_exposes_manager_compatible_methods(monkeypatch) -> None:
    backend = GeminiBackend(cfg=EmptyConfig(), api_key="test-key")
    monkeypatch.setattr(backend, "_init_client", lambda: None)
    monkeypatch.setattr(
        backend,
        "query",
        lambda request: VLMResponse(
            success=True,
            backend=VLMBackend.GEMINI,
            raw_text=f"{getattr(request, 'image_path', '')}:{request.prompt}",
        ),
    )

    assert backend.load_model(precision="fp16") is True
    assert backend.analyze_image("frame.jpg", "检查") == "frame.jpg:检查"
    assert backend.generate_report(["a.jpg", "b.jpg"], {"prompt": "摘要"}) == "a.jpg:摘要\n\nb.jpg:摘要"


def test_claude_backend_exposes_manager_compatible_methods(monkeypatch) -> None:
    backend = ClaudeBackend(cfg=EmptyConfig(), api_key="test-key")
    monkeypatch.setattr(backend, "_init_client", lambda: None)
    monkeypatch.setattr(
        backend,
        "query",
        lambda request: VLMResponse(
            success=False,
            backend=VLMBackend.CLAUDE,
            raw_text="",
            error_message="offline",
        ),
    )

    assert backend.load_model(precision="int8") is True
    assert backend.analyze_image("frame.jpg", "检查") == "Error: offline"


def test_claude_client_initialization_does_not_swallow_interrupt(monkeypatch) -> None:
    class InterruptingClient:
        def __init__(self, **_kwargs):
            raise KeyboardInterrupt

    monkeypatch.setitem(
        sys.modules,
        "anthropic",
        SimpleNamespace(Anthropic=InterruptingClient),
    )
    backend = ClaudeBackend(cfg=EmptyConfig(), api_key="test-key")

    with pytest.raises(KeyboardInterrupt):
        backend._init_client()


def test_claude_client_initialization_preserves_original_error(monkeypatch) -> None:
    class FailingClient:
        def __init__(self, **_kwargs):
            raise ValueError("invalid client configuration")

    monkeypatch.setitem(
        sys.modules,
        "anthropic",
        SimpleNamespace(Anthropic=FailingClient),
    )
    backend = ClaudeBackend(cfg=EmptyConfig(), api_key="test-key")

    with pytest.raises(RuntimeError, match="SDK 初始化失败") as exc_info:
        backend._init_client()

    assert isinstance(exc_info.value.__cause__, ValueError)
