from __future__ import annotations

import os
import sqlite3
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest


class DictConfig:
    def __init__(self, values: dict[str, object]) -> None:
        self.values = values

    def get(self, key: str, default=None):
        return self.values.get(key, default)


class FakeEventBus:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict, str]] = []

    def publish(self, topic, payload, sender="system") -> None:
        self.events.append((topic, payload, sender))

    @staticmethod
    def get_timestamp() -> float:
        return 123.45


class TestLogger:
    def __init__(self) -> None:
        self.info_messages: list[str] = []
        self.warning_messages: list[str] = []
        self.error_messages: list[str] = []
        self.debug_messages: list[str] = []

    def info(self, message, *args, **_kwargs) -> None:
        self.info_messages.append(str(message) % args if args else str(message))

    def warning(self, message, *args, **_kwargs) -> None:
        self.warning_messages.append(str(message) % args if args else str(message))

    def error(self, message, *args, **_kwargs) -> None:
        self.error_messages.append(str(message) % args if args else str(message))

    def debug(self, message, *args, **_kwargs) -> None:
        self.debug_messages.append(str(message) % args if args else str(message))


def test_vlm_backend_adaptive_precision_branches(monkeypatch) -> None:
    from yolov8.vlm import vlm_manager as module

    backend = object.__new__(module.MiniCPMBackend)
    backend.logger = TestLogger()

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: False,
            mem_get_info=lambda: (0, 0),
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert module.VLMBackend._get_adaptive_precision(backend) == "fp32"

    fake_torch.cuda.is_available = lambda: True
    fake_torch.cuda.mem_get_info = lambda: (5 * 1024**3, 16 * 1024**3)
    assert module.VLMBackend._get_adaptive_precision(backend) == "int4"

    fake_torch.cuda.mem_get_info = lambda: (8 * 1024**3, 16 * 1024**3)
    assert module.VLMBackend._get_adaptive_precision(backend) == "int8"

    fake_torch.cuda.mem_get_info = lambda: (14 * 1024**3, 16 * 1024**3)
    assert module.VLMBackend._get_adaptive_precision(backend) == "fp16"

    fake_torch.cuda.mem_get_info = lambda: (_ for _ in ()).throw(RuntimeError("cuda unavailable"))
    assert module.VLMBackend._get_adaptive_precision(backend) == "fp16"
    assert backend.logger.warning_messages


def test_vlm_backend_base_initialization_and_default_batch(monkeypatch) -> None:
    from yolov8.vlm import vlm_manager as module

    config_module = ModuleType("yolov8.utils.config")
    config_module.ConfigManager = lambda: "config"
    monkeypatch.setitem(sys.modules, "yolov8.utils.config", config_module)

    router_configs: list[object] = []
    monkeypatch.setattr(module, "VLMCloudRouter", lambda cfg: router_configs.append(cfg) or f"router:{cfg}")

    class ConcreteBackend(module.VLMBackend):
        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []
            super().__init__(model_path="model-path", logger=TestLogger())

        def load_model(self):
            return None

        def analyze_image(self, image_path: str, prompt: str) -> str:
            self.calls.append((image_path, prompt))
            return f"{image_path}:{prompt}"

        def generate_report(self, images, context) -> str:
            return f"{len(images)}:{context}"

    backend = ConcreteBackend()

    assert backend.model_path == "model-path"
    assert backend.model is None
    assert backend.tokenizer is None
    assert backend.router == "router:config"
    assert backend._warmup_complete is False
    assert router_configs == ["config"]
    assert backend.analyze_batch(["a.jpg", "b.jpg"], ["pa", "pb"]) == ["a.jpg:pa", "b.jpg:pb"]


def test_vlm_manager_config_warmup_and_backend_instance_helpers(monkeypatch) -> None:
    import threading

    from yolov8.vlm import vlm_manager as module

    config_module = ModuleType("yolov8.utils.config")

    class FakeConfigManager:
        def get(self, key, default=None):
            assert key == "vlm"
            return {"batch_timeout": 0.2}

    config_module.ConfigManager = FakeConfigManager
    monkeypatch.setitem(sys.modules, "yolov8.utils.config", config_module)
    manager = object.__new__(module.VLMManager)
    assert module.VLMManager._load_vlm_config(manager) == {"batch_timeout": 0.2}

    config_module.ConfigManager = lambda: (_ for _ in ()).throw(RuntimeError("config broken"))
    assert module.VLMManager._load_vlm_config(manager) == {}

    threads: list[object] = []

    class FakeThread:
        def __init__(self, target, daemon=False) -> None:
            self.target = target
            self.daemon = daemon
            self.started = False
            threads.append(self)

        def start(self) -> None:
            self.started = True

    monkeypatch.setattr(threading, "Thread", FakeThread)
    manager._warmup_worker = lambda: None
    module.VLMManager.start_warmup(manager)
    assert manager._warmup_thread is threads[0]
    assert threads[0].daemon is True
    assert threads[0].started is True

    calls: list[tuple[str, object, object]] = []
    manager._create_backend = lambda backend_type, model_path, api_key: calls.append(
        (backend_type, model_path, api_key)
    ) or f"backend:{backend_type}"
    assert module.VLMManager._get_backend_instance(manager, "mock") == "backend:mock"
    assert calls == [("mock", None, None)]

    manager._create_backend = lambda *_args: (_ for _ in ()).throw(RuntimeError("missing"))
    assert module.VLMManager._get_backend_instance(manager, "missing") is None


def test_vlm_manager_init_and_proxy_methods(monkeypatch) -> None:
    from yolov8.vlm import vlm_manager as module

    class DummyBuffer:
        def __init__(self, name, shape) -> None:
            self.name = name
            self.shape = shape
            self.attached = False

        def attach(self) -> None:
            self.attached = True

    class Backend:
        def analyze_batch(self, images, prompts):
            return [
                f"{image}:{prompt}"
                for image, prompt in zip(images, prompts, strict=True)
            ]

        def generate_report(self, images, context):
            return f"report:{len(images)}:{context['site']}"

    monkeypatch.setattr(module, "SharedImageBuffer", DummyBuffer)
    monkeypatch.setattr(module.VLMManager, "_load_vlm_config", lambda self: {"precision": "fp16"})
    monkeypatch.setattr(module.VLMManager, "_create_backend", lambda self, *_args, **_kwargs: Backend())
    warmups: list[bool] = []
    monkeypatch.setattr(module.VLMManager, "start_warmup", lambda self: warmups.append(True))

    manager = module.VLMManager(backend="mock", model_path="model", api_key="key", logger=TestLogger())

    assert manager.config == {"precision": "fp16"}
    assert manager.shm_buffer.name == "vlm_shared_frame"
    assert manager.shm_buffer.shape == (640, 640, 3)
    assert manager.shm_buffer.attached is True
    assert manager.semantic_cache == {}
    assert warmups == [True]
    assert manager.analyze_batch(["a", "b"], ["pa", "pb"]) == ["a:pa", "b:pb"]
    assert manager.generate_report(["a", "b"], {"site": "line-a"}) == "report:2:line-a"


def test_vlm_manager_l2_cache_and_shared_memory_paths(monkeypatch) -> None:
    from yolov8.vlm.vlm_manager import VLMManager

    class Backend:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []

        def analyze_image(self, image_path: str, prompt: str) -> str:
            self.calls.append((image_path, prompt))
            return f"fresh:{image_path}:{prompt}"

    class Lock:
        def __init__(self) -> None:
            self.entered = 0

        def __enter__(self):
            self.entered += 1

        def __exit__(self, exc_type, exc, tb):
            return False

    db_queries: list[str] = []
    db_upserts: list[tuple[str, str]] = []
    db_module = ModuleType("yolov8.utils.database")
    db_module.db_manager = SimpleNamespace(
        query_semantic_cache=lambda key: db_queries.append(key) or "cached-result",
        upsert_semantic_cache=lambda key, value: db_upserts.append((key, value)),
    )
    monkeypatch.setitem(sys.modules, "yolov8.utils.database", db_module)

    backend = Backend()
    manager = object.__new__(VLMManager)
    manager.logger = SimpleNamespace(debug=lambda *args, **kwargs: None, error=lambda *args, **kwargs: None)
    manager.backend = backend
    manager.semantic_cache = {}
    manager._get_image_hash = lambda path: f"hash:{path}"
    manager.shm_buffer = SimpleNamespace(buffer=None, lock=nullcontext())

    cached = manager.analyze("frame.jpg", "inspect")
    assert cached == "[L2-DB-Cached] cached-result"
    assert backend.calls == []
    assert manager.semantic_cache
    assert db_queries

    db_module.db_manager = SimpleNamespace(
        query_semantic_cache=lambda key: None,
        upsert_semantic_cache=lambda key, value: db_upserts.append((key, value)),
    )
    lock = Lock()
    manager.semantic_cache = {}
    manager.shm_buffer = SimpleNamespace(buffer=object(), lock=lock)
    fresh = manager.analyze("frame.jpg", "inspect-shm", use_shm=True)

    assert fresh == "fresh:frame.jpg:inspect-shm"
    assert lock.entered == 1
    assert backend.calls == [("frame.jpg", "inspect-shm")]
    assert db_upserts[-1][1] == fresh


def test_vlm_manager_cache_eviction_handles_normal_and_keyerror_paths(monkeypatch) -> None:
    from yolov8.vlm.vlm_manager import VLMManager

    class Backend:
        def analyze_image(self, image_path: str, prompt: str) -> str:
            return f"fresh:{image_path}:{prompt}"

    db_module = ModuleType("yolov8.utils.database")
    db_module.db_manager = SimpleNamespace(
        query_semantic_cache=lambda _key: None,
        upsert_semantic_cache=lambda _key, _value: None,
    )
    monkeypatch.setitem(sys.modules, "yolov8.utils.database", db_module)

    manager = object.__new__(VLMManager)
    manager.logger = TestLogger()
    manager.backend = Backend()
    manager._get_image_hash = lambda path: f"hash:{path}"
    manager.shm_buffer = SimpleNamespace(buffer=None, lock=nullcontext())
    manager.semantic_cache = {f"k{i}": f"v{i}" for i in range(201)}

    result = manager.analyze("frame.jpg", "inspect")
    assert result == "fresh:frame.jpg:inspect"
    assert "k0" not in manager.semantic_cache
    assert len(manager.semantic_cache) == 200

    class PopRaisesDict(dict):
        def pop(self, key, default=None):
            raise KeyError(key)

    manager.semantic_cache = PopRaisesDict({f"k{i}": f"v{i}" for i in range(201)})
    assert manager.analyze("frame-2.jpg", "inspect") == "fresh:frame-2.jpg:inspect"
    assert len(manager.semantic_cache) == 202


def test_vlm_backend_selection_and_api_failure_paths(monkeypatch, tmp_path) -> None:
    from yolov8.vlm import vlm_manager as module

    real_api_backend = module.APIBackend

    class FakeBackend:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs

    class FakeAPIBackend:
        def __init__(self, api_type, api_key=None, logger=None) -> None:
            self.api_type = api_type
            self.api_key = api_key
            self.logger = logger

    monkeypatch.setattr(module, "MiniCPMBackend", FakeBackend)
    monkeypatch.setattr(module, "MockBackend", FakeBackend)
    monkeypatch.setattr(module, "APIBackend", FakeAPIBackend)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    manager = object.__new__(module.VLMManager)
    manager.logger = TestLogger()
    local_model = tmp_path / "local-minicpm"
    local_model.mkdir()

    local_backend = manager._create_backend("auto", str(local_model), None)
    assert isinstance(local_backend, FakeBackend)
    assert local_backend.kwargs["model_path"] == str(local_model)

    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    api_backend = manager._create_backend("auto", None, None)
    assert isinstance(api_backend, FakeAPIBackend)
    assert api_backend.api_type == "openai"

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    mock_backend = manager._create_backend("auto", None, None)
    assert isinstance(mock_backend, FakeBackend)

    with pytest.raises(ValueError):
        manager._create_backend("unsupported", None, None)

    api = object.__new__(real_api_backend)
    api.api_type = "openai"
    api.api_key = "test-key"
    api.logger = TestLogger()
    image_path = tmp_path / "frame.jpg"
    image_path.write_bytes(b"not-a-real-jpeg")

    fake_openai = ModuleType("openai")

    class FailingOpenAI:
        def __init__(self, **_kwargs) -> None:
            raise RuntimeError("offline")

    fake_openai.OpenAI = FailingOpenAI
    monkeypatch.setitem(sys.modules, "openai", fake_openai)

    assert api.analyze_image(str(image_path), "inspect").startswith("API ")
    assert api.logger.error_messages

    api.api_type = "unknown"
    assert "unknown" in api.analyze_image(str(image_path), "inspect")


def test_vlm_backend_direct_creation_and_minicpm_load_failure(monkeypatch, tmp_path) -> None:
    from yolov8.vlm import vlm_manager as module

    class FakeLLaVA:
        def __init__(self, model_path=None, logger=None) -> None:
            self.model_path = model_path
            self.logger = logger

    class FakeClaude:
        def __init__(self, api_key=None, logger=None) -> None:
            self.api_key = api_key
            self.logger = logger

    class FakeGemini:
        def __init__(self, api_key=None, logger=None) -> None:
            self.api_key = api_key
            self.logger = logger

    class FakeAPI:
        def __init__(self, api_type=None, api_key=None, logger=None) -> None:
            self.api_type = api_type
            self.api_key = api_key
            self.logger = logger

    llava_module = ModuleType("yolov8.vlm.llava_backend")
    llava_module.LLaVABackend = FakeLLaVA
    claude_module = ModuleType("yolov8.vlm.claude_backend")
    claude_module.ClaudeBackend = FakeClaude
    gemini_module = ModuleType("yolov8.vlm.gemini_backend")
    gemini_module.GeminiBackend = FakeGemini
    monkeypatch.setitem(sys.modules, "yolov8.vlm.llava_backend", llava_module)
    monkeypatch.setitem(sys.modules, "yolov8.vlm.claude_backend", claude_module)
    monkeypatch.setitem(sys.modules, "yolov8.vlm.gemini_backend", gemini_module)
    monkeypatch.setattr(module, "APIBackend", FakeAPI)

    manager = object.__new__(module.VLMManager)
    manager.logger = TestLogger()
    assert isinstance(manager._create_backend("llava", "llava-model", None), FakeLLaVA)
    assert manager._create_backend("claude", None, "claude-key").api_key == "claude-key"
    assert manager._create_backend("gemini", None, "gemini-key").api_key == "gemini-key"
    assert manager._create_backend("openai", None, "openai-key").api_type == "openai"

    llava_path = tmp_path / "llava-local"
    llava_path.mkdir()
    auto_llava = manager._create_backend("auto", str(llava_path), None)
    assert isinstance(auto_llava, FakeLLaVA)

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "env-claude")
    assert isinstance(manager._create_backend("auto", None, None), FakeClaude)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "env-gemini")
    assert isinstance(manager._create_backend("auto", None, None), FakeGemini)

    fake_transformers = ModuleType("transformers")
    fake_transformers.AutoModel = SimpleNamespace(
        from_pretrained=lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("load failed"))
    )
    fake_transformers.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *_args, **_kwargs: "tokenizer")
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(float16="float16"))

    backend = object.__new__(module.MiniCPMBackend)
    backend.model_path = "broken-minicpm"
    backend.logger = TestLogger()
    with pytest.raises(RuntimeError, match="load failed"):
        module.MiniCPMBackend.load_model(backend, precision="fp32")
    assert backend.logger.error_messages


def test_vlm_warmup_report_and_minicpm_error_fallback(monkeypatch) -> None:
    from yolov8.vlm import vlm_manager as module

    prepared: list[float] = []
    resource_module = ModuleType("yolov8.utils.resource_context")

    class FakeMemoryOrchestrator:
        def prepare_for_heavy_model(self, required_gb: float) -> None:
            prepared.append(required_gb)

    resource_module.MemoryOrchestrator = FakeMemoryOrchestrator
    monkeypatch.setitem(sys.modules, "yolov8.utils.resource_context", resource_module)

    class WarmBackend:
        def __init__(self) -> None:
            self.precisions: list[str] = []

        def load_model(self, precision: str) -> None:
            self.precisions.append(precision)

    manager = object.__new__(module.VLMManager)
    manager.config = {"heavy_model_gb": 3.5, "precision": "int8"}
    manager.logger = TestLogger()
    manager.backend = WarmBackend()
    manager._warmup_worker()

    assert prepared == [3.5]
    assert manager.backend.precisions == ["int8"]
    assert any("Warmup completed" in message for message in manager.logger.info_messages)

    manager.backend = SimpleNamespace(load_model=lambda precision: (_ for _ in ()).throw(RuntimeError("boom")))
    manager.logger = TestLogger()
    manager._warmup_worker()
    assert any("Warmup failed" in message for message in manager.logger.warning_messages)

    api = object.__new__(module.APIBackend)
    api.analyze_image = lambda image_path, prompt: f"analysis:{Path(image_path).name}:{'line-a' in prompt}"
    report = module.APIBackend.generate_report(api, ["a.jpg", "b.jpg"], {"site": "line-a"})
    assert "##" in report
    assert "analysis:a.jpg:True" in report
    assert "analysis:b.jpg:True" in report

    minicpm = object.__new__(module.MiniCPMBackend)
    minicpm.model = object()
    minicpm.tokenizer = None
    minicpm.logger = TestLogger()
    results = module.MiniCPMBackend._inference_batch(
        minicpm,
        ["missing-a.jpg", "missing-b.jpg"],
        ["p1", "p2"],
    )
    assert len(results) == 2
    assert all(result.startswith("Error:") for result in results)
    assert minicpm.logger.error_messages


def test_minicpm_load_model_quantization_branches(monkeypatch) -> None:
    from yolov8.vlm import vlm_manager as module

    captured: list[dict[str, object]] = []
    tokenizer_calls: list[tuple[str, bool]] = []
    bit_configs: list[dict[str, object]] = []

    class FakeModel:
        def __init__(self) -> None:
            self.eval_called = False

        def eval(self) -> None:
            self.eval_called = True

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(**kwargs):
            model = FakeModel()
            kwargs["model"] = model
            captured.append(kwargs)
            return model

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(model_path, trust_remote_code=False):
            tokenizer_calls.append((model_path, trust_remote_code))
            return "tokenizer"

    class FakeBitsAndBytesConfig:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs
            bit_configs.append(kwargs)

    fake_transformers = ModuleType("transformers")
    fake_transformers.AutoModel = FakeAutoModel
    fake_transformers.AutoTokenizer = FakeAutoTokenizer
    fake_transformers.BitsAndBytesConfig = FakeBitsAndBytesConfig
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(float16="float16"))

    backend = object.__new__(module.MiniCPMBackend)
    backend.model_path = "minicpm-model"
    backend.logger = TestLogger()
    backend._get_adaptive_precision = lambda: "int4"

    module.MiniCPMBackend.load_model(backend, precision="auto")
    module.MiniCPMBackend.load_model(backend, precision="int8")
    module.MiniCPMBackend.load_model(backend, precision="fp16")

    assert bit_configs[0] == {
        "load_in_4bit": True,
        "bnb_4bit_compute_dtype": "float16",
        "bnb_4bit_use_double_quant": True,
        "bnb_4bit_quant_type": "nf4",
    }
    assert captured[0]["quantization_config"].kwargs == bit_configs[0]
    assert captured[1]["load_in_8bit"] is True
    assert captured[2]["torch_dtype"] == "float16"
    assert all(item["model"].eval_called for item in captured)
    assert tokenizer_calls == [
        ("minicpm-model", True),
        ("minicpm-model", True),
        ("minicpm-model", True),
    ]
    assert any("MiniCPM-V" in message for message in backend.logger.info_messages)


def test_gemini_and_claude_api_failure_paths(monkeypatch, tmp_path) -> None:
    from PIL import Image
    from yolov8.vlm import vlm_manager as module

    config_module = ModuleType("yolov8.utils.config")
    config_module.ConfigManager = lambda: SimpleNamespace(
        get=lambda key, default=None: {"api_timeout": 0.5} if key == "vlm" else default
    )
    monkeypatch.setitem(sys.modules, "yolov8.utils.config", config_module)

    image_path = tmp_path / "frame.png"
    Image.new("RGB", (2, 2), color=(255, 0, 0)).save(image_path)

    fake_google = ModuleType("google")
    fake_genai = ModuleType("google.generativeai")
    fake_genai.configure = lambda api_key: None

    class FailingGeminiModel:
        def __init__(self, model_name: str) -> None:
            self.model_name = model_name

        def generate_content(self, *_args, **_kwargs):
            raise RuntimeError("gemini offline")

    fake_genai.GenerativeModel = FailingGeminiModel
    fake_google.generativeai = fake_genai
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.generativeai", fake_genai)

    api = object.__new__(module.APIBackend)
    api.api_type = "gemini"
    api.api_key = "gemini-key"
    api.logger = TestLogger()

    gemini_result = module.APIBackend.analyze_image(api, str(image_path), "inspect")
    assert gemini_result.startswith("API ")
    assert any("Gemini API" in message for message in api.logger.error_messages)

    claude_module = ModuleType("yolov8.vlm.claude_backend")

    class FailingClaudeBackend:
        def __init__(self, api_key=None, logger=None) -> None:
            self.api_key = api_key
            self.logger = logger

        def analyze_image(self, image_path: str, prompt: str) -> str:
            raise RuntimeError("claude offline")

    claude_module.ClaudeBackend = FailingClaudeBackend
    monkeypatch.setitem(sys.modules, "yolov8.vlm.claude_backend", claude_module)

    api.api_type = "claude"
    api.logger = TestLogger()
    claude_result = module.APIBackend.analyze_image(api, str(image_path), "inspect")
    assert claude_result.startswith("API ")
    assert any("Claude API" in message for message in api.logger.error_messages)


def test_minicpm_analyze_image_generate_report_and_optimized_queue(monkeypatch, tmp_path) -> None:
    from PIL import Image
    from yolov8.vlm import vlm_manager as module

    image_path = tmp_path / "frame.png"
    Image.new("RGB", (3, 3), color=(0, 255, 0)).save(image_path)

    class ChatModel:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        def chat(self, **kwargs) -> str:
            self.calls.append(kwargs)
            return f"chat:{kwargs['msgs'][0]['content']}"

    minicpm = object.__new__(module.MiniCPMBackend)
    minicpm.model = ChatModel()
    minicpm.tokenizer = "tokenizer"
    minicpm.logger = TestLogger()

    result = module.MiniCPMBackend.analyze_image(minicpm, str(image_path), "inspect")
    assert result == "chat:inspect"
    assert minicpm.model.calls[0]["tokenizer"] == "tokenizer"

    prompts: list[tuple[str, str]] = []
    minicpm.analyze_image = lambda path, prompt: prompts.append((path, prompt)) or f"report:{Path(path).name}"
    report = module.MiniCPMBackend.generate_report(
        minicpm,
        [str(image_path)],
        {
            "detected_objects": ["person"],
            "confidence": [0.9],
            "timestamp": "2026-05-27 12:00:00",
        },
    )
    assert "report:frame.png" in report
    assert "person" in prompts[0][1]
    assert "0.9" in prompts[0][1]

    class BatchBackend:
        def __init__(self, fail: bool = False) -> None:
            self.fail = fail
            self.calls: list[tuple[list[str], list[str]]] = []

        def analyze_batch(self, images, prompts):
            self.calls.append((images, prompts))
            if self.fail:
                raise RuntimeError("batch failed")
            return [
                f"{image}:{prompt}"
                for image, prompt in zip(images, prompts, strict=True)
            ]

    state = {"backend": BatchBackend()}

    def fake_vlm_init(self, *args, **kwargs) -> None:
        self.config = {"batch_timeout": 0.01, "max_batch_size": 2}
        self.backend = state["backend"]
        self.logger = TestLogger()

    monkeypatch.setattr(module.VLMManager, "__init__", fake_vlm_init)
    manager = module.OptimizedVLMManager()
    try:
        future_a = manager.analyze_async("a.jpg", "pa")
        future_b = manager.analyze_async("b.jpg", "pb")
        assert future_a.result(timeout=2) == "a.jpg:pa"
        assert future_b.result(timeout=2) == "b.jpg:pb"
        assert state["backend"].calls == [(["a.jpg", "b.jpg"], ["pa", "pb"])]
    finally:
        manager._stop_event.set()
        manager._worker_thread.join(timeout=2)

    state["backend"] = BatchBackend(fail=True)
    failing_manager = module.OptimizedVLMManager()
    try:
        future = failing_manager.analyze_async("bad.jpg", "pb")
        with pytest.raises(RuntimeError, match="batch failed"):
            future.result(timeout=2)
    finally:
        failing_manager._stop_event.set()
        failing_manager._worker_thread.join(timeout=2)


def test_minicpm_batch_success_scalar_and_fallback_paths(monkeypatch, tmp_path) -> None:
    from PIL import Image
    from yolov8.vlm import vlm_manager as module

    image_a = tmp_path / "a.png"
    image_b = tmp_path / "b.png"
    Image.new("RGB", (2, 2), color=(1, 2, 3)).save(image_a)
    Image.new("RGB", (2, 2), color=(4, 5, 6)).save(image_b)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=lambda: nullcontext()))

    class BatchChatModel:
        def __init__(self, response) -> None:
            self.response = response
            self.calls: list[dict[str, object]] = []

        def chat(self, **kwargs):
            self.calls.append(kwargs)
            return self.response

    backend = object.__new__(module.MiniCPMBackend)
    backend.model = BatchChatModel(["ra", "rb"])
    backend.tokenizer = "tokenizer"
    backend.logger = TestLogger()

    assert module.MiniCPMBackend.analyze_batch(backend, [str(image_a), str(image_b)], ["pa", "pb"]) == ["ra", "rb"]
    assert backend.model.calls[0]["batch_size"] == 2
    assert backend.model.calls[0]["tokenizer"] == "tokenizer"

    backend.model = BatchChatModel("single-response")
    assert module.MiniCPMBackend._inference_batch(backend, [str(image_a)], ["pa"]) == ["single-response"]

    class NoChatModel:
        pass

    backend.model = NoChatModel()
    fallback_calls: list[tuple[str, str]] = []
    backend.analyze_image = lambda image_path, prompt: fallback_calls.append((image_path, prompt)) or f"{Path(image_path).name}:{prompt}"
    assert module.MiniCPMBackend._inference_batch(backend, [str(image_a), str(image_b)], ["pa", "pb"]) == [
        "a.png:pa",
        "b.png:pb",
    ]
    assert fallback_calls == [(str(image_a), "pa"), (str(image_b), "pb")]

    backend.model = None

    def load_model() -> None:
        backend.model = BatchChatModel(["loaded"])

    backend.load_model = load_model
    assert module.MiniCPMBackend._inference_batch(backend, [str(image_a)], ["loaded-prompt"]) == ["loaded"]


def test_vlm_structured_failure_mock_and_api_basics(monkeypatch) -> None:
    from yolov8.vlm import vlm_manager as module

    monkeypatch.setattr(
        module.VLMSchemaManager,
        "get_json_instruction",
        staticmethod(lambda _model_class: "return json"),
    )

    class ErrorBackend:
        def analyze_image(self, _image_path: str, _prompt: str) -> str:
            return "Error: unavailable"

    manager = object.__new__(module.VLMManager)
    manager.backend = ErrorBackend()
    manager.logger = TestLogger()
    manager._get_backend_instance = lambda _backend_type: None

    assert manager.analyze_structured("frame.jpg", "inspect", object) is None
    assert manager.logger.error_messages

    class PlainBackend:
        def analyze_image(self, _image_path: str, _prompt: str) -> str:
            return "plain text"

    monkeypatch.setattr(
        module.VLMSchemaManager,
        "parse_response",
        staticmethod(lambda _model_class, _raw_response: None),
    )
    manager.backend = PlainBackend()
    manager.logger = TestLogger()

    assert manager.analyze_structured("frame.jpg", "inspect", object) is None
    assert any("Schema" in message for message in manager.logger.warning_messages)

    mock_backend = object.__new__(module.MockBackend)
    assert module.MockBackend.load_model(mock_backend) == "mock"
    assert mock_backend.model == "mock"
    assert mock_backend._warmup_complete is True
    assert "[Mock]" in module.MockBackend.analyze_image(mock_backend, "frame.jpg", "prompt")
    assert "[Mock]" in module.MockBackend.generate_report(mock_backend, ["a.jpg", "b.jpg"], {})

    api = object.__new__(module.APIBackend)
    api.logger = TestLogger()
    api.api_type = "openai"
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    assert module.APIBackend._get_api_key(api) == "openai-key"
    api.api_type = "gemini"
    monkeypatch.setenv("GOOGLE_API_KEY", "gemini-key")
    assert module.APIBackend._get_api_key(api) == "gemini-key"
    api.api_type = "claude"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "claude-key")
    assert module.APIBackend._get_api_key(api) == "claude-key"
    api.api_type = "unknown"
    assert module.APIBackend._get_api_key(api) is None
    module.APIBackend.load_model(api)
    assert any("unknown" in message for message in api.logger.info_messages)


def test_experimental_event_kernels_publish_state_and_metrics(monkeypatch) -> None:
    from yolov8.core.experimental import (
        agent_coordinator,
        edge_federated_kernel,
        fusion_ops_kernel,
        hpo_coordinator,
        intervention_engine,
        policy_optimizer,
    )

    fake_bus = FakeEventBus()
    for module in (
        agent_coordinator,
        edge_federated_kernel,
        fusion_ops_kernel,
        hpo_coordinator,
        intervention_engine,
        policy_optimizer,
    ):
        monkeypatch.setattr(module, "event_bus", fake_bus)

    coordinator = agent_coordinator.AgentCoordinator(cluster_id="line-a")
    coordinator.broadcast_state("cam-a", {"target": "person"})
    coordinator.broadcast_state("cam-b", {"target": "forklift"})
    assert set(coordinator.agent_states) == {"cam-a", "cam-b"}
    assert all("timestamp" in state for state in coordinator.agent_states.values())
    assert any(event[0] == "AGENT_STATE_SYNC" for event in fake_bus.events)

    federated = edge_federated_kernel.EdgeFederatedKernel()
    federated.aggregate_local_knowledge({"rule_a": 0.1})
    monkeypatch.setattr(edge_federated_kernel.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(edge_federated_kernel.time, "time", lambda: 1001.0)
    federated.sync_global_consensus()
    metrics = federated.get_evolution_metrics()
    assert federated.local_gradients == {"rule_a": 0.1}
    assert federated.global_model_version == "v100.0.1"
    assert metrics["collective_accuracy"] == 0.985

    hpo = hpo_coordinator.HPOCoordinator()
    hpo.distribute_search(["node-a", "node-b"], [{"lr": 0.01}])
    hpo.on_node_result("node-a", 0.91, {"lr": 0.01})
    hpo.stop_search()
    assert hpo.running_tasks["node-a"]["score"] == 0.91
    assert hpo.is_searching is False

    intervention = intervention_engine.CausalInterventionEngine()
    intervention.process_causal_discovery(["LOW_LIGHT", "unknown"])
    audit = intervention.get_intervention_audit()
    assert len(audit) == 1
    assert audit[0]["action"] == "adjust_exposure"
    assert audit[0]["timestamp"] == 123.45

    fusion = fusion_ops_kernel.FusionOpsKernel()
    fusion.optimize_graph([{"type": "conv"}, {"type": "bn"}, {"type": "relu"}, {"type": "conv"}])
    fusion.apply_mixed_precision({"layer-a": 0.9, "layer-b": 0.2})
    assert fusion.fused_ops_count == 1
    assert fusion.quantization_strategy == {
        "layer-a": "FP8_HIGH_PRECISION",
        "layer-b": "INT8_EXTREME_COMPRESSION",
    }
    assert fusion.get_efficiency_metrics()["active_quant_layers"] == 2

    optimizer = policy_optimizer.PolicyOptimizer()
    reward = optimizer.calculate_reward({"map50": 0.8, "fps": 30.0, "watt": 10.0})
    optimizer.reward_history = [1.0] * 90 + [2.0] * 10 + [1.0] * 10
    optimizer.evolve_policy()
    assert reward == pytest.approx(0.65)
    assert optimizer.current_policy_weights["power_save_priority"] == pytest.approx(0.01)
    assert any(event[0] == "POLICY_EVOLVE_SYNC" for event in fake_bus.events)


def test_bev_aligner_projects_registered_cameras_and_skips_unknown() -> None:
    from yolov8.core.experimental.multi_view_aligner import BEVAligner

    aligner = BEVAligner()
    matrix = np.array(
        [
            [2.0, 0.0, 10.0],
            [0.0, 3.0, 20.0],
            [0.0, 0.0, 1.0],
        ]
    )
    aligner.register_camera("cam-a", matrix)

    projected = aligner.project_to_global("cam-a", [5.0, 7.0])
    scene = aligner.update_global_scene(
        {
            "cam-a": [{"id": 1, "box": [0.0, 0.0, 10.0, 12.0], "class": "person"}],
            "missing": [{"id": 2, "box": [0.0, 0.0, 10.0, 12.0], "class": "forklift"}],
        }
    )

    assert projected.tolist() == [20.0, 41.0]
    assert scene == [{"global_id": "cam-a_1", "pos": [20.0, 56.0], "class": "person"}]


def test_deployment_validation_reports_missing_and_optional_dependencies(monkeypatch) -> None:
    from yolov8.deployment.validation_utils import validate_deployment_environment

    def safe_import_missing_torch(name, _pkg, _logger):
        if name == "torch":
            return None
        return SimpleNamespace(__version__="99.0.0")

    unified = ModuleType("yolov8.utils.unified_error_handler")
    unified.safe_import = safe_import_missing_torch
    monkeypatch.setitem(sys.modules, "yolov8.utils.unified_error_handler", unified)
    logger = TestLogger()

    with pytest.raises(RuntimeError, match="PyTorch"):
        validate_deployment_environment(logger)
    assert any("Missing" in message for message in logger.error_messages)

    def safe_import_optional_missing(name, _pkg, _logger):
        if name in {"tensorrt", "openvino"}:
            return None
        return SimpleNamespace(__version__="99.0.0")

    unified.safe_import = safe_import_optional_missing
    logger = TestLogger()
    validate_deployment_environment(logger)

    assert any("All necessary dependencies" in message for message in logger.info_messages)
    assert any("TensorRT" in message for message in logger.warning_messages)
    assert any("OpenVINO" in message for message in logger.warning_messages)


def test_deployment_validation_reports_required_and_optional_version_warnings(monkeypatch) -> None:
    from yolov8.deployment.validation_utils import validate_deployment_environment

    versions = {
        "torch": "1.12.0",
        "ultralytics": "7.9.0",
        "numpy": "1.20.0",
        "cv2": "4.4.0",
        "tensorrt": "7.0.0",
        "openvino": "2023.3.0",
    }

    unified = ModuleType("yolov8.utils.unified_error_handler")
    unified.safe_import = lambda name, _pkg, _logger: SimpleNamespace(__version__=versions[name])
    monkeypatch.setitem(sys.modules, "yolov8.utils.unified_error_handler", unified)
    logger = TestLogger()

    validate_deployment_environment(logger)

    warning_text = "\n".join(logger.warning_messages)
    assert "PyTorch version too low" in warning_text
    assert "Ultralytics YOLO version too low" in warning_text
    assert "NumPy version too low" in warning_text
    assert "OpenCV version too low" in warning_text
    assert "TensorRT version might be low" in warning_text
    assert "OpenVINO version might be low" in warning_text


def test_deployment_validation_reports_python_version_boundaries(monkeypatch) -> None:
    from yolov8.deployment import validation_utils as module

    unified = ModuleType("yolov8.utils.unified_error_handler")
    unified.safe_import = lambda _name, _pkg, _logger: SimpleNamespace(__version__="99.0.0")
    monkeypatch.setitem(sys.modules, "yolov8.utils.unified_error_handler", unified)

    logger = TestLogger()
    monkeypatch.setattr(module.sys, "version_info", (3, 7, 17))
    monkeypatch.setattr(module.sys, "version", "3.7.17-test")
    with pytest.raises(RuntimeError, match="Python version too low"):
        module.validate_deployment_environment(logger)
    assert any("Python version too low" in message for message in logger.error_messages)

    logger = TestLogger()
    monkeypatch.setattr(module.sys, "version_info", (3, 8, 18))
    monkeypatch.setattr(module.sys, "version", "3.8.18-test")
    module.validate_deployment_environment(logger)
    assert any("Python version 3.8.18-test is old" in message for message in logger.warning_messages)


def test_deployment_validation_uses_fallback_safe_import_when_helper_missing(monkeypatch) -> None:
    from yolov8.deployment import validation_utils as module

    monkeypatch.delitem(sys.modules, "yolov8.utils.unified_error_handler", raising=False)
    original_import = __import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "yolov8.utils.unified_error_handler":
            raise ImportError("helper missing")
        if name in {"torch", "ultralytics", "numpy", "cv2"}:
            return SimpleNamespace(__version__="99.0.0")
        if name in {"tensorrt", "openvino"}:
            raise ImportError(f"{name} missing")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", fake_import)
    logger = TestLogger()

    module.validate_deployment_environment(logger)

    assert any("All necessary dependencies" in message for message in logger.info_messages)
    assert any("TensorRT" in message for message in logger.warning_messages)
    assert any("OpenVINO" in message for message in logger.warning_messages)


def test_deployment_validation_optional_dependencies_without_version_are_probed(monkeypatch) -> None:
    from yolov8.deployment import validation_utils as module

    unified = ModuleType("yolov8.utils.unified_error_handler")

    def safe_import(name, _pkg, _logger):
        if name in {"tensorrt", "openvino"}:
            return SimpleNamespace()
        return SimpleNamespace(__version__="99.0.0")

    unified.safe_import = safe_import
    monkeypatch.setitem(sys.modules, "yolov8.utils.unified_error_handler", unified)
    monkeypatch.setitem(sys.modules, "tensorrt", SimpleNamespace(__version__="8.6.0"))
    monkeypatch.setitem(sys.modules, "openvino", SimpleNamespace(__version__="2024.1.0"))
    logger = TestLogger()

    module.validate_deployment_environment(logger)

    assert any("TensorRT Version: 8.6.0" in message for message in logger.info_messages)
    assert any("OpenVINO Version: 2024.1.0" in message for message in logger.info_messages)


def test_deployment_validation_logs_version_parse_and_optional_probe_failures(monkeypatch) -> None:
    from yolov8.deployment import validation_utils as module

    unified = ModuleType("yolov8.utils.unified_error_handler")

    def safe_import(name, _pkg, _logger):
        if name in {"tensorrt", "openvino"}:
            return SimpleNamespace(__version__="not-a-version")
        return SimpleNamespace(__version__="also-not-a-version")

    unified.safe_import = safe_import
    monkeypatch.setitem(sys.modules, "yolov8.utils.unified_error_handler", unified)
    logger = TestLogger()

    module.validate_deployment_environment(logger)

    debug_text = "\n".join(logger.debug_messages)
    assert "PyTorch version: also-not-a-version" in debug_text
    assert "TensorRT version: not-a-version" in debug_text

    def safe_import_no_version(name, _pkg, _logger):
        if name in {"tensorrt", "openvino"}:
            return SimpleNamespace()
        return SimpleNamespace(__version__="99.0.0")

    unified.safe_import = safe_import_no_version
    original_import = __import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name in {"tensorrt", "openvino"}:
            raise RuntimeError(f"{name} probe failed")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr("builtins.__import__", fake_import)
    logger = TestLogger()

    module.validate_deployment_environment(logger)

    debug_text = "\n".join(logger.debug_messages)
    assert "Failed to get TensorRT version" in debug_text
    assert "Failed to get OpenVINO version" in debug_text


def test_base_plugin_hooks_preserve_enable_disable_and_pass_throughs() -> None:
    from yolov8.api.base import DetectionHook, UIPlugin

    class ConcreteDetectionHook(DetectionHook):
        def on_load(self):
            return "loaded"

    class ConcreteUIPlugin(UIPlugin):
        def on_load(self):
            return "loaded"

    hook = ConcreteDetectionHook("detector", version="2.0.0")
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    results = {"boxes": [1]}

    assert hook.enabled is False
    assert hook.on_load() == "loaded"
    hook.on_enable()
    assert hook.enabled is True
    assert hook.pre_process(image) is image
    assert hook.post_process(results) is results
    hook.on_disable()
    assert hook.enabled is False

    ui = ConcreteUIPlugin("ui")
    assert ui.on_load() == "loaded"
    assert ui.on_ui_init(object()) is None


def test_dataset_version_manager_snapshot_list_and_rollback(tmp_path, monkeypatch) -> None:
    from yolov8.data.version_manager import DatasetVersionManager

    dataset = tmp_path / "dataset"
    repo = tmp_path / "snapshots"
    nested = dataset / "images"
    nested.mkdir(parents=True)
    original = nested / "a.txt"
    original.write_text("before", encoding="utf-8")
    monkeypatch.setattr(time, "strftime", lambda fmt: "20260527_120000" if "%H" in fmt else "2026-05-27 12:00:00")

    manager = DatasetVersionManager(
        str(dataset),
        str(repo),
        cfg={
            "data": {
                "versioning": {
                    "rollback_backup_dir": str(tmp_path / "rollback_backups"),
                    "keep_rollback_backup": True,
                }
            }
        },
    )
    snapshot = manager.create_snapshot(message="baseline")
    original.write_text("after", encoding="utf-8")
    rollback = manager.rollback_to(snapshot["version_id"])

    assert snapshot["version_id"] == "v_20260527_120000"
    assert snapshot["file_count"] == 1
    assert manager.list_snapshots()[0]["message"] == "baseline"
    assert rollback["success"] is True
    assert (dataset / "images" / "a.txt").read_text(encoding="utf-8") == "before"
    assert manager.rollback_to("missing")["error"]
    assert DatasetVersionManager(str(tmp_path / "missing"), str(repo)).create_snapshot()["error"]


def test_dataset_version_manager_keeps_same_second_snapshots(tmp_path, monkeypatch) -> None:
    from yolov8.data.version_manager import DatasetVersionManager

    dataset = tmp_path / "dataset"
    repo = tmp_path / "snapshots"
    dataset.mkdir()
    payload = dataset / "sample.txt"
    payload.write_text("first", encoding="utf-8")
    monkeypatch.setattr(time, "strftime", lambda fmt: "20260527_121500" if "%H" in fmt else "2026-05-27 12:15:00")

    manager = DatasetVersionManager(str(dataset), str(repo))
    first = manager.create_snapshot("first")
    payload.write_text("second", encoding="utf-8")
    second = manager.create_snapshot("second")

    snapshot_ids = [snapshot["version_id"] for snapshot in manager.list_snapshots()]
    assert second["version_id"] != first["version_id"]
    assert snapshot_ids == [second["version_id"], first["version_id"]]
    assert (repo / f"{first['version_id']}.zip").exists()
    assert (repo / f"{second['version_id']}.zip").exists()


def test_dataset_version_manager_ignores_invalid_metadata(tmp_path, caplog) -> None:
    from yolov8.data.version_manager import DatasetVersionManager

    repo = tmp_path / "snapshots"
    manager = DatasetVersionManager(str(tmp_path / "dataset"), str(repo))
    (repo / "v_valid.json").write_text('{"version_id": "v_valid", "message": "ok"}', encoding="utf-8")
    (repo / "v_valid.zip").write_bytes(b"snapshot")
    (repo / "missing-id.json").write_text('{"message": "invalid"}', encoding="utf-8")
    (repo / "corrupt.json").write_text("{", encoding="utf-8")

    snapshots = manager.list_snapshots()

    assert snapshots == [{"version_id": "v_valid", "message": "ok"}]
    assert "missing-id.json" in caplog.text
    assert "corrupt.json" in caplog.text


def test_dataset_version_manager_error_tolerance_paths(monkeypatch, tmp_path) -> None:
    from yolov8.data import version_manager as module

    dataset = tmp_path / "dataset"
    repo = tmp_path / "snapshots"
    dataset.mkdir()
    (dataset / "a.txt").write_text("payload", encoding="utf-8")
    monkeypatch.setattr(module.time, "strftime", lambda fmt: "20260527_130000" if "%H" in fmt else "2026-05-27 13:00:00")

    class FailingZip:
        def __init__(self, path, *_args, **_kwargs) -> None:
            self.path = Path(path)

        def __enter__(self):
            self.path.write_bytes(b"partial")
            return self

        def __exit__(self, *_args):
            return False

        def write(self, *_args, **_kwargs) -> None:
            raise RuntimeError("zip write failed")

    monkeypatch.setattr(module.zipfile, "ZipFile", FailingZip)
    manager = module.DatasetVersionManager(str(dataset), str(repo))
    failed = manager.create_snapshot("will fail")
    assert failed["error"]
    assert not (repo / "v_20260527_130000.zip").exists()

    (repo / "bad.json").write_text("{bad-json", encoding="utf-8")
    (repo / "v_2.json").write_text('{"version_id": "v_2"}', encoding="utf-8")
    (repo / "v_1.json").write_text('{"version_id": "v_1"}', encoding="utf-8")
    (repo / "v_2.zip").write_bytes(b"snapshot-2")
    (repo / "v_1.zip").write_bytes(b"snapshot-1")
    assert [item["version_id"] for item in manager.list_snapshots()] == ["v_2", "v_1"]

    (repo / "broken.zip").write_text("not a zip", encoding="utf-8")
    assert manager.rollback_to("broken")["error"]


def test_data_retention_run_now_deletes_expired_clips_and_cleans_db(tmp_path) -> None:
    from yolov8.core.data_retention_manager import DataRetentionManager

    clip_dir = tmp_path / "clips"
    clip_dir.mkdir()
    clip = clip_dir / "old.mp4"
    clip.write_bytes(b"clip")
    old_ts = time.time() - 10 * 86400
    os.utime(clip, (old_ts, old_ts))

    db_path = tmp_path / "audit.sqlite"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE alert_events (id INTEGER PRIMARY KEY, clip_path TEXT)")
    conn.execute("INSERT INTO alert_events (clip_path) VALUES (?)", (str(clip),))
    conn.commit()
    conn.close()

    cfg = DictConfig(
        {
            "nvr.clip_dir": str(clip_dir),
            "audit.db_path": str(db_path),
            "retention.max_days": 1,
            "retention.min_free_gb": 0.0,
            "retention.check_interval_h": 1.0,
        }
    )
    manager = DataRetentionManager(cfg)
    callbacks = []
    manager.register_done_callback(callbacks.append)
    stats = manager.run_now()
    storage = manager.get_storage_stats()

    assert stats.deleted_files == 1
    assert callbacks == [stats]
    assert not clip.exists()
    assert storage["deleted_files"] == 1
    conn = sqlite3.connect(db_path)
    try:
        row = conn.execute("SELECT clip_path FROM alert_events WHERE id = 1").fetchone()
    finally:
        conn.close()
    assert row == (None,)


def test_data_retention_thread_lifecycle_and_free_space_cleanup(monkeypatch, tmp_path) -> None:
    from yolov8.core import data_retention_manager as module

    clip_dir = tmp_path / "clips"
    clip_dir.mkdir()
    clips = []
    for index in range(3):
        clip = clip_dir / f"clip_{index}.mp4"
        clip.write_bytes(b"x" * (index + 1))
        ts = time.time() - (30 - index)
        os.utime(clip, (ts, ts))
        clips.append(clip)

    cfg = DictConfig(
        {
            "nvr.clip_dir": str(clip_dir),
            "nvr.staging_dirname": ".staging",
            "audit.db_path": str(tmp_path / "audit.sqlite"),
            "retention.max_days": 365,
            "retention.min_free_gb": 2.0,
            "retention.check_interval_h": 1.0,
        }
    )
    manager = module.DataRetentionManager(cfg)
    manager.start()
    assert manager._running is True
    assert manager._thread is not None
    manager.stop()
    assert manager._running is False

    calls = {"count": 0}

    def fake_disk_usage(_path):
        calls["count"] += 1
        free_gb = 0.5 if calls["count"] <= 2 else 3.0
        return SimpleNamespace(
            total=10 * module._BYTES_PER_GB,
            used=(10 - free_gb) * module._BYTES_PER_GB,
            free=free_gb * module._BYTES_PER_GB,
        )

    monkeypatch.setattr(module.shutil, "disk_usage", fake_disk_usage)
    stats = manager.run_now()

    assert stats.deleted_files == 1
    assert not clips[0].exists()
    assert clips[1].exists()
    assert manager.get_storage_stats()["deleted_files"] == 1


def test_data_retention_missing_config_and_callback_failure_are_isolated(monkeypatch, tmp_path) -> None:
    from yolov8.core import data_retention_manager as module

    logger = TestLogger()
    monkeypatch.setattr(module, "logger", logger)
    monkeypatch.setattr(module, "_default_config_value", lambda _keys: None)

    missing_cfg_manager = module.DataRetentionManager(DictConfig({}))
    stats = missing_cfg_manager.run_now()
    assert "Missing required retention config value" in stats.error_msg
    assert any("check failed" in message for message in logger.error_messages)

    clip_dir = tmp_path / "clips"
    cfg = DictConfig(
        {
            "nvr.clip_dir": str(clip_dir),
            "nvr.staging_dirname": ".staging",
            "audit.db_path": str(tmp_path / "audit.sqlite"),
            "retention.max_days": 365,
            "retention.min_free_gb": 0.0,
            "retention.check_interval_h": 1.0,
        }
    )
    manager = module.DataRetentionManager(cfg)
    callback_calls: list[str] = []

    def failing_callback(_stats) -> None:
        raise RuntimeError("callback boom")

    manager.register_done_callback(failing_callback)
    manager.register_done_callback(lambda _stats: callback_calls.append("ok"))
    stats = manager.run_now()

    assert stats.error_msg == ""
    assert callback_calls == ["ok"]
    assert any("callback failed" in message for message in logger.debug_messages)
    assert manager._safe_size(tmp_path / "missing.mp4") == 0
    assert manager._safe_unlink(tmp_path / "missing.mp4") == -1


def test_data_retention_defaults_instance_and_db_cleanup_failure(monkeypatch, tmp_path) -> None:
    from yolov8.core import data_retention_manager as module

    logger = TestLogger()
    monkeypatch.setattr(module, "logger", logger)

    env_config = ModuleType("yolov8.utils.common.env_config")

    class FakeConfigManager:
        _DEFAULT_CONFIG = {
            "gui": {
                "defaults": {
                    "audit_log": {
                        "clip_dir": str(tmp_path / "clips"),
                        "db_path": str(tmp_path / "audit.sqlite"),
                        "retention_max_days": 7,
                        "retention_min_free_gb": 1.5,
                        "retention_check_interval_h": 0.001,
                    }
                }
            }
        }

    env_config.ConfigManager = FakeConfigManager
    monkeypatch.setitem(sys.modules, "yolov8.utils.common.env_config", env_config)

    manager = module.DataRetentionManager(DictConfig({}))
    assert manager.clip_dir == tmp_path / "clips"
    assert manager.db_path == tmp_path / "audit.sqlite"
    assert manager.max_days == 7
    assert manager.min_free_gb == 1.5
    assert manager.check_interval_sec == 60.0
    assert module._get_mapping_path({"a": {"b": 1}}, "a.b") == 1
    assert module._get_mapping_path({"a": 1}, "a.b") is None

    module.DataRetentionManager._instance = None
    instance_a = module.DataRetentionManager.instance(DictConfig({"nvr.clip_dir": str(tmp_path / "a")}))
    instance_b = module.DataRetentionManager.instance(DictConfig({"nvr.clip_dir": str(tmp_path / "b")}))
    assert instance_a is instance_b
    assert instance_b._cfg.get("nvr.clip_dir") == str(tmp_path / "b")

    def raise_connect(*_args, **_kwargs):
        raise sqlite3.Error("db unavailable")

    monkeypatch.setattr(module.sqlite3, "connect", raise_connect)
    assert manager._clean_db_orphans({"old.mp4"}) == 0
    assert any("failed to clean audit DB" in message for message in logger.warning_messages)
