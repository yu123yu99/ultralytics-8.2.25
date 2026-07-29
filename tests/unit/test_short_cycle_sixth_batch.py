from __future__ import annotations

import hashlib
import json
import queue
import sys
from concurrent.futures import Future
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest


class DictConfig:
    def __init__(self, values: dict[str, object] | None = None) -> None:
        self.values = values or {}

    def get(self, key: str, default=None):
        return self.values.get(key, default)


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


def _install_empty_semantic_cache(monkeypatch) -> None:
    db_module = ModuleType("yolov8.utils.database")
    db_module.db_manager = SimpleNamespace(
        query_semantic_cache=lambda _key: None,
        upsert_semantic_cache=lambda _key, _value: None,
    )
    monkeypatch.setitem(sys.modules, "yolov8.utils.database", db_module)


def test_vlm_manager_mock_backend_and_content_hash_invalidate_cache(monkeypatch, tmp_path) -> None:
    from yolov8.vlm import vlm_manager as module

    _install_empty_semantic_cache(monkeypatch)
    monkeypatch.setattr(module, "VLMCloudRouter", lambda cfg: SimpleNamespace(cfg=cfg))

    class CountingBackend:
        def __init__(self) -> None:
            self.calls = 0

        def analyze_image(self, image_path: str, prompt: str) -> str:
            self.calls += 1
            return f"analysis:{Path(image_path).read_bytes().decode('utf-8')}:{prompt}:{self.calls}"

    image = tmp_path / "frame.jpg"
    image.write_bytes(b"aaaa")
    backend = CountingBackend()
    manager = object.__new__(module.VLMManager)
    manager.logger = TestLogger()
    manager.backend = backend
    manager.semantic_cache = {}
    manager.shm_buffer = SimpleNamespace(buffer=None, lock=nullcontext())

    first = manager.analyze(str(image), "inspect")
    image.write_bytes(b"bbbb")
    second = manager.analyze(str(image), "inspect")

    assert first == "analysis:aaaa:inspect:1"
    assert second == "analysis:bbbb:inspect:2"
    assert backend.calls == 2
    assert isinstance(manager._create_backend("mock", None, None), module.MockBackend)


def test_vlm_batch_length_validation_and_worker_response_mismatch() -> None:
    from yolov8.vlm.vlm_manager import OptimizedVLMManager, VLMBackend, VLMManager

    class Backend:
        @staticmethod
        def analyze_batch(_images, _prompts):
            return []

    class StopAfterOneLoop:
        def __init__(self) -> None:
            self.calls = 0

        def is_set(self) -> bool:
            self.calls += 1
            return self.calls > 1

    class ConcreteVLMBackend(VLMBackend):
        def load_model(self):
            return None

        def analyze_image(self, image_path: str, prompt: str) -> str:
            return f"{image_path}:{prompt}"

        def generate_report(self, images, context) -> str:
            return f"{len(images)}:{context}"

    base_backend = object.__new__(ConcreteVLMBackend)
    with pytest.raises(ValueError, match="same length"):
        VLMBackend.analyze_batch(base_backend, ["a.jpg"], [])

    manager = object.__new__(VLMManager)
    manager.backend = Backend()
    with pytest.raises(ValueError, match="same length"):
        VLMManager.analyze_batch(manager, ["a.jpg"], [])

    future: Future = Future()
    optimized = object.__new__(OptimizedVLMManager)
    optimized._stop_event = StopAfterOneLoop()
    optimized._request_queue = queue.Queue()
    optimized._batch_timeout = 0.001
    optimized._max_batch_size = 2
    optimized.backend = Backend()
    optimized.logger = TestLogger()
    optimized._request_queue.put({"image": "a.jpg", "prompt": "inspect", "future": future})

    OptimizedVLMManager._inference_worker(optimized)

    assert isinstance(future.exception(), RuntimeError)
    assert "responses for" in str(future.exception())


def test_shared_image_buffer_exposes_lock_for_vlm_shared_memory_path() -> None:
    from yolov8.utils.shared_buffer import SharedImageBuffer

    buffer = SharedImageBuffer("unit_test_buffer", (1, 1, 1))
    buffer.buffer = np.zeros((1, 1, 1), dtype=np.uint8)
    assert hasattr(buffer, "lock")

    buffer.write(np.ones((1, 1, 1), dtype=np.uint8))

    assert buffer.read()[0, 0, 0] == 1


def test_deployer_ignores_stale_export_metadata_when_artifact_is_missing(monkeypatch, tmp_path) -> None:
    from yolov8.deployment import deployer as module

    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"weights")
    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    export_dir = tmp_path / "runs" / "detect" / "export"
    export_dir.mkdir(parents=True)
    missing_artifact = tmp_path / "missing.onnx"
    meta_path = export_dir / f"{model_path.name}.{model_hash[:8]}.meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "formats": ["onnx"],
                "optimized_model": str(missing_artifact),
            }
        ),
        encoding="utf-8",
    )
    exported = export_dir / "fresh.onnx"
    export_calls: list[str] = []

    class FakeOptimizer:
        def __init__(self, *_args, **_kwargs) -> None:
            return None

        def export(self, format: str):
            export_calls.append(format)
            exported.write_bytes(b"onnx")
            return str(exported)

    monkeypatch.setattr(module, "ModelOptimizer", FakeOptimizer)
    logger = TestLogger()
    deployer = object.__new__(module.UnifiedEdgeDeployer)
    deployer.logger = logger
    deployer.config = DictConfig(
        {
            "paths.output": str(tmp_path / "runs"),
            "optimization.target_device": "cpu",
        }
    )
    deployer.config_manager = deployer.config
    deployer.onnx = True
    deployer.tensorrt = False
    deployer.quantization = "int8"

    result = deployer.optimize_model(str(model_path), run_benchmark=False)

    assert result == str(exported)
    assert export_calls == ["onnx"]
    assert any("missing artifact" in message for message in logger.warning_messages)


def test_dataset_versioning_detects_same_size_content_changes_and_id_collisions(monkeypatch, tmp_path) -> None:
    from yolov8.data import dataset_versioning as module

    class FixedNow:
        @staticmethod
        def strftime(_fmt: str) -> str:
            return "20260528_120000"

        @staticmethod
        def isoformat() -> str:
            return "2026-05-28T12:00:00"

    class FixedDateTime:
        @staticmethod
        def now() -> FixedNow:
            return FixedNow()

    monkeypatch.setattr(module, "datetime", FixedDateTime)
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    image = images / "frame.jpg"
    label = labels / "frame.txt"
    image.write_bytes(b"aaaa")
    label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    manager = module.DatasetVersionManager(
        datasets_dir=str(tmp_path),
        versions_dir=str(tmp_path / "versions"),
    )

    first = manager.create_version("baseline", images_dir=str(images), labels_dir=str(labels), create_snapshot=False)
    image.write_bytes(b"bbbb")
    second = manager.create_version("same-size-change", images_dir=str(images), labels_dir=str(labels), create_snapshot=False)

    assert first.dataset_hash != second.dataset_hash
    assert first.version_id == "v20260528_120000"
    assert second.version_id == "v20260528_120000_1"
    assert len(manager.list_versions()) == 2
