from __future__ import annotations

import asyncio
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest


class TestLogger:
    def __init__(self) -> None:
        self.debug_messages: list[str] = []

    def debug(self, message, *args, **_kwargs) -> None:
        self.debug_messages.append(str(message) % args if args else str(message))


def test_async_vlm_batch_validates_prompts_and_isolates_cleanup_failure(monkeypatch) -> None:
    from yolov8.vlm import async_manager as module

    async def fake_analyze(image, prompt, **_kwargs):
        return f"{image}:{prompt}"

    resource_module = ModuleType("yolov8.utils.resource_context")

    class BrokenMemoryOrchestrator:
        @staticmethod
        def force_collect() -> None:
            raise RuntimeError("cleanup unavailable")

    resource_module.MemoryOrchestrator = BrokenMemoryOrchestrator
    monkeypatch.setitem(sys.modules, "yolov8.utils.resource_context", resource_module)
    logger = TestLogger()
    monkeypatch.setattr(module, "logger", logger)

    manager = object.__new__(module.AsyncVLMManager)
    manager.analyze_async = fake_analyze

    results = asyncio.run(manager.analyze_batch_async(["a.jpg", "b.jpg"], ["inspect", "audit"]))

    assert results == ["a.jpg:inspect", "b.jpg:audit"]
    assert any("cleanup skipped" in message for message in logger.debug_messages)
    with pytest.raises(ValueError, match="same length"):
        asyncio.run(manager.analyze_batch_async(["a.jpg", "b.jpg"], ["inspect"]))


def test_async_vlm_processor_and_concurrency_reject_invalid_inputs() -> None:
    from yolov8.vlm.async_manager import AsyncBatchProcessor, AsyncVLMManager

    manager = object.__new__(AsyncVLMManager)
    with pytest.raises(ValueError, match="greater than zero"):
        AsyncVLMManager.set_max_concurrent(manager, 0)

    calls: list[tuple[int, list[str], list[str]]] = []

    async def fake_batch(images, prompts):
        calls.append((len(images), list(images), list(prompts)))
        return [
            f"{image}:{prompt}"
            for image, prompt in zip(images, prompts, strict=True)
        ]

    manager.set_max_concurrent = lambda value: calls.append(("max", [str(value)], []))
    manager.analyze_batch_async = fake_batch
    processor = AsyncBatchProcessor(manager, batch_size=2, max_concurrent=3)

    results = asyncio.run(processor.process_large_batch(["a", "b", "c"], "prompt", show_progress=False))

    assert calls[0] == ("max", ["3"], [])
    assert results == ["a:prompt", "b:prompt", "c:prompt"]
    with pytest.raises(ValueError, match="same length"):
        asyncio.run(processor.process_large_batch(["a", "b"], ["only-one"], show_progress=False))


def test_health_readiness_degrades_when_no_model_slots_are_ready(monkeypatch) -> None:
    from yolov8.deployment.healthcheck import HealthInspector

    fake_torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    fake_psutil = SimpleNamespace(
        virtual_memory=lambda: SimpleNamespace(percent=20.0, available=8 * 1024**3)
    )
    model_service_module = ModuleType("yolov8.utils.model.model_service")

    class FakeModelService:
        @staticmethod
        def get_instance():
            return SimpleNamespace(
                status=lambda: {
                    "registered_slots": 2,
                    "slots": {
                        "a": {"state": "loading"},
                        "b": {"state": "failed"},
                    },
                }
            )

    model_service_module.ModelService = FakeModelService
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "psutil", fake_psutil)
    monkeypatch.setitem(sys.modules, "yolov8.utils.model.model_service", model_service_module)

    readiness = HealthInspector().readiness()

    assert readiness["status"] == "degraded"
    assert readiness["checks"]["gpu"]["ok"] is True
    assert readiness["checks"]["memory"]["ok"] is True
    assert readiness["checks"]["model_service"]["ready_slots"] == 0


def test_format_ingester_allocates_ids_after_non_contiguous_class_map(tmp_path) -> None:
    from yolov8.data.format_ingester import FormatIngester

    coco_path = tmp_path / "instances.json"
    out_dir = tmp_path / "labels"
    coco_path.write_text(
        json.dumps(
            {
                "categories": [
                    {"id": 10, "name": "person"},
                    {"id": 11, "name": "helmet"},
                ],
                "images": [{"id": 1, "file_name": "frame.jpg", "width": 100, "height": 100}],
                "annotations": [
                    {"image_id": 1, "category_id": 10, "bbox": [0, 0, 10, 10]},
                    {"image_id": 1, "category_id": 11, "bbox": [10, 10, 20, 20]},
                ],
            }
        ),
        encoding="utf-8",
    )

    ingester = FormatIngester(class_map={"reserved": 0, "existing": 2})
    result = ingester.convert_coco_to_yolo(str(coco_path), str(out_dir))
    rows = (out_dir / "frame.txt").read_text(encoding="utf-8").splitlines()

    assert result["success"] == 1
    assert result["classes_detected"] == {
        "reserved": 0,
        "existing": 2,
        "person": 1,
        "helmet": 3,
    }
    assert rows[0].startswith("1 ")
    assert rows[1].startswith("3 ")
