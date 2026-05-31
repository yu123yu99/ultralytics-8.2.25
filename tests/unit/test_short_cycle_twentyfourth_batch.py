from __future__ import annotations

import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace

import pytest


class DictConfig:
    def __init__(self, values: dict[str, object] | None = None) -> None:
        self.values = values or {}

    def get(self, key: str, default=None):
        return self.values.get(key, default)


class TestLogger:
    def __init__(self) -> None:
        self.debug_messages: list[str] = []
        self.error_messages: list[str] = []

    def debug(self, message, *args, **_kwargs) -> None:
        text = str(message) % args if args else str(message)
        self.debug_messages.append(text)

    def error(self, message, *args, **_kwargs) -> None:
        text = str(message) % args if args else str(message)
        self.error_messages.append(text)


def test_vlm_cache_trim_respects_limit_and_pop_failures() -> None:
    from yolov8.vlm.vlm_manager import VLMManager

    manager = object.__new__(VLMManager)
    manager.config = {"semantic_cache_max_entries": 2}
    manager.logger = TestLogger()
    manager.semantic_cache = {"a": "1", "b": "2", "c": "3"}

    manager._trim_semantic_cache()

    assert len(manager.semantic_cache) == 2
    assert "a" not in manager.semantic_cache

    class PopRaisesDict(dict):
        def pop(self, key, default=None):
            raise RuntimeError(f"locked:{key}")

    manager.semantic_cache = PopRaisesDict({"a": "1", "b": "2", "c": "3"})
    manager._trim_semantic_cache()

    assert len(manager.semantic_cache) == 3
    assert any(
        "locked:a" in message
        for message in manager.logger.debug_messages
    )


def test_vlm_analyze_degrades_database_cache_failures(monkeypatch) -> None:
    from yolov8.vlm.vlm_manager import VLMManager

    class DictBackend:
        def analyze_image(self, image_path: str, prompt: str):
            return {"answer": f"{image_path}:{prompt}"}

    db_module = ModuleType("yolov8.utils.database")
    db_module.db_manager = SimpleNamespace(
        query_semantic_cache=lambda _key: (_ for _ in ()).throw(
            RuntimeError("db down")
        ),
        upsert_semantic_cache=lambda _key, _value: (_ for _ in ()).throw(
            RuntimeError("readonly")
        ),
    )
    monkeypatch.setitem(sys.modules, "yolov8.utils.database", db_module)

    manager = object.__new__(VLMManager)
    manager.config = {"semantic_cache_max_entries": 5}
    manager.logger = TestLogger()
    manager.backend = DictBackend()
    manager.semantic_cache = {}
    manager.shm_buffer = SimpleNamespace(buffer=None, lock=nullcontext())
    manager._get_image_hash = lambda path: f"hash:{path}"

    result = manager.analyze("frame.jpg", "inspect")

    assert '"answer": "frame.jpg:inspect"' in result
    assert list(manager.semantic_cache.values()) == [result]
    assert any(
        "db down" in message
        for message in manager.logger.debug_messages
    )
    assert any(
        "readonly" in message
        for message in manager.logger.debug_messages
    )


def test_vlm_analyze_rejects_bad_inputs_and_empty_backend(monkeypatch) -> None:
    from yolov8.vlm.vlm_manager import VLMManager

    db_module = ModuleType("yolov8.utils.database")
    db_module.db_manager = SimpleNamespace(
        query_semantic_cache=lambda _key: None,
        upsert_semantic_cache=lambda _key, _value: None,
    )
    monkeypatch.setitem(sys.modules, "yolov8.utils.database", db_module)

    manager = object.__new__(VLMManager)
    manager.config = {}
    manager.logger = TestLogger()
    manager.backend = SimpleNamespace(analyze_image=lambda *_args: " ")
    manager.semantic_cache = {}
    manager.shm_buffer = SimpleNamespace(buffer=None, lock=nullcontext())
    manager._get_image_hash = lambda path: f"hash:{path}"

    with pytest.raises(ValueError, match="image_path"):
        manager.analyze("", "inspect")
    with pytest.raises(ValueError, match="prompt"):
        manager.analyze("frame.jpg", "")
    with pytest.raises(RuntimeError, match="empty result"):
        manager.analyze("frame.jpg", "inspect")


def test_dataset_fix_suggestions_tolerates_malformed_report() -> None:
    from yolov8.data.validators.dataset_validator import DatasetValidator

    validator = DatasetValidator(DictConfig())

    assert validator.fix_suggestions(None)[0].startswith("[WARN]")

    suggestions = validator.fix_suggestions(
        {
            "errors": [
                None,
                {"file": "labels/a.txt", "issue": "class_id=99 invalid"},
                {"file": "labels/b.txt"},
            ],
            "warnings": "not-a-list",
        }
    )

    assert any("class_id" in suggestion for suggestion in suggestions)
    assert all(isinstance(suggestion, str) for suggestion in suggestions)


def test_dataset_validator_records_worker_exceptions(
    monkeypatch,
    tmp_path,
) -> None:
    from yolov8.data.validators.dataset_validator import DatasetValidator

    root = tmp_path / "dataset"
    images = root / "images"
    labels = root / "labels"
    images.mkdir(parents=True)
    labels.mkdir()
    (images / "frame.jpg").write_bytes(b"x" * 1200)

    validator = DatasetValidator(
        DictConfig(
            {
                "data_pipeline.dataset_validation.check_empty_images": False,
                "data_pipeline.dataset_validation.max_workers": 1,
            }
        )
    )
    monkeypatch.setattr(
        validator,
        "_validate_single",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("worker boom")),
    )

    report = validator.validate(str(root), num_classes=1)

    assert report["total_images"] == 1
    assert any("worker boom" in item["issue"] for item in report["errors"])
