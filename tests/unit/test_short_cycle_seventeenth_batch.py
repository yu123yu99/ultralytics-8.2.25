from __future__ import annotations

import sys
import types

import pytest


class _Logger:
    def __init__(self) -> None:
        self.debug_messages: list[str] = []
        self.error_messages: list[str] = []
        self.info_messages: list[str] = []
        self.warning_messages: list[str] = []

    def debug(self, message, *args, **_kwargs) -> None:
        self.debug_messages.append(
            str(message) % args if args else str(message)
        )

    def error(self, message, *args, **_kwargs) -> None:
        self.error_messages.append(
            str(message) % args if args else str(message)
        )

    def info(self, message, *args, **_kwargs) -> None:
        self.info_messages.append(
            str(message) % args if args else str(message)
        )

    def warning(self, message, *args, **_kwargs) -> None:
        self.warning_messages.append(
            str(message) % args if args else str(message)
        )


def _cache_key(image_hash: str, prompt: str) -> str:
    from yolov8.utils.common.hashing import hash_text

    return f"{image_hash}_{hash_text(prompt)}"


def _legacy_cache_key(image_hash: str, prompt: str) -> str:
    from yolov8.utils.common.hashing import hash_text

    return (
        f"{image_hash}_"
        f"{hash_text(prompt, algorithm='md5', used_for_security=False)}"
    )


def _install_database(monkeypatch, query_result=None, upserts=None) -> None:
    module = types.ModuleType("yolov8.utils.database")
    upserts = upserts if upserts is not None else []
    module.db_manager = types.SimpleNamespace(
        query_semantic_cache=lambda _key: query_result,
        upsert_semantic_cache=lambda key, value: upserts.append((key, value)),
    )
    monkeypatch.setitem(sys.modules, "yolov8.utils.database", module)


def _manager(module, backend, config: dict | None = None):
    manager = object.__new__(module.VLMManager)
    manager.backend = backend
    manager.config = config or {}
    manager.logger = _Logger()
    manager.semantic_cache = {}
    manager._get_image_hash = lambda _path: "image-hash"
    manager.shm_buffer = types.SimpleNamespace(buffer=None, lock=None)
    return manager


def test_vlm_manager_ignores_bad_cache_values_and_trims_l1(monkeypatch):
    from yolov8.vlm import vlm_manager as module

    class Backend:
        def __init__(self) -> None:
            self.calls = 0

        def analyze_image(self, image_path: str, prompt: str) -> str:
            self.calls += 1
            return f"fresh:{image_path}:{prompt}"

    upserts: list[tuple[str, str]] = []
    _install_database(
        monkeypatch,
        query_result={"bad": "cache"},
        upserts=upserts,
    )
    backend = Backend()
    manager = _manager(
        module,
        backend,
        config={"semantic_cache_max_entries": 1},
    )
    key = _cache_key("image-hash", "inspect")
    manager.semantic_cache = {"stale": "old", key: {"bad": "cache"}}

    result = manager.analyze("frame.jpg", "inspect")

    assert result == "fresh:frame.jpg:inspect"
    assert backend.calls == 1
    assert manager.semantic_cache == {key: result}
    assert upserts == [(key, result)]


def test_vlm_manager_uses_valid_l2_cache_without_backend_call(monkeypatch):
    from yolov8.vlm import vlm_manager as module

    class Backend:
        def analyze_image(self, _image_path: str, _prompt: str) -> str:
            raise AssertionError("backend should not be called")

    _install_database(monkeypatch, query_result=b" cached-from-db ")
    manager = _manager(module, Backend())

    result = manager.analyze("frame.jpg", "inspect")

    assert result == "[L2-DB-Cached] cached-from-db"
    assert manager.semantic_cache[_cache_key("image-hash", "inspect")] == (
        "cached-from-db"
    )


def test_vlm_manager_migrates_legacy_memory_cache_key(monkeypatch):
    from yolov8.vlm import vlm_manager as module

    class Backend:
        def analyze_image(self, _image_path: str, _prompt: str) -> str:
            raise AssertionError("backend should not be called")

    upserts = []
    _install_database(monkeypatch, upserts=upserts)
    manager = _manager(module, Backend())
    legacy_key = _legacy_cache_key("image-hash", "inspect")
    current_key = _cache_key("image-hash", "inspect")
    manager.semantic_cache[legacy_key] = "legacy-result"

    result = manager.analyze("frame.jpg", "inspect")

    assert result == "[L1-Memory-Cached] legacy-result"
    assert manager.semantic_cache[current_key] == "legacy-result"
    assert legacy_key not in manager.semantic_cache
    assert upserts == [(current_key, "legacy-result")]


def test_vlm_structured_parse_failure_falls_back_to_next_backend(monkeypatch):
    from yolov8.vlm import vlm_manager as module
    from yolov8.vlm.vlm_schema import AlertAnalysis

    class PlainBackend:
        def analyze_image(self, _image_path: str, _prompt: str) -> str:
            return "plain text that is not json"

    class DictBackend:
        def analyze_image(self, _image_path: str, _prompt: str) -> dict:
            return {
                "scene_description": "loading dock",
                "objects": [
                    {
                        "label": "worker",
                        "action": "standing",
                        "location": "center",
                    }
                ],
                "risk": {
                    "level": "medium",
                    "reason": "worker is near vehicle lane",
                    "threat_type": "proximity",
                },
                "suggestion": "ask the worker to step back",
            }

    monkeypatch.setattr(
        module.VLMSchemaManager,
        "get_json_instruction",
        staticmethod(lambda _model_class: "return json"),
    )
    manager = _manager(module, PlainBackend())
    manager._get_backend_instance = (
        lambda backend_type: (
            DictBackend() if backend_type == "gemini" else None
        )
    )

    result = manager.analyze_structured("frame.jpg", "inspect", AlertAnalysis)

    assert result.scene_description == "loading dock"
    assert result.objects[0].label == "worker"
    assert result.risk.level == "medium"
    assert any(
        "Schema" in message for message in manager.logger.warning_messages
    )
    assert any("Gemini" in message for message in manager.logger.info_messages)


def test_vlm_manager_rejects_empty_backend_analysis_and_report_results():
    from yolov8.vlm import vlm_manager as module

    class EmptyBackend:
        def analyze_image(self, _image_path: str, _prompt: str):
            return None

        def generate_report(self, _images, _context):
            return "   "

    manager = _manager(module, EmptyBackend())

    with pytest.raises(RuntimeError, match="VLM analysis"):
        manager.analyze("frame.jpg", "inspect")
    with pytest.raises(RuntimeError, match="VLM report"):
        manager.generate_report(["frame.jpg"], {"site": "line-a"})
