import logging
import sys
import types

from yolov8.vlm.vlm_manager import VLMManager


class _Backend:
    def analyze_image(self, image_path: str, prompt: str) -> str:
        return f"analyzed:{image_path}:{prompt}"


class _ListHandler(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.records = []

    def emit(self, record):
        self.records.append(record)


def _manager(logger: logging.Logger) -> VLMManager:
    manager = object.__new__(VLMManager)
    manager.logger = logger
    manager.semantic_cache = {}
    manager.backend = _Backend()
    manager._get_image_hash = lambda _path: "image-hash"
    return manager


def _install_database(monkeypatch, query_exc=None, upsert_exc=None) -> None:
    module = types.ModuleType("yolov8.utils.database")

    class _DB:
        def query_semantic_cache(self, _key):
            if query_exc is not None:
                raise query_exc
            return None

        def upsert_semantic_cache(self, _key, _value):
            if upsert_exc is not None:
                raise upsert_exc

    module.db_manager = _DB()
    monkeypatch.setitem(sys.modules, "yolov8.utils.database", module)


def _logger(name: str):
    logger = logging.getLogger(name)
    logger.handlers.clear()
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    handler = _ListHandler()
    logger.addHandler(handler)
    return logger, handler


def test_vlm_cache_lookup_failure_is_logged(monkeypatch):
    logger, handler = _logger("tests.vlm.cache.lookup")
    _install_database(monkeypatch, query_exc=RuntimeError("lookup unavailable"))

    result = _manager(logger).analyze("sample.jpg", "describe")

    assert result == "analyzed:sample.jpg:describe"
    assert any("cache lookup skipped" in record.getMessage() and record.exc_info for record in handler.records)


def test_vlm_cache_persistence_failure_is_logged(monkeypatch):
    logger, handler = _logger("tests.vlm.cache.persist")
    _install_database(monkeypatch, upsert_exc=RuntimeError("persist unavailable"))

    result = _manager(logger).analyze("sample.jpg", "describe")

    assert result == "analyzed:sample.jpg:describe"
    assert any("cache persistence skipped" in record.getMessage() and record.exc_info for record in handler.records)
