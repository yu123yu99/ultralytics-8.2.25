from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from yolov8.vlm.semantic_cache import SemanticCacheManager


class _Database:
    def __init__(self, values=None) -> None:
        self.values = dict(values or {})
        self.upserts: list[tuple[str, str]] = []

    def query_semantic_cache(self, key: str):
        return self.values.get(key)

    def upsert_semantic_cache(self, key: str, response: str) -> None:
        self.values[key] = response
        self.upserts.append((key, response))


def test_l2_fill_respects_capacity_limit() -> None:
    manager = SemanticCacheManager(_Database({"new": "value"}), max_entries=1)
    manager.memory_cache["old"] = "old-value"

    assert manager.query("new") == "value"

    assert list(manager.memory_cache) == ["new"]


def test_l1_hits_refresh_lru_order() -> None:
    manager = SemanticCacheManager(_Database(), max_entries=2)
    manager.upsert("first", "one")
    manager.upsert("second", "two")

    assert manager.query("first") == "one"
    manager.upsert("third", "three")

    assert list(manager.memory_cache) == ["first", "third"]


@pytest.mark.parametrize("max_entries", [0, -1, 1.5, True])
def test_invalid_capacity_is_rejected(max_entries) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        SemanticCacheManager(_Database(), max_entries=max_entries)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("", "value", "key"),
        (None, "value", "key"),
        ("key", "", "result"),
        ("key", None, "result"),
    ],
)
def test_invalid_entries_are_rejected(key, value, message) -> None:
    manager = SemanticCacheManager(_Database(), max_entries=2)

    with pytest.raises(ValueError, match=message):
        manager.upsert(key, value)


def test_concurrent_upserts_remain_bounded() -> None:
    workers = 16
    manager = SemanticCacheManager(_Database(), max_entries=10)
    barrier = threading.Barrier(workers)

    def upsert(index: int) -> None:
        barrier.wait(timeout=5)
        manager.upsert(f"key-{index}", f"value-{index}")

    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(executor.map(upsert, range(workers)))

    assert len(manager.memory_cache) == 10
    assert all(value.startswith("value-") for value in manager.memory_cache.values())
