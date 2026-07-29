from __future__ import annotations

import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import yaml

import yolov8.utils.common.performance_utils as performance_module
from yolov8.utils.common.performance_optimizer import batch_process
from yolov8.utils.common.performance_utils import (
    BatchProcessor,
    MemoryManager,
    ParallelProcessor,
    ProgressiveLoader,
)
from yolov8.utils.common.performance_utils_config import PerformanceUtilitySettings
from yolov8.utils.performance_utils import (
    BatchProcessor as CompatibilityBatchProcessor,
)
from yolov8.utils.performance_utils import (
    MemoryManager as CompatibilityMemoryManager,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)
BASE_CONFIG = {
    "performance_utils": {
        "parallel_workers": 2,
        "batch_size": 3,
        "batch_workers": 2,
        "clear_cache_every": 2,
        "progressive_cache_size": 2,
    }
}


def _config(**overrides):
    section = dict(BASE_CONFIG["performance_utils"])
    section.update(overrides)
    return {"performance_utils": section}


class _KeywordGetter:
    def __init__(self, values):
        self.values = values

    def get(self, key, *, default):
        return self.values.get(key, default)


class _PositionalGetter:
    def __init__(self, values):
        self.values = values

    def get(self, key, default):
        return self.values.get(key, default)


class _FakePool:
    instances = []

    def __init__(self, *, processes):
        self.processes = processes
        self.calls = []
        self.entered = False
        self.exited = False
        type(self).instances.append(self)

    def __enter__(self):
        self.entered = True
        return self

    def __exit__(self, *_args):
        self.exited = True

    def map(self, operation, values, chunksize=None):
        self.calls.append((tuple(values), chunksize))
        return [operation(value) for value in values]


class _FailingPool(_FakePool):
    def map(self, operation, values, chunksize=None):
        raise RuntimeError("pool failed")


class _Cuda:
    def __init__(
        self,
        *,
        available=False,
        allocated=0,
        reserved=0,
        failure: str | None = None,
    ):
        self.available = available
        self.allocated = allocated
        self.reserved = reserved
        self.failure = failure
        self.empty_calls = 0

    def is_available(self):
        if self.failure == "available":
            raise RuntimeError("availability failed")
        return self.available

    def empty_cache(self):
        self.empty_calls += 1
        if self.failure == "empty":
            raise RuntimeError("empty failed")

    def memory_allocated(self):
        if self.failure == "allocated":
            raise RuntimeError("allocated failed")
        return self.allocated

    def memory_reserved(self):
        return self.reserved


class _Torch:
    def __init__(self, cuda):
        self.cuda = cuda


class _MemoryInfo:
    def __init__(self, rss, vms):
        self.rss = rss
        self.vms = vms


class _Process:
    def __init__(self, info):
        self.info = info

    def memory_info(self):
        return self.info


class _MemoryRecorder:
    def __init__(self):
        self.clear_calls = 0
        self.log_prefixes = []

    def clear_cache(self):
        self.clear_calls += 1

    def log_memory_usage(self, prefix=""):
        self.log_prefixes.append(prefix)
        return {"rss_mb": 1.0, "vms_mb": 2.0}


class _FakeExecutor:
    instances = []

    def __init__(self, *, max_workers):
        self.max_workers = max_workers
        self.shutdown_args = []
        type(self).instances.append(self)

    def map(self, operation, values):
        return map(operation, values)

    def shutdown(self, *, wait, cancel_futures):
        self.shutdown_args.append((wait, cancel_futures))


def test_configuration_is_synchronized_and_defaults_load() -> None:
    sections = [
        yaml.safe_load((PROJECT_ROOT / relative).read_text(encoding="utf-8"))[
            "performance_utils"
        ]
        for relative in CONFIG_FILES
    ]
    assert all(section == sections[0] for section in sections[1:])
    settings = PerformanceUtilitySettings.from_config()
    assert settings.parallel_workers == 0
    assert settings.batch_size == 32
    assert settings.batch_workers == 4
    assert settings.clear_cache_every == 10
    assert settings.progressive_cache_size == 100


def test_configuration_supports_flat_and_getter_sources() -> None:
    flat = {
        f"performance_utils.{name}": value
        for name, value in BASE_CONFIG["performance_utils"].items()
    }
    expected = PerformanceUtilitySettings.from_config(flat)
    assert expected == PerformanceUtilitySettings.from_config(_KeywordGetter(flat))
    assert expected == PerformanceUtilitySettings.from_config(_PositionalGetter(flat))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"parallel_workers": True}, "integer"),
        ({"parallel_workers": -1}, "non-negative"),
        ({"batch_size": 1.5}, "integer"),
        ({"batch_size": 0}, "positive"),
        ({"batch_workers": -1}, "positive"),
        ({"clear_cache_every": 0}, "positive"),
        ({"progressive_cache_size": 0}, "positive"),
    ],
)
def test_configuration_rejects_invalid_values(overrides, message) -> None:
    with pytest.raises(ValueError, match=message):
        PerformanceUtilitySettings.from_config(_config(**overrides))


def test_configuration_rejects_missing_and_invalid_sources() -> None:
    with pytest.raises(ValueError, match="Missing performance utility config"):
        PerformanceUtilitySettings.from_config({})
    with pytest.raises(TypeError, match=r"provide get\(\)"):
        PerformanceUtilitySettings.from_config(object())


def test_parallel_processor_preserves_order_chunks_and_bounds_workers() -> None:
    _FakePool.instances.clear()
    processor = ParallelProcessor(
        num_workers=8,
        config=BASE_CONFIG,
        pool_factory=_FakePool,
    )
    assert processor.process_batch([3, 1, 2], lambda value: value * 2) == [6, 2, 4]
    first = _FakePool.instances[-1]
    assert first.processes == 3
    assert first.calls == [((3, 1, 2), None)]
    assert first.entered and first.exited

    assert processor.process_batch((1, 2), abs, chunk_size=1) == [1, 2]
    assert _FakePool.instances[-1].calls == [((1, 2), 1)]


def test_parallel_processor_uses_configured_auto_workers(monkeypatch) -> None:
    monkeypatch.setattr(performance_module, "cpu_count", lambda: 6)
    processor = ParallelProcessor(
        config=_config(parallel_workers=0),
        pool_factory=_FakePool,
    )
    assert processor.num_workers == 6
    configured = ParallelProcessor(config=BASE_CONFIG, pool_factory=_FakePool)
    assert configured.num_workers == 2


def test_parallel_processor_empty_images_and_validation_paths() -> None:
    _FakePool.instances.clear()
    processor = ParallelProcessor(
        num_workers=2,
        config=BASE_CONFIG,
        pool_factory=_FakePool,
    )
    assert processor.process_batch([], abs) == []
    assert _FakePool.instances == []
    assert processor.process_images(
        ["a.jpg", "b.jpg"],
        lambda path, prefix: f"{prefix}{path}",
        prefix="loaded:",
    ) == ["loaded:a.jpg", "loaded:b.jpg"]
    with pytest.raises(TypeError, match="items"):
        processor.process_batch("abc", abs)
    with pytest.raises(TypeError, match="callable"):
        processor.process_batch([1], None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="positive integer"):
        processor.process_batch([1], abs, chunk_size=True)
    with pytest.raises(ValueError, match="positive integer"):
        processor.process_batch([1], abs, chunk_size=0)
    with pytest.raises(TypeError, match="callable"):
        processor.process_images([], None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="positive integer"):
        ParallelProcessor(num_workers=True, config=BASE_CONFIG)
    with pytest.raises(ValueError, match="positive integer"):
        ParallelProcessor(num_workers=0, config=BASE_CONFIG)


def test_parallel_processor_propagates_pool_errors() -> None:
    processor = ParallelProcessor(
        num_workers=1,
        config=BASE_CONFIG,
        pool_factory=_FailingPool,
    )
    with pytest.raises(RuntimeError, match="pool failed"):
        processor.process_batch([1], abs)
    assert _FailingPool.instances[-1].exited


def test_parallel_processor_runs_real_windows_process_pool() -> None:
    processor = ParallelProcessor(num_workers=2, config=BASE_CONFIG)
    assert processor.process_batch([-3, -1, 2, -4], abs, chunk_size=1) == [3, 1, 2, 4]


def test_memory_manager_reads_real_process_memory_without_cuda() -> None:
    manager = MemoryManager(torch_module=_Torch(_Cuda(available=False)))
    usage = manager.get_memory_usage()
    assert usage["rss_mb"] > 0
    assert usage["vms_mb"] > 0
    assert "gpu_allocated_mb" not in usage
    assert manager.log_memory_usage() == usage


def test_memory_manager_reports_cpu_and_cuda_memory() -> None:
    mib = 1024 * 1024
    cuda = _Cuda(available=True, allocated=3 * mib, reserved=5 * mib)
    manager = MemoryManager(
        process_factory=lambda: _Process(_MemoryInfo(10 * mib, 20 * mib)),
        torch_module=_Torch(cuda),
    )
    assert manager.get_memory_usage() == {
        "rss_mb": 10.0,
        "vms_mb": 20.0,
        "gpu_allocated_mb": 3.0,
        "gpu_reserved_mb": 5.0,
    }
    assert manager.log_memory_usage("测试 ") == manager.get_memory_usage()
    with pytest.raises(TypeError, match="prefix"):
        manager.log_memory_usage(1)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "value",
    [True, "bad", -1, float("nan"), float("inf")],
)
def test_memory_manager_rejects_invalid_memory_values(value) -> None:
    manager = MemoryManager(
        process_factory=lambda: _Process(_MemoryInfo(value, 1)),
        torch_module=None,
    )
    with pytest.raises(ValueError, match="rss memory"):
        manager.get_memory_usage()


def test_memory_manager_isolates_cuda_inspection_and_clear_failures(
    monkeypatch,
) -> None:
    mib = 1024 * 1024
    manager = MemoryManager(
        process_factory=lambda: _Process(_MemoryInfo(mib, mib)),
        torch_module=_Torch(_Cuda(available=True, failure="allocated")),
    )
    assert manager.get_memory_usage() == {"rss_mb": 1.0, "vms_mb": 1.0}

    monkeypatch.setattr(performance_module.gc, "collect", lambda: 7)
    cuda = _Cuda(available=True)
    assert MemoryManager.clear_cache(torch_module=_Torch(cuda)) == 7
    assert cuda.empty_calls == 1
    failing_cuda = _Cuda(available=True, failure="empty")
    assert MemoryManager.clear_cache(torch_module=_Torch(failing_cuda)) == 7
    unavailable = _Cuda(available=False)
    assert MemoryManager.clear_cache(torch_module=_Torch(unavailable)) == 7
    assert unavailable.empty_calls == 0
    assert MemoryManager.clear_cache(torch_module=None) == 7


def test_memory_manager_optimize_reports_released_and_non_negative(monkeypatch) -> None:
    mib = 1024 * 1024
    snapshots = iter(
        [
            _MemoryInfo(10 * mib, 20 * mib),
            _MemoryInfo(7 * mib, 20 * mib),
        ]
    )
    manager = MemoryManager(
        process_factory=lambda: _Process(next(snapshots)),
        torch_module=None,
    )
    monkeypatch.setattr(
        MemoryManager,
        "clear_cache",
        staticmethod(lambda **_kwargs: 4),
    )
    result = manager.optimize_memory()
    assert result["released_rss_mb"] == 3.0
    assert result["collected_objects"] == 4

    growing = iter(
        [
            _MemoryInfo(7 * mib, 20 * mib),
            _MemoryInfo(8 * mib, 20 * mib),
        ]
    )
    manager._process_factory = lambda: _Process(next(growing))
    assert manager.optimize_memory()["released_rss_mb"] == 0.0


def test_batch_processor_serial_batches_and_periodic_cleanup() -> None:
    memory = _MemoryRecorder()
    processor = BatchProcessor(
        batch_size=2,
        num_workers=1,
        config=BASE_CONFIG,
        memory_manager=memory,
    )
    assert processor.process_in_batches([1, 2, 3, 4, 5], lambda value: value * 2) == [
        2,
        4,
        6,
        8,
        10,
    ]
    assert memory.clear_calls == 1
    assert memory.log_prefixes == ["批次 2 后 "]


def test_batch_processor_threaded_order_and_shutdown() -> None:
    _FakeExecutor.instances.clear()
    memory = _MemoryRecorder()
    processor = BatchProcessor(
        batch_size=3,
        num_workers=2,
        config=BASE_CONFIG,
        memory_manager=memory,
        executor_factory=_FakeExecutor,
    )
    assert processor.process_in_batches(
        (3, 1, 2, 4),
        lambda value: value + 1,
        clear_cache_every=1,
    ) == [4, 2, 3, 5]
    executor = _FakeExecutor.instances[-1]
    assert executor.max_workers == 2
    assert executor.shutdown_args == [(True, False)]
    assert memory.clear_calls == 2


def test_batch_processor_shuts_down_after_operation_failure() -> None:
    _FakeExecutor.instances.clear()
    processor = BatchProcessor(
        batch_size=2,
        num_workers=2,
        config=BASE_CONFIG,
        executor_factory=_FakeExecutor,
    )

    def fail(value):
        raise RuntimeError(f"failed {value}")

    with pytest.raises(RuntimeError, match="failed 1"):
        processor.process_in_batches([1, 2], fail)
    assert _FakeExecutor.instances[-1].shutdown_args == [(True, False)]


def test_batch_processor_empty_and_validation_paths() -> None:
    _FakeExecutor.instances.clear()
    processor = BatchProcessor(
        config=BASE_CONFIG,
        executor_factory=_FakeExecutor,
    )
    assert processor.batch_size == 3
    assert processor.num_workers == 2
    assert processor.process_in_batches([], abs) == []
    assert _FakeExecutor.instances == []
    with pytest.raises(TypeError, match="items"):
        processor.process_in_batches("bad", abs)
    with pytest.raises(TypeError, match="callable"):
        processor.process_in_batches([1], None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="positive integer"):
        processor.process_in_batches([1], abs, clear_cache_every=True)
    with pytest.raises(ValueError, match="positive integer"):
        processor.process_in_batches([1], abs, clear_cache_every=0)
    with pytest.raises(TypeError, match="positive integer"):
        BatchProcessor(batch_size=True, config=BASE_CONFIG)
    with pytest.raises(ValueError, match="positive integer"):
        BatchProcessor(batch_size=0, config=BASE_CONFIG)
    with pytest.raises(ValueError, match="positive integer"):
        BatchProcessor(num_workers=0, config=BASE_CONFIG)


def test_progressive_loader_is_lru_and_invalidates_on_source_change() -> None:
    loader = ProgressiveLoader(cache_size=2, config=BASE_CONFIG)
    calls = []

    def load(value):
        calls.append(value)
        return value * 10

    items = [1, 2, 3]
    assert loader.get_item(0, items, load) == 10
    assert loader.get_item(1, items, load) == 20
    assert loader.get_item(0, items, load) == 10
    assert loader.get_item(2, items, load) == 30
    assert list(loader.cache) == [0, 2]
    assert calls == [1, 2, 3]

    replacement = [9, 8, 7]
    assert loader.get_item(0, replacement, load) == 90
    assert list(loader.cache) == [0]
    assert calls[-1] == 9
    assert loader.clear_cache() == 1
    assert loader.clear_cache() == 0
    assert loader._items_ref is None


def test_progressive_loader_preload_and_validation_paths() -> None:
    loader = ProgressiveLoader(config=BASE_CONFIG)
    items = [1, 2, 3]
    loader.preload_range(1, 10, items, lambda value: value * 2)
    assert loader.cache == OrderedDict([(1, 4), (2, 6)])
    loader.preload_range(3, 3, items, abs)

    with pytest.raises(TypeError, match="index"):
        loader.get_item(True, items, abs)
    with pytest.raises(IndexError, match="outside"):
        loader.get_item(-1, items, abs)
    with pytest.raises(IndexError, match="outside"):
        loader.get_item(3, items, abs)
    with pytest.raises(TypeError, match="items"):
        loader.get_item(0, "bad", abs)
    with pytest.raises(TypeError, match="load_func"):
        loader.get_item(0, items, None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="start"):
        loader.preload_range(True, 1, items, abs)
    with pytest.raises(TypeError, match="end"):
        loader.preload_range(0, True, items, abs)
    with pytest.raises(ValueError, match="range"):
        loader.preload_range(-1, 1, items, abs)
    with pytest.raises(ValueError, match="range"):
        loader.preload_range(2, 1, items, abs)
    with pytest.raises(TypeError, match="items"):
        loader.preload_range(0, 1, "bad", abs)
    with pytest.raises(TypeError, match="load_func"):
        loader.preload_range(0, 1, items, None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="positive integer"):
        ProgressiveLoader(cache_size=True, config=BASE_CONFIG)
    with pytest.raises(ValueError, match="positive integer"):
        ProgressiveLoader(cache_size=0, config=BASE_CONFIG)


def test_progressive_loader_serializes_concurrent_same_key_loads() -> None:
    loader = ProgressiveLoader(cache_size=2, config=BASE_CONFIG)
    calls = 0
    calls_lock = threading.Lock()

    def load(value):
        nonlocal calls
        with calls_lock:
            calls += 1
        time.sleep(0.01)
        return value * 2

    items = [3]
    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(lambda _index: loader.get_item(0, items, load), range(8)))
    assert results == [6] * 8
    assert calls == 1


def test_compatibility_exports_and_neighbor_batch_import(monkeypatch) -> None:
    assert CompatibilityBatchProcessor is BatchProcessor
    assert CompatibilityMemoryManager is MemoryManager
    calls = []
    monkeypatch.setattr(
        MemoryManager,
        "clear_cache",
        staticmethod(lambda **_kwargs: calls.append("clear") or 0),
    )
    assert batch_process([1, 2, 3], lambda value: value + 1, batch_size=2, clear_cache_every=1) == [
        2,
        3,
        4,
    ]
    assert calls == ["clear", "clear"]
