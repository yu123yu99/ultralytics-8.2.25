"""Validated utilities for parallel processing, memory inspection, and caching."""

from __future__ import annotations

import gc
import logging
import math
import threading
from collections import OrderedDict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import Any, Optional

import torch

from yolov8.utils.common.performance_utils_config import PerformanceUtilitySettings


logger = logging.getLogger(__name__)


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a positive integer")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _items(value: Any) -> Sequence[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError("items must be a non-string sequence")
    return value


def _callable(value: Any, name: str) -> Callable[..., Any]:
    if not callable(value):
        raise TypeError(f"{name} must be callable")
    return value


class ParallelProcessor:
    """Process independent items in a bounded multiprocessing pool."""

    def __init__(
        self,
        num_workers: Optional[int] = None,
        logger: Optional[logging.Logger] = None,
        *,
        config: Any = None,
        pool_factory: Optional[Callable[..., Any]] = None,
    ) -> None:
        settings = PerformanceUtilitySettings.from_config(config)
        if num_workers is None:
            configured_workers = settings.parallel_workers or cpu_count()
        else:
            configured_workers = num_workers
        self.num_workers = _positive_integer(configured_workers, "num_workers")
        self.logger = logger or logging.getLogger(__name__)
        self._pool_factory = pool_factory or Pool

    def process_batch(
        self,
        items: Sequence[Any],
        process_func: Callable[[Any], Any],
        chunk_size: Optional[int] = None,
    ) -> list[Any]:
        """Process a sequence while preserving input order."""

        values = _items(items)
        operation = _callable(process_func, "process_func")
        if chunk_size is not None:
            chunk_size = _positive_integer(chunk_size, "chunk_size")
        if not values:
            return []

        workers = min(self.num_workers, len(values))
        self.logger.info(
            "开始并行处理 %d 个项目，使用 %d 个进程",
            len(values),
            workers,
        )
        try:
            with self._pool_factory(processes=workers) as pool:
                if chunk_size is None:
                    results = pool.map(operation, values)
                else:
                    results = pool.map(operation, values, chunksize=chunk_size)
        except Exception:
            self.logger.exception("并行处理失败")
            raise
        self.logger.info("并行处理完成")
        return list(results)

    def process_images(
        self,
        image_paths: Sequence[str | Path],
        process_func: Callable[..., Any],
        **kwargs: Any,
    ) -> list[Any]:
        """Process image paths with shared keyword arguments."""

        operation = _callable(process_func, "process_func")
        return self.process_batch(image_paths, partial(operation, **kwargs))


class MemoryManager:
    """Inspect process memory and release Python/CUDA allocator caches."""

    _MIB = 1024 * 1024

    def __init__(
        self,
        logger: Optional[logging.Logger] = None,
        *,
        process_factory: Optional[Callable[[], Any]] = None,
        torch_module: Any = torch,
    ) -> None:
        self.logger = logger or logging.getLogger(__name__)
        self._process_factory = process_factory
        self._torch = torch_module

    @staticmethod
    def clear_cache(*, torch_module: Any = torch) -> int:
        """Run Python collection and release the CUDA allocator cache when available."""

        collected = gc.collect()
        try:
            cuda = getattr(torch_module, "cuda", None)
            if cuda is not None and cuda.is_available():
                cuda.empty_cache()
        except Exception as exc:
            logger.warning("Unable to clear CUDA cache: %s", exc)
        return collected

    def get_memory_usage(self) -> dict[str, float]:
        """Return current process and optional CUDA memory usage in MiB."""

        process_factory = self._process_factory
        if process_factory is None:
            import psutil

            process_factory = psutil.Process
        memory_info = process_factory().memory_info()
        usage = {
            "rss_mb": self._bytes_to_mib(memory_info.rss, "rss"),
            "vms_mb": self._bytes_to_mib(memory_info.vms, "vms"),
        }
        try:
            cuda = getattr(self._torch, "cuda", None)
            if cuda is not None and cuda.is_available():
                usage["gpu_allocated_mb"] = self._bytes_to_mib(
                    cuda.memory_allocated(),
                    "gpu_allocated",
                )
                usage["gpu_reserved_mb"] = self._bytes_to_mib(
                    cuda.memory_reserved(),
                    "gpu_reserved",
                )
        except Exception as exc:
            self.logger.warning("Unable to inspect CUDA memory: %s", exc)
        return usage

    def log_memory_usage(self, prefix: str = "") -> dict[str, float]:
        """Log and return the current memory snapshot."""

        if not isinstance(prefix, str):
            raise TypeError("prefix must be a string")
        usage = self.get_memory_usage()
        self.logger.info("%s内存使用:", prefix)
        self.logger.info("  物理内存: %.2f MiB", usage["rss_mb"])
        self.logger.info("  虚拟内存: %.2f MiB", usage["vms_mb"])
        if "gpu_allocated_mb" in usage:
            self.logger.info("  GPU 已分配: %.2f MiB", usage["gpu_allocated_mb"])
            self.logger.info("  GPU 已保留: %.2f MiB", usage["gpu_reserved_mb"])
        return usage

    def optimize_memory(self) -> dict[str, Any]:
        """Collect unused objects and report before/after process memory."""

        self.logger.info("开始内存优化...")
        before = self.get_memory_usage()
        collected = self.clear_cache(torch_module=self._torch)
        after = self.get_memory_usage()
        released = max(0.0, before["rss_mb"] - after["rss_mb"])
        self.logger.info("释放了 %.2f MiB 内存", released)
        return {
            "before": before,
            "after": after,
            "released_rss_mb": released,
            "collected_objects": collected,
        }

    @classmethod
    def _bytes_to_mib(cls, value: Any, name: str) -> float:
        if isinstance(value, bool):
            raise ValueError(f"{name} memory must be a non-negative number")
        try:
            normalized = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} memory must be a non-negative number") from exc
        if not math.isfinite(normalized) or normalized < 0:
            raise ValueError(f"{name} memory must be a non-negative number")
        return normalized / cls._MIB


class BatchProcessor:
    """Process large sequences in bounded, optionally threaded batches."""

    def __init__(
        self,
        batch_size: Optional[int] = None,
        num_workers: Optional[int] = None,
        logger: Optional[logging.Logger] = None,
        *,
        config: Any = None,
        memory_manager: Optional[MemoryManager] = None,
        executor_factory: Optional[Callable[..., Any]] = None,
    ) -> None:
        settings = PerformanceUtilitySettings.from_config(config)
        self.batch_size = _positive_integer(
            settings.batch_size if batch_size is None else batch_size,
            "batch_size",
        )
        self.num_workers = _positive_integer(
            settings.batch_workers if num_workers is None else num_workers,
            "num_workers",
        )
        self.clear_cache_every = settings.clear_cache_every
        self.logger = logger or logging.getLogger(__name__)
        self.memory_manager = memory_manager or MemoryManager(self.logger)
        self._executor_factory = executor_factory or ThreadPoolExecutor

    def process_in_batches(
        self,
        items: Sequence[Any],
        process_func: Callable[[Any], Any],
        clear_cache_every: Optional[int] = None,
    ) -> list[Any]:
        """Process all items in order and periodically release allocator caches."""

        values = _items(items)
        operation = _callable(process_func, "process_func")
        cache_interval = (
            self.clear_cache_every
            if clear_cache_every is None
            else _positive_integer(clear_cache_every, "clear_cache_every")
        )
        if not values:
            return []

        total_batches = (len(values) + self.batch_size - 1) // self.batch_size
        results: list[Any] = []
        self.logger.info(
            "开始分批处理 %d 个项目，批次大小: %d",
            len(values),
            self.batch_size,
        )
        executor = (
            self._executor_factory(max_workers=self.num_workers)
            if self.num_workers > 1
            else None
        )
        try:
            for offset in range(0, len(values), self.batch_size):
                batch = values[offset : offset + self.batch_size]
                batch_number = offset // self.batch_size + 1
                self.logger.info("处理批次 %d/%d", batch_number, total_batches)
                batch_results = (
                    list(executor.map(operation, batch))
                    if executor is not None
                    else [operation(item) for item in batch]
                )
                results.extend(batch_results)
                if batch_number % cache_interval == 0:
                    self.memory_manager.clear_cache()
                    self.memory_manager.log_memory_usage(f"批次 {batch_number} 后 ")
        finally:
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=False)
        self.logger.info("分批处理完成")
        return results


class ProgressiveLoader:
    """Thread-safe LRU loader scoped to one source sequence at a time."""

    def __init__(
        self,
        cache_size: Optional[int] = None,
        logger: Optional[logging.Logger] = None,
        *,
        config: Any = None,
    ) -> None:
        settings = PerformanceUtilitySettings.from_config(config)
        self.cache_size = _positive_integer(
            settings.progressive_cache_size if cache_size is None else cache_size,
            "cache_size",
        )
        self.cache: OrderedDict[int, Any] = OrderedDict()
        self.logger = logger or logging.getLogger(__name__)
        self._items_ref: Optional[Sequence[Any]] = None
        self._lock = threading.RLock()

    def get_item(
        self,
        index: int,
        items: Sequence[Any],
        load_func: Callable[[Any], Any],
    ) -> Any:
        """Load one item and retain it in a least-recently-used cache."""

        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("index must be an integer")
        values = _items(items)
        if index < 0 or index >= len(values):
            raise IndexError("index is outside the item sequence")
        operation = _callable(load_func, "load_func")
        with self._lock:
            if self._items_ref is not items:
                self.cache.clear()
                self._items_ref = items
            if index in self.cache:
                self.cache.move_to_end(index)
                return self.cache[index]
            item = operation(values[index])
            self.cache[index] = item
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
            return item

    def preload_range(
        self,
        start: int,
        end: int,
        items: Sequence[Any],
        load_func: Callable[[Any], Any],
    ) -> None:
        """Preload the half-open range ``[start, end)``."""

        if isinstance(start, bool) or not isinstance(start, int):
            raise TypeError("start must be an integer")
        if isinstance(end, bool) or not isinstance(end, int):
            raise TypeError("end must be an integer")
        if start < 0 or end < start:
            raise ValueError("preload range must satisfy 0 <= start <= end")
        values = _items(items)
        operation = _callable(load_func, "load_func")
        for index in range(start, min(end, len(values))):
            self.get_item(index, items, operation)

    def clear_cache(self) -> int:
        """Clear cached values and release the source sequence reference."""

        with self._lock:
            cleared = len(self.cache)
            self.cache.clear()
            self._items_ref = None
        gc.collect()
        return cleared


__all__ = [
    "BatchProcessor",
    "MemoryManager",
    "ParallelProcessor",
    "ProgressiveLoader",
]
