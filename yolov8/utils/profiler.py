#!/usr/bin/env python3
"""CPU, elapsed-time, and process-memory profiling utilities."""

from __future__ import annotations

import cProfile
import functools
import inspect
import io
import logging
import math
import pstats
import threading
import time
from collections.abc import Callable
from typing import Any, Optional

logger = logging.getLogger(__name__)

_SORT_KEYS = frozenset(
    {
        "calls",
        "cumulative",
        "filename",
        "line",
        "name",
        "nfl",
        "pcalls",
        "stdname",
        "time",
    }
)
_MEBIBYTE = 1024 * 1024
_clock = time.perf_counter


def _validate_stats_request(sort_by: str, top_n: int) -> tuple[str, int]:
    normalized_sort = str(sort_by).strip().lower()
    if normalized_sort not in _SORT_KEYS:
        raise ValueError(f"unsupported profiler sort key: {sort_by}")
    if isinstance(top_n, bool) or not isinstance(top_n, int):
        raise TypeError("top_n must be an integer")
    if top_n <= 0:
        raise ValueError("top_n must be greater than zero")
    return normalized_sort, top_n


class Profiler:
    """Stateful cProfile wrapper with explicit lifecycle validation."""

    def __init__(self, name: str = "profiler") -> None:
        self.name = str(name)
        self.profiler = cProfile.Profile()
        self.stats: Optional[str] = None
        self._running = False
        self._owner_thread_id: Optional[int] = None
        self._lock = threading.RLock()

    @property
    def running(self) -> bool:
        with self._lock:
            return self._running

    def start(self, *, reset: bool = False) -> None:
        with self._lock:
            if self._running:
                raise RuntimeError("profiler is already running")
            if reset:
                self.profiler = cProfile.Profile()
                self.stats = None
            self._owner_thread_id = threading.get_ident()
            try:
                self.profiler.enable()
            except Exception:
                self._owner_thread_id = None
                raise
            self._running = True

    def stop(self) -> None:
        with self._lock:
            if not self._running:
                raise RuntimeError("profiler is not running")
            if self._owner_thread_id != threading.get_ident():
                raise RuntimeError("profiler must be stopped by the thread that started it")
            self.profiler.disable()
            self._running = False
            self._owner_thread_id = None

    def reset(self) -> None:
        with self._lock:
            if self._running:
                raise RuntimeError("cannot reset a running profiler")
            self.profiler = cProfile.Profile()
            self.stats = None

    def get_stats(self, sort_by: str = "cumulative", top_n: int = 20) -> str:
        normalized_sort, normalized_top_n = _validate_stats_request(sort_by, top_n)
        with self._lock:
            if self._running:
                raise RuntimeError("stop the profiler before reading statistics")
            stream = io.StringIO()
            stats = pstats.Stats(self.profiler, stream=stream)
            stats.sort_stats(normalized_sort)
            stats.print_stats(normalized_top_n)
            self.stats = stream.getvalue()
            return self.stats

    def print_stats(self, sort_by: str = "cumulative", top_n: int = 20) -> None:
        stats = self.get_stats(sort_by, top_n)
        print(f"\n{'=' * 60}")
        print(f"Performance profile: {self.name}")
        print("=" * 60)
        print(stats)

    def __enter__(self) -> "Profiler":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.stop()
        return False


def profile(sort_by: str = "cumulative", top_n: int = 20):
    """Profile a synchronous or asynchronous callable and always print results."""
    normalized_sort, normalized_top_n = _validate_stats_request(sort_by, top_n)

    def decorator(func: Callable) -> Callable:
        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args, **kwargs):
                profiler = Profiler(name=func.__name__)
                profiler.start()
                try:
                    result = await func(*args, **kwargs)
                finally:
                    profiler.stop()
                    profiler.print_stats(normalized_sort, normalized_top_n)
                return result

            return async_wrapper

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            profiler = Profiler(name=func.__name__)
            profiler.start()
            try:
                result = func(*args, **kwargs)
            finally:
                profiler.stop()
                profiler.print_stats(normalized_sort, normalized_top_n)
            return result

        return wrapper

    return decorator


class TimeProfiler:
    """Monotonic elapsed-time profiler."""

    def __init__(
        self,
        name: str = "timer",
        *,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self.name = str(name)
        self._clock = clock or _clock
        self.start_time: Optional[float] = None
        self.end_time: Optional[float] = None
        self.elapsed: Optional[float] = None
        self._running = False

    @property
    def running(self) -> bool:
        return self._running

    def start(self) -> None:
        if self._running:
            raise RuntimeError("timer is already running")
        self.start_time = float(self._clock())
        self.end_time = None
        self.elapsed = None
        self._running = True

    def stop(self) -> float:
        if not self._running or self.start_time is None:
            raise RuntimeError("timer is not running")
        self.end_time = float(self._clock())
        self.elapsed = self.end_time - self.start_time
        self._running = False
        if self.elapsed < 0.0:
            raise RuntimeError("monotonic clock returned a negative elapsed time")
        return self.elapsed

    def reset(self) -> None:
        if self._running:
            raise RuntimeError("cannot reset a running timer")
        self.start_time = None
        self.end_time = None
        self.elapsed = None

    def __enter__(self) -> "TimeProfiler":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        elapsed = self.stop()
        logger.info("%s elapsed: %.2fms", self.name, elapsed * 1000.0)
        return False


def timeit(func: Callable) -> Callable:
    """Log elapsed time for synchronous and asynchronous callables."""
    if inspect.iscoroutinefunction(func):

        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            started_at = _clock()
            try:
                result = await func(*args, **kwargs)
            finally:
                logger.info(
                    "%s elapsed: %.2fms",
                    func.__name__,
                    (_clock() - started_at) * 1000.0,
                )
            return result

        return async_wrapper

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        started_at = _clock()
        try:
            result = func(*args, **kwargs)
        finally:
            logger.info(
                "%s elapsed: %.2fms",
                func.__name__,
                (_clock() - started_at) * 1000.0,
            )
        return result

    return wrapper


class MemoryProfiler:
    """Resident-memory profiler backed by an optional psutil process."""

    def __init__(self, name: str = "memory", *, process: Any = None) -> None:
        self.name = str(name)
        self.start_memory: Optional[float] = None
        self.end_memory: Optional[float] = None
        self.memory_increase: Optional[float] = None
        self._running = False
        if process is not None:
            self.process = process
            self.available = True
            return
        try:
            import psutil

            self.process = psutil.Process()
            self.available = True
        except Exception as exc:
            self.process = None
            self.available = False
            logger.warning("Process memory profiling is unavailable: %s", exc)

    @property
    def running(self) -> bool:
        return self._running

    def start(self) -> None:
        if not self.available:
            return
        if self._running:
            raise RuntimeError("memory profiler is already running")
        self.start_memory = self._rss_mebibytes()
        self.end_memory = None
        self.memory_increase = None
        self._running = True

    def stop(self) -> Optional[float]:
        if not self.available:
            return None
        if not self._running or self.start_memory is None:
            raise RuntimeError("memory profiler is not running")
        try:
            self.end_memory = self._rss_mebibytes()
        finally:
            self._running = False
        self.memory_increase = self.end_memory - self.start_memory
        return self.memory_increase

    def reset(self) -> None:
        if self._running:
            raise RuntimeError("cannot reset a running memory profiler")
        self.start_memory = None
        self.end_memory = None
        self.memory_increase = None

    def _rss_mebibytes(self) -> float:
        value = float(self.process.memory_info().rss) / _MEBIBYTE
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("process RSS must be finite and non-negative")
        return value

    def __enter__(self) -> "MemoryProfiler":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        increase = self.stop()
        if increase is not None:
            logger.info(
                "%s memory: start=%.2fMiB, end=%.2fMiB, delta=%.2fMiB",
                self.name,
                self.start_memory,
                self.end_memory,
                increase,
            )
        return False


class ComprehensiveProfiler:
    """Coordinate CPU, elapsed-time, and process-memory profilers."""

    def __init__(
        self,
        name: str = "comprehensive",
        *,
        time_profiler: Optional[TimeProfiler] = None,
        memory_profiler: Optional[MemoryProfiler] = None,
        cpu_profiler: Optional[Profiler] = None,
    ) -> None:
        self.name = str(name)
        self.time_profiler = time_profiler or TimeProfiler(name)
        self.memory_profiler = memory_profiler or MemoryProfiler(name)
        self.profiler = cpu_profiler or Profiler(name)
        self._running = False
        self._owner_thread_id: Optional[int] = None

    @property
    def running(self) -> bool:
        return self._running

    def start(self) -> None:
        if self._running:
            raise RuntimeError("comprehensive profiler is already running")
        started = []
        try:
            self.time_profiler.start()
            started.append(self.time_profiler)
            self.memory_profiler.start()
            if self.memory_profiler.running:
                started.append(self.memory_profiler)
            self.profiler.start()
            started.append(self.profiler)
            self._running = True
            self._owner_thread_id = threading.get_ident()
        except Exception:
            for component in reversed(started):
                try:
                    component.stop()
                except Exception:
                    logger.exception("Unable to roll back profiler component")
            self._owner_thread_id = None
            raise

    def stop(self) -> dict[str, Any]:
        if not self._running:
            raise RuntimeError("comprehensive profiler is not running")
        if self._owner_thread_id != threading.get_ident():
            raise RuntimeError(
                "comprehensive profiler must be stopped by the thread that started it"
            )
        errors = []
        for component in (
            self.profiler,
            self.memory_profiler if self.memory_profiler.running else None,
            self.time_profiler,
        ):
            if component is None:
                continue
            try:
                component.stop()
            except Exception as exc:
                errors.append(exc)
        self._running = False
        self._owner_thread_id = None
        if errors:
            raise RuntimeError("one or more profiler components failed to stop") from errors[0]
        return self.get_report()

    def get_report(
        self,
        sort_by: str = "cumulative",
        top_n: int = 10,
    ) -> dict[str, Any]:
        if self._running:
            raise RuntimeError("stop the comprehensive profiler before reading its report")
        if self.time_profiler.elapsed is None:
            raise RuntimeError("comprehensive profiler has not completed a run")
        return {
            "name": self.name,
            "elapsed_sec": self.time_profiler.elapsed,
            "memory_delta_mib": self.memory_profiler.memory_increase,
            "cpu_stats": self.profiler.get_stats(sort_by, top_n),
        }

    def print_report(self, sort_by: str = "cumulative", top_n: int = 10) -> None:
        report = self.get_report(sort_by, top_n)
        print(f"\n{'=' * 60}")
        print(f"Comprehensive performance profile: {self.name}")
        print("=" * 60)
        print(f"Elapsed: {report['elapsed_sec'] * 1000.0:.2f}ms")
        if report["memory_delta_mib"] is not None:
            print(f"Memory delta: {report['memory_delta_mib']:.2f}MiB")
        print("\nCPU profile:")
        print(report["cpu_stats"])

    def __enter__(self) -> "ComprehensiveProfiler":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        try:
            self.stop()
        except Exception:
            if exc_type is None:
                raise
            logger.exception("Unable to stop comprehensive profiler during exception handling")
        return False


__all__ = [
    "ComprehensiveProfiler",
    "MemoryProfiler",
    "Profiler",
    "TimeProfiler",
    "profile",
    "timeit",
]
