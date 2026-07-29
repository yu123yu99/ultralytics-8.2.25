from __future__ import annotations

import asyncio
import logging
import math
import sys
import threading
from types import SimpleNamespace

import pytest

import yolov8.utils.profiler as profiler_module
from yolov8.utils.profiler import (
    ComprehensiveProfiler,
    MemoryProfiler,
    Profiler,
    TimeProfiler,
    profile,
    timeit,
)


class SequenceProcess:
    def __init__(self, *rss_values: float) -> None:
        self._rss_values = iter(rss_values)

    def memory_info(self):
        return SimpleNamespace(rss=next(self._rss_values))


class StubComponent:
    def __init__(
        self,
        *,
        fail_start: bool = False,
        fail_stop: bool = False,
        elapsed: float | None = 0.25,
        memory_increase: float | None = 2.0,
    ) -> None:
        self.fail_start = fail_start
        self.fail_stop = fail_stop
        self.elapsed = elapsed
        self.memory_increase = memory_increase
        self.running = False
        self.start_calls = 0
        self.stop_calls = 0

    def start(self) -> None:
        self.start_calls += 1
        if self.fail_start:
            raise RuntimeError("start failed")
        self.running = True

    def stop(self):
        self.stop_calls += 1
        if self.fail_stop:
            raise RuntimeError("stop failed")
        self.running = False
        return self.elapsed

    def get_stats(self, sort_by: str, top_n: int) -> str:
        return f"{sort_by}:{top_n}"


def _mebibytes(value: float) -> float:
    return value * 1024 * 1024


@pytest.mark.parametrize("sort_by", ["unknown", "", None])
def test_validate_stats_request_rejects_unknown_sort(sort_by):
    with pytest.raises(ValueError, match="unsupported"):
        profiler_module._validate_stats_request(sort_by, 1)


@pytest.mark.parametrize("top_n", [True, 1.5, "2"])
def test_validate_stats_request_rejects_non_integer_top_n(top_n):
    with pytest.raises(TypeError, match="integer"):
        profiler_module._validate_stats_request("time", top_n)


@pytest.mark.parametrize("top_n", [0, -1])
def test_validate_stats_request_rejects_non_positive_top_n(top_n):
    with pytest.raises(ValueError, match="greater than zero"):
        profiler_module._validate_stats_request("time", top_n)


def test_profiler_lifecycle_stats_reset_and_print(capsys):
    profiler = Profiler("unit")

    assert profiler.running is False
    with pytest.raises(RuntimeError, match="not running"):
        profiler.stop()

    profiler.start()
    assert profiler.running is True
    sum(range(100))
    with pytest.raises(RuntimeError, match="already running"):
        profiler.start()
    with pytest.raises(RuntimeError, match="before reading"):
        profiler.get_stats()
    with pytest.raises(RuntimeError, match="running profiler"):
        profiler.reset()
    profiler.stop()

    stats = profiler.get_stats(sort_by="TIME", top_n=5)
    assert "function calls" in stats
    assert profiler.stats == stats

    profiler.print_stats(top_n=2)
    output = capsys.readouterr().out
    assert "Performance profile: unit" in output
    assert "function calls" in output

    profiler.reset()
    assert profiler.stats is None
    profiler.start(reset=True)
    profiler.stop()


def test_profiler_context_preserves_body_exception():
    profiler = Profiler()

    with pytest.raises(LookupError, match="body"):
        with profiler:
            raise LookupError("body")

    assert profiler.running is False


def test_profiler_rejects_stop_from_another_thread():
    profiler = Profiler()
    errors = []
    profiler.start()

    worker = threading.Thread(
        target=lambda: _capture_exception(profiler.stop, errors),
    )
    worker.start()
    worker.join()

    assert len(errors) == 1
    assert "thread that started" in str(errors[0])
    assert profiler.running is True
    profiler.stop()


def test_profiler_cleans_owner_when_backend_enable_fails():
    profiler = Profiler()

    class BrokenProfile:
        def enable(self):
            raise RuntimeError("enable failed")

    profiler.profiler = BrokenProfile()
    with pytest.raises(RuntimeError, match="enable failed"):
        profiler.start()

    assert profiler.running is False
    assert profiler._owner_thread_id is None


def _capture_exception(callable_, errors) -> None:
    try:
        callable_()
    except Exception as exc:
        errors.append(exc)


def test_profile_decorator_sync_success_and_failure(capsys):
    @profile(sort_by="time", top_n=3)
    def success(value):
        return value + 1

    @profile()
    def failure():
        raise ValueError("expected")

    assert success(3) == 4
    with pytest.raises(ValueError, match="expected"):
        failure()

    output = capsys.readouterr().out
    assert "Performance profile: success" in output
    assert "Performance profile: failure" in output


def test_profile_decorator_async_success_and_failure(capsys):
    @profile()
    async def success(value):
        await asyncio.sleep(0)
        return value * 2

    @profile()
    async def failure():
        await asyncio.sleep(0)
        raise KeyError("expected")

    assert asyncio.run(success(3)) == 6
    with pytest.raises(KeyError, match="expected"):
        asyncio.run(failure())

    output = capsys.readouterr().out
    assert "Performance profile: success" in output
    assert "Performance profile: failure" in output


def test_profile_decorator_validates_configuration_at_definition_time():
    with pytest.raises(ValueError, match="unsupported"):
        profile(sort_by="invalid")


def test_time_profiler_lifecycle_reset_and_negative_clock():
    clock_values = iter([10.0, 10.25])
    timer = TimeProfiler(clock=lambda: next(clock_values))

    assert timer.running is False
    with pytest.raises(RuntimeError, match="not running"):
        timer.stop()

    timer.start()
    assert timer.running is True
    with pytest.raises(RuntimeError, match="already running"):
        timer.start()
    with pytest.raises(RuntimeError, match="running timer"):
        timer.reset()
    assert timer.stop() == pytest.approx(0.25)
    assert timer.running is False

    timer.reset()
    assert timer.start_time is None
    assert timer.end_time is None
    assert timer.elapsed is None

    backwards = TimeProfiler(clock=iter([2.0, 1.0]).__next__)
    backwards.start()
    with pytest.raises(RuntimeError, match="negative elapsed"):
        backwards.stop()
    assert backwards.running is False


def test_time_profiler_context_logs_and_preserves_exception(caplog):
    timer = TimeProfiler("operation", clock=iter([1.0, 1.125]).__next__)

    with caplog.at_level(logging.INFO):
        with pytest.raises(ValueError, match="body"):
            with timer:
                raise ValueError("body")

    assert timer.elapsed == pytest.approx(0.125)
    assert "operation elapsed: 125.00ms" in caplog.text


def test_timeit_sync_logs_on_success_and_failure(monkeypatch, caplog):
    values = iter([1.0, 1.1, 2.0, 2.25])
    monkeypatch.setattr(profiler_module, "_clock", lambda: next(values))

    @timeit
    def success(value):
        return value

    @timeit
    def failure():
        raise RuntimeError("expected")

    with caplog.at_level(logging.INFO):
        assert success("ok") == "ok"
        with pytest.raises(RuntimeError, match="expected"):
            failure()

    assert "success elapsed: 100.00ms" in caplog.text
    assert "failure elapsed: 250.00ms" in caplog.text


def test_timeit_async_logs_on_success_and_failure(monkeypatch, caplog):
    values = iter([1.0, 1.2, 2.0, 2.4])
    monkeypatch.setattr(profiler_module, "_clock", lambda: next(values))

    @timeit
    async def success():
        await asyncio.sleep(0)
        return "ok"

    @timeit
    async def failure():
        await asyncio.sleep(0)
        raise RuntimeError("expected")

    with caplog.at_level(logging.INFO):
        assert asyncio.run(success()) == "ok"
        with pytest.raises(RuntimeError, match="expected"):
            asyncio.run(failure())

    assert "success elapsed: 200.00ms" in caplog.text
    assert "failure elapsed: 400.00ms" in caplog.text


def test_memory_profiler_lifecycle_context_and_reset(caplog):
    process = SequenceProcess(_mebibytes(10), _mebibytes(12))
    memory = MemoryProfiler("operation", process=process)

    assert memory.available is True
    assert memory.running is False
    with pytest.raises(RuntimeError, match="not running"):
        memory.stop()

    with caplog.at_level(logging.INFO):
        with pytest.raises(ValueError, match="body"):
            with memory:
                with pytest.raises(RuntimeError, match="already running"):
                    memory.start()
                with pytest.raises(RuntimeError, match="running memory profiler"):
                    memory.reset()
                raise ValueError("body")

    assert memory.running is False
    assert memory.start_memory == pytest.approx(10.0)
    assert memory.end_memory == pytest.approx(12.0)
    assert memory.memory_increase == pytest.approx(2.0)
    assert "delta=2.00MiB" in caplog.text

    memory.reset()
    assert memory.start_memory is None
    assert memory.end_memory is None
    assert memory.memory_increase is None


def test_memory_profiler_handles_unavailable_dependency(monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, "psutil", None)

    with caplog.at_level(logging.WARNING):
        memory = MemoryProfiler("unavailable")

    assert memory.available is False
    assert memory.process is None
    memory.start()
    assert memory.stop() is None
    with memory:
        pass
    assert "profiling is unavailable" in caplog.text


def test_memory_profiler_handles_process_construction_failure(monkeypatch):
    import psutil

    def fail_process():
        raise OSError("denied")

    monkeypatch.setattr(psutil, "Process", fail_process)
    memory = MemoryProfiler()
    assert memory.available is False


@pytest.mark.parametrize("rss", [math.nan, math.inf, -1.0])
def test_memory_profiler_rejects_invalid_initial_rss(rss):
    memory = MemoryProfiler(process=SequenceProcess(rss))

    with pytest.raises(ValueError, match="finite and non-negative"):
        memory.start()

    assert memory.running is False


def test_memory_profiler_leaves_running_state_when_final_rss_is_invalid():
    memory = MemoryProfiler(
        process=SequenceProcess(_mebibytes(1), math.nan),
    )
    memory.start()

    with pytest.raises(ValueError, match="finite and non-negative"):
        memory.stop()

    assert memory.running is False
    memory.reset()


def test_comprehensive_profiler_normal_lifecycle_and_reports(capsys):
    profiler = ComprehensiveProfiler(
        "combined",
        time_profiler=TimeProfiler(clock=iter([2.0, 2.5]).__next__),
        memory_profiler=MemoryProfiler(
            process=SequenceProcess(_mebibytes(5), _mebibytes(8))
        ),
        cpu_profiler=Profiler("combined"),
    )

    with pytest.raises(RuntimeError, match="not running"):
        profiler.stop()
    with pytest.raises(RuntimeError, match="has not completed"):
        profiler.get_report()

    profiler.start()
    assert profiler.running is True
    with pytest.raises(RuntimeError, match="already running"):
        profiler.start()
    with pytest.raises(RuntimeError, match="before reading"):
        profiler.get_report()
    report = profiler.stop()

    assert profiler.running is False
    assert report["name"] == "combined"
    assert report["elapsed_sec"] == pytest.approx(0.5)
    assert report["memory_delta_mib"] == pytest.approx(3.0)
    assert "function calls" in report["cpu_stats"]

    profiler.print_report(sort_by="time", top_n=3)
    output = capsys.readouterr().out
    assert "Comprehensive performance profile: combined" in output
    assert "Elapsed: 500.00ms" in output
    assert "Memory delta: 3.00MiB" in output


def test_comprehensive_profiler_default_components_and_context():
    profiler = ComprehensiveProfiler("default")

    with profiler as entered:
        assert entered is profiler
        sum(range(10))

    assert profiler.running is False
    assert profiler.get_report()["elapsed_sec"] >= 0.0


def test_comprehensive_profiler_supports_unavailable_memory(capsys):
    memory = MemoryProfiler.__new__(MemoryProfiler)
    memory.name = "unavailable"
    memory.start_memory = None
    memory.end_memory = None
    memory.memory_increase = None
    memory._running = False
    memory.process = None
    memory.available = False
    profiler = ComprehensiveProfiler(
        "no-memory",
        time_profiler=TimeProfiler(clock=iter([1.0, 1.1]).__next__),
        memory_profiler=memory,
        cpu_profiler=Profiler(),
    )

    profiler.start()
    report = profiler.stop()
    assert report["memory_delta_mib"] is None

    profiler.print_report()
    assert "Memory delta:" not in capsys.readouterr().out


def test_comprehensive_profiler_rolls_back_partial_start():
    timer = StubComponent()
    memory = StubComponent()
    cpu = StubComponent(fail_start=True)
    profiler = ComprehensiveProfiler(
        time_profiler=timer,
        memory_profiler=memory,
        cpu_profiler=cpu,
    )

    with pytest.raises(RuntimeError, match="start failed"):
        profiler.start()

    assert profiler.running is False
    assert profiler._owner_thread_id is None
    assert timer.stop_calls == 1
    assert memory.stop_calls == 1


def test_comprehensive_profiler_rolls_back_when_memory_start_fails():
    timer = StubComponent()
    memory = StubComponent(fail_start=True)
    cpu = StubComponent()
    profiler = ComprehensiveProfiler(
        time_profiler=timer,
        memory_profiler=memory,
        cpu_profiler=cpu,
    )

    with pytest.raises(RuntimeError, match="start failed"):
        profiler.start()

    assert timer.stop_calls == 1
    assert memory.stop_calls == 0
    assert cpu.start_calls == 0


def test_comprehensive_profiler_logs_rollback_failure(caplog):
    timer = StubComponent(fail_stop=True)
    memory = StubComponent(fail_start=True)
    profiler = ComprehensiveProfiler(
        time_profiler=timer,
        memory_profiler=memory,
        cpu_profiler=StubComponent(),
    )

    with caplog.at_level(logging.ERROR):
        with pytest.raises(RuntimeError, match="start failed"):
            profiler.start()

    assert "Unable to roll back profiler component" in caplog.text


def test_comprehensive_profiler_aggregates_stop_failures():
    timer = StubComponent()
    memory = StubComponent()
    cpu = StubComponent(fail_stop=True)
    profiler = ComprehensiveProfiler(
        time_profiler=timer,
        memory_profiler=memory,
        cpu_profiler=cpu,
    )
    profiler.start()

    with pytest.raises(RuntimeError, match="components failed"):
        profiler.stop()

    assert profiler.running is False
    assert profiler._owner_thread_id is None
    assert timer.stop_calls == 1
    assert memory.stop_calls == 1


def test_comprehensive_profiler_rejects_stop_from_another_thread():
    profiler = ComprehensiveProfiler(
        time_profiler=TimeProfiler(),
        memory_profiler=MemoryProfiler(process=SequenceProcess(0.0, 0.0)),
        cpu_profiler=Profiler(),
    )
    errors = []
    profiler.start()

    worker = threading.Thread(
        target=lambda: _capture_exception(profiler.stop, errors),
    )
    worker.start()
    worker.join()

    assert len(errors) == 1
    assert "thread that started" in str(errors[0])
    assert profiler.running is True
    profiler.stop()


def test_comprehensive_context_preserves_body_exception():
    profiler = ComprehensiveProfiler(
        time_profiler=TimeProfiler(),
        memory_profiler=MemoryProfiler(process=SequenceProcess(0.0, 0.0)),
        cpu_profiler=Profiler(),
    )

    with pytest.raises(LookupError, match="body"):
        with profiler:
            raise LookupError("body")

    assert profiler.running is False


def test_comprehensive_exit_raises_stop_failure_without_body_exception(monkeypatch):
    profiler = ComprehensiveProfiler(
        time_profiler=StubComponent(),
        memory_profiler=StubComponent(),
        cpu_profiler=StubComponent(),
    )

    def fail_stop():
        raise RuntimeError("stop failed")

    monkeypatch.setattr(profiler, "stop", fail_stop)
    with pytest.raises(RuntimeError, match="stop failed"):
        profiler.__exit__(None, None, None)


def test_comprehensive_exit_preserves_body_exception_when_stop_fails(
    monkeypatch,
    caplog,
):
    profiler = ComprehensiveProfiler(
        time_profiler=StubComponent(),
        memory_profiler=StubComponent(),
        cpu_profiler=StubComponent(),
    )

    def fail_stop():
        raise RuntimeError("stop failed")

    monkeypatch.setattr(profiler, "stop", fail_stop)
    with caplog.at_level(logging.ERROR):
        suppressed = profiler.__exit__(ValueError, ValueError("body"), None)

    assert suppressed is False
    assert "Unable to stop comprehensive profiler" in caplog.text
