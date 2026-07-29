from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from yolov8.utils.distributed_training_monitoring import (
    DistributedTrainingMonitoringMixin,
)
from yolov8.utils.distributed_training_core import DistributedTrainingCoreMixin


class MonitoringHarness(DistributedTrainingMonitoringMixin):
    def __init__(self) -> None:
        self.logger = Mock()
        self.is_distributed = True
        self.rank = 1
        self.world_size = 2
        self.local_rank = 0
        self.performance_monitor_enabled = False
        self.monitoring_interval = 1.0
        self.monitoring_thread = None
        self.performance_metrics: list[dict] = []

    def get_gpu_utilization(self, gpu_id: int) -> float:
        assert gpu_id == self.local_rank
        return 0.75


class CoreHarness(DistributedTrainingCoreMixin):
    def __init__(self) -> None:
        self.logger = Mock()


def test_distributed_setup_rejects_malformed_environment(monkeypatch) -> None:
    monkeypatch.setenv("RANK", "not-an-integer")
    core = CoreHarness()

    assert core.setup_distributed() is False
    core.logger.error.assert_called_once()


@pytest.mark.parametrize("interval", [True, "1"])
def test_monitoring_rejects_non_numeric_intervals(interval: object) -> None:
    with pytest.raises(TypeError, match="real number"):
        MonitoringHarness().start_performance_monitoring(interval=interval)


@pytest.mark.parametrize("interval", [0, -0.1, float("inf"), float("nan")])
def test_monitoring_rejects_non_positive_or_non_finite_intervals(interval: float) -> None:
    with pytest.raises(ValueError, match="greater than zero"):
        MonitoringHarness().start_performance_monitoring(interval=interval)


def test_collect_performance_metrics_exercises_cuda_memory_path(monkeypatch) -> None:
    cuda = SimpleNamespace(
        is_available=lambda: True,
        memory_allocated=lambda device: 2 * 1024**3 if device == 0 else 0,
        memory_reserved=lambda device: 3 * 1024**3 if device == 0 else 0,
    )
    monkeypatch.setattr(
        "yolov8.utils.distributed_training_monitoring.torch",
        SimpleNamespace(cuda=cuda),
    )

    metrics = MonitoringHarness()._collect_performance_metrics()

    assert metrics is not None
    assert metrics["rank"] == 1
    assert metrics["world_size"] == 2
    assert metrics["gpu_utilization"] == pytest.approx(0.75)
    assert metrics["gpu_memory_used"] == pytest.approx(2.0)
    assert metrics["gpu_memory_reserved"] == pytest.approx(3.0)


def test_collect_performance_metrics_handles_disabled_and_failed_cuda(monkeypatch) -> None:
    monitor = MonitoringHarness()
    monitor.is_distributed = False
    assert monitor._collect_performance_metrics() is None

    monitor.is_distributed = True
    monitor.get_gpu_utilization = Mock(side_effect=RuntimeError("NVML unavailable"))
    monkeypatch.setattr(
        "yolov8.utils.distributed_training_monitoring.torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)),
    )
    metrics = monitor._collect_performance_metrics()
    assert metrics is not None
    assert "gpu_utilization" not in metrics
    monitor.logger.debug.assert_called_once()


def test_monitoring_thread_collects_stops_and_rejects_duplicate_start() -> None:
    monitor = MonitoringHarness()
    sampled = threading.Event()

    def collect() -> dict:
        sampled.set()
        return {"timestamp": 1.0, "gpu_utilization": 0.5}

    monitor._collect_performance_metrics = collect
    monitor.start_performance_monitoring(interval=0.01)
    assert sampled.wait(timeout=1.0)

    active_thread = monitor.monitoring_thread
    monitor.start_performance_monitoring(interval=0.02)
    assert monitor.monitoring_thread is active_thread
    monitor.logger.warning.assert_called_once()

    monitor.stop_performance_monitoring()
    assert monitor.performance_monitor_enabled is False
    assert active_thread is not None
    assert not active_thread.is_alive()
    assert monitor.performance_metrics


def test_monitoring_thread_isolates_collection_errors_and_limits_history() -> None:
    monitor = MonitoringHarness()
    monitor.performance_metrics = [{"timestamp": 0.0}] * 1000
    sampled = threading.Event()
    failed = threading.Event()

    def collect():
        if not sampled.is_set():
            sampled.set()
            return {"timestamp": 1.0}
        failed.set()
        raise RuntimeError("sample failed")

    monitor._collect_performance_metrics = collect
    monitor.start_performance_monitoring(interval=0.01)
    assert sampled.wait(timeout=1.0)
    assert len(monitor.performance_metrics) == 1000
    assert monitor.performance_metrics[-1]["timestamp"] == 1.0
    assert failed.wait(timeout=1.0)
    monitor.logger.error.assert_called()
    monitor.stop_performance_monitoring()


def test_monitoring_thread_returns_promptly_after_stop_during_wait(monkeypatch) -> None:
    monitor = MonitoringHarness()
    entered_sleep = threading.Event()
    release_sleep = threading.Event()

    def controlled_sleep(_seconds: float) -> None:
        entered_sleep.set()
        assert release_sleep.wait(timeout=1.0)

    monkeypatch.setattr(
        "yolov8.utils.distributed_training_monitoring.time.sleep",
        controlled_sleep,
    )
    monitor._collect_performance_metrics = lambda: None
    monitor.start_performance_monitoring(interval=0.2)
    assert entered_sleep.wait(timeout=1.0)

    monitor.performance_monitor_enabled = False
    release_sleep.set()
    monitor.stop_performance_monitoring()
    assert monitor.monitoring_thread is not None
    assert not monitor.monitoring_thread.is_alive()


def test_performance_report_handles_empty_and_aggregates_samples() -> None:
    monitor = MonitoringHarness()
    assert monitor.get_performance_report() == {"message": "暂无性能数据"}

    monitor.performance_metrics = [
        {"timestamp": 10.0, "gpu_utilization": 0.25, "gpu_memory_used": 1.0},
        {"timestamp": 14.0, "gpu_utilization": 0.75, "gpu_memory_used": 3.0},
    ]
    report = monitor.get_performance_report()
    assert report["total_samples"] == 2
    assert report["monitoring_duration"] == pytest.approx(4.0)
    assert report["gpu_utilization"] == {"mean": 0.5, "min": 0.25, "max": 0.75}
    assert report["gpu_memory"] == {"mean": 2.0, "min": 1.0, "max": 3.0}

    monitor.performance_metrics = [{"timestamp": 20.0}]
    report = monitor.get_performance_report()
    assert report["monitoring_duration"] == 0
    assert report["gpu_utilization"] is None
    assert report["gpu_memory"] is None
