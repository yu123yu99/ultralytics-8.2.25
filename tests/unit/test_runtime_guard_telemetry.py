from types import SimpleNamespace
import time

from yolov8.apps.hardware_watchdog import HardwareWatchdog
from yolov8.core.inference.inference_gateway import InferenceGateway
from yolov8.gui.widgets import runtime_guard_page_helpers as helpers
from yolov8.utils import gpu_telemetry
from yolov8.utils.gpu_telemetry import GpuTelemetrySnapshot
from yolov8.utils import runtime_resource_snapshot as resource_snapshot


class _Config:
    def __init__(self, values=None):
        self.values = dict(values or {})

    def get(self, key, default=None):
        return self.values.get(key, default)


def test_runtime_guard_thresholds_are_configurable() -> None:
    thresholds = helpers.RuntimeGuardThresholds.from_config(
        _Config(
            {
                "runtime_guard.memory_warning_mb": 1024,
                "runtime_guard.cpu_warning_pct": 75,
                "runtime_guard.fps_warning_threshold": 12,
                "runtime_guard.active_timer_warning_count": 20,
                "runtime_guard.running_qthread_warning_count": 4,
                "runtime_guard.tray_warning_count": 2,
                "runtime_guard.gpu_memory_warning_pct": 70,
            }
        )
    )

    assert thresholds.memory_warning_mb == 1024.0
    assert thresholds.cpu_warning_pct == 75.0
    assert thresholds.fps_warning_threshold == 12.0
    assert thresholds.active_timer_warning_count == 20
    assert thresholds.running_qthread_warning_count == 4
    assert thresholds.tray_warning_count == 2
    assert thresholds.gpu_memory_warning_pct == 70.0


def test_runtime_guard_collects_existing_watchdog_and_gateway_without_creating(monkeypatch) -> None:
    watchdog = SimpleNamespace(
        get_status=lambda: SimpleNamespace(
            gpu_provider="nvidia_smi",
            gpu_memory_pct=88.0,
            gpu_memory_scope="device",
            gpu_temp=77.0,
            gpu_temperature_provider="nvidia_smi",
            state=SimpleNamespace(value="yellow"),
            last_updated=time.time(),
        ),
        is_running=lambda: True,
    )
    gateway = SimpleNamespace(
        get_memory_pressure_status=lambda: {
            "alert_active": True,
            "degraded": True,
            "episode_id": "memory-pressure-4",
            "cleanup_count": 2,
            "cleanup_attempt_count": 3,
            "gpu_memory_pct": 20.0,
            "gpu_provider": "torch",
            "gpu_memory_scope": "device",
            "last_sampled_at": time.time(),
        }
    )
    monkeypatch.setattr(
        HardwareWatchdog,
        "get_existing_instance",
        classmethod(lambda cls: watchdog),
    )
    monkeypatch.setattr(
        InferenceGateway,
        "get_existing_instance",
        classmethod(lambda cls: gateway),
    )

    snapshot = helpers.collect_runtime_guard_snapshot(
        fps=20.0,
        config=_Config(
            {
                "runtime_guard.memory_warning_mb": 1_000_000,
                "runtime_guard.cpu_warning_pct": 101,
                "runtime_guard.active_timer_warning_count": 1_000_000,
                "runtime_guard.running_qthread_warning_count": 1_000_000,
                "runtime_guard.tray_warning_count": 1_000_000,
                "runtime_guard.gpu_memory_warning_pct": 85,
            }
        ),
    )

    assert snapshot.gpu_provider == "nvidia_smi"
    assert snapshot.gpu_memory_pct == 88.0
    assert snapshot.gpu_temperature_c == 77.0
    assert snapshot.hardware_watchdog_running is True
    assert snapshot.inference_gateway_available is True
    assert snapshot.inference_degraded is True
    assert snapshot.inference_pressure_episode_id == "memory-pressure-4"
    assert any("GPU 显存占用 88.0%" in warning for warning in snapshot.warnings)
    assert any("推理网关正在执行" in warning for warning in snapshot.warnings)
    assert any("硬件温控看门狗" in warning for warning in snapshot.warnings)
    assert "显存 88.0%" in snapshot.gpu_summary
    assert "温度 77.0°C" in snapshot.gpu_summary


def test_runtime_resource_snapshot_ignores_stale_pressure(monkeypatch) -> None:
    gateway = SimpleNamespace(
        get_memory_pressure_status=lambda: {
            "alert_active": True,
            "degraded": True,
            "episode_id": "stale-episode",
            "cleanup_count": 5,
            "cleanup_attempt_count": 6,
            "gpu_memory_pct": 90.0,
            "gpu_provider": "torch",
            "gpu_memory_scope": "device",
            "last_sampled_at": time.time() - 60.0,
        }
    )
    monkeypatch.setattr(
        HardwareWatchdog,
        "get_existing_instance",
        classmethod(lambda cls: None),
    )
    monkeypatch.setattr(
        InferenceGateway,
        "get_existing_instance",
        classmethod(lambda cls: gateway),
    )
    monkeypatch.setattr(
        gpu_telemetry,
        "sample_gpu_telemetry",
        lambda **kwargs: GpuTelemetrySnapshot(
            available=True,
            provider="nvidia_smi",
            memory_used_pct=20.0,
            memory_scope="device",
            temperature_c=62.0,
            temperature_provider="nvidia_smi",
        ),
    )

    snapshot = resource_snapshot.collect_runtime_resource_snapshot(
        _Config({"runtime_guard.telemetry_stale_after_sec": 5.0})
    )

    assert snapshot.inference_gateway_available is True
    assert snapshot.inference_memory_alert_active is False
    assert snapshot.inference_degraded is False
    assert snapshot.inference_pressure_episode_id == ""
    assert snapshot.gpu_provider == "nvidia_smi"
    assert snapshot.gpu_memory_pct == 20.0
