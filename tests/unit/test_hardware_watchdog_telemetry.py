import time

from yolov8.apps import hardware_watchdog
from yolov8.apps.hardware_watchdog import HardwareWatchdog, WatchdogConfig
from yolov8.utils.gpu_telemetry import GpuTelemetrySnapshot


class _Config:
    def __init__(self, values):
        self.values = dict(values)

    def get(self, key, default=None):
        return self.values.get(key, default)


def test_watchdog_config_reads_gpu_provider_order():
    config = WatchdogConfig.from_config(
        _Config(
            {
                "hardware_watchdog.gpu_metric_providers": [
                    "torch",
                    "paddle",
                    "runtime_dashboard",
                ],
                "hardware_watchdog.gpu_command_timeout_sec": 1.25,
            }
        )
    )

    assert config.gpu_metric_providers == (
        "torch",
        "paddle",
        "runtime_dashboard",
    )
    assert config.gpu_command_timeout_sec == 1.25


def test_watchdog_exposes_fallback_gpu_telemetry(monkeypatch):
    expected = GpuTelemetrySnapshot(
        available=True,
        provider="torch",
        memory_used_pct=24.5,
        memory_scope="device",
    )
    monkeypatch.setattr(
        hardware_watchdog,
        "sample_gpu_telemetry",
        lambda **kwargs: expected,
    )
    watchdog = HardwareWatchdog(
        cfg=_Config(
            {
                "hardware_watchdog.gpu_metric_providers": ["torch", "paddle"],
            }
        )
    )
    try:
        snapshot = watchdog._read_gpu_telemetry()
        watchdog._update_gpu_telemetry_status(snapshot)
        status = watchdog.get_status()

        assert status.gpu_provider == "torch"
        assert status.gpu_memory_pct == 24.5
        assert status.gpu_memory_scope == "device"
        assert status.gpu_temp is None
    finally:
        watchdog.stop()


def test_watchdog_can_restart_and_resubscribe(monkeypatch):
    watchdog = HardwareWatchdog(cfg=_Config({}))
    monkeypatch.setattr(watchdog, "_init_nvml", lambda: None)
    monkeypatch.setattr(watchdog, "_shutdown_nvml", lambda: None)

    def loop():
        while watchdog._running:
            time.sleep(0.005)

    monkeypatch.setattr(watchdog, "_watch_loop", loop)
    try:
        watchdog.start()
        assert watchdog.is_running() is True
        assert watchdog._events_subscribed is True
        watchdog.stop()
        assert watchdog.is_running() is False
        assert watchdog._events_subscribed is False

        watchdog.start()
        assert watchdog.is_running() is True
        assert watchdog._events_subscribed is True
    finally:
        watchdog.stop()
