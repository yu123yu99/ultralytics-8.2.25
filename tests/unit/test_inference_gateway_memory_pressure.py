from concurrent.futures import ThreadPoolExecutor
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import psutil
import pytest

from yolov8.core.inference import inference_gateway
from yolov8.core.inference.inference_gateway import InferenceGateway
from yolov8.utils.gpu_telemetry import GpuTelemetrySnapshot


class _Config:
    def __init__(self, values=None) -> None:
        self.values = dict(values or {})

    def get(self, key, default=None):
        return self.values.get(key, default)


def _gateway(values=None) -> InferenceGateway:
    gateway = InferenceGateway(_Config(values))
    gateway.logger = MagicMock()
    gateway._publish_memory_event = MagicMock()
    return gateway


def _snapshot(percent: float | None, provider: str = "torch") -> GpuTelemetrySnapshot:
    return GpuTelemetrySnapshot(
        available=percent is not None,
        provider=provider if percent is not None else "unavailable",
        device_index=0,
        memory_used_pct=percent,
        memory_scope="device" if percent is not None else "unavailable",
    )


def test_system_only_pressure_does_not_clear_gpu_cache(monkeypatch) -> None:
    gateway = _gateway()
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(percent=81.0))
    monkeypatch.setattr(inference_gateway, "sample_gpu_telemetry", lambda *a, **k: _snapshot(20.0))
    clear_cache = MagicMock(return_value=True)
    monkeypatch.setattr(inference_gateway, "clear_gpu_cache", clear_cache)
    monkeypatch.setattr(inference_gateway.time, "monotonic", lambda: 10.0)

    gateway.check_memory_breaker("cuda:0")
    gateway.check_memory_breaker("cuda:0")

    assert gateway.logger.warning.call_count == 1
    clear_cache.assert_not_called()
    status = gateway.get_memory_pressure_status()
    assert status["alert_active"] is True
    assert status["episode_count"] == 1
    assert status["cleanup_count"] == 0


def test_gpu_pressure_cleanup_and_log_use_independent_cooldowns(monkeypatch) -> None:
    gateway = _gateway(
        {
            "prediction.gpu_mem_yellow_pct": 70.0,
            "prediction.memory_alert_log_cooldown_sec": 30.0,
            "prediction.memory_cleanup_cooldown_sec": 60.0,
        }
    )
    clock = {"now": 0.0}
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(percent=40.0))
    monkeypatch.setattr(inference_gateway, "sample_gpu_telemetry", lambda *a, **k: _snapshot(71.0))
    clear_cache = MagicMock(return_value=True)
    monkeypatch.setattr(inference_gateway, "clear_gpu_cache", clear_cache)
    monkeypatch.setattr(inference_gateway.time, "monotonic", lambda: clock["now"])

    gateway.check_memory_breaker("cuda:0")
    clock["now"] = 10.0
    gateway.check_memory_breaker("cuda:0")
    clock["now"] = 60.0
    gateway.check_memory_breaker("cuda:0")

    assert gateway.logger.warning.call_count == 2
    assert clear_cache.call_count == 2
    assert gateway.get_memory_pressure_status()["cleanup_count"] == 2


def test_gateway_reports_provider_scope_and_stable_recovery(monkeypatch) -> None:
    gateway = _gateway(
        {
            "prediction.memory_alert_recovery_cooldown_sec": 5.0,
            "prediction.hysteresis_pct": 10.0,
        }
    )
    clock = {"now": 0.0}
    system_percent = {"value": 81.0}
    monkeypatch.setattr(
        psutil,
        "virtual_memory",
        lambda: SimpleNamespace(percent=system_percent["value"]),
    )
    monkeypatch.setattr(
        inference_gateway,
        "sample_gpu_telemetry",
        lambda *a, **k: GpuTelemetrySnapshot(
            available=True,
            provider="paddle",
            memory_used_pct=5.0,
            memory_scope="process",
        ),
    )
    monkeypatch.setattr(inference_gateway.time, "monotonic", lambda: clock["now"])

    gateway.check_memory_breaker("cuda:0")
    system_percent["value"] = 69.0
    clock["now"] = 10.0
    gateway.check_memory_breaker("cuda:0")
    clock["now"] = 15.0
    gateway.check_memory_breaker("cuda:0")

    status = gateway.get_memory_pressure_status()
    assert status["alert_active"] is False
    assert status["gpu_provider"] == "paddle"
    assert status["gpu_memory_scope"] == "process"
    assert any("MEMORY RECOVERY" in call.args[0] for call in gateway.logger.info.call_args_list)


def test_red_breaker_event_is_published_once_per_pressure_episode(monkeypatch) -> None:
    gateway = _gateway()
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(percent=99.0))
    monkeypatch.setattr(inference_gateway, "sample_gpu_telemetry", lambda *a, **k: _snapshot(20.0))
    monkeypatch.setattr(inference_gateway.time, "monotonic", lambda: 10.0)

    with pytest.raises(RuntimeError, match="SYSTEM MELTDOWN"):
        gateway.check_memory_breaker("cuda:0")
    with pytest.raises(RuntimeError, match="SYSTEM MELTDOWN"):
        gateway.check_memory_breaker("cuda:0")

    breaker_calls = [
        call
        for call in gateway._publish_memory_event.call_args_list
        if call.args[0] == "breaker_tripped"
    ]
    assert len(breaker_calls) == 1


def test_degraded_resize_log_is_emitted_once_for_same_shape(monkeypatch) -> None:
    gateway = _gateway({"prediction.imgsz": 640})
    gateway.check_memory_breaker = MagicMock(return_value=0.7)
    monkeypatch.setattr(inference_gateway, "run_on_inference_worker", lambda func, source, **kwargs: kwargs)
    engine = SimpleNamespace(
        model=SimpleNamespace(ckpt_path="model.pt", pt_path=""),
        _execute_predict_original=lambda source, **kwargs: kwargs,
    )

    first = gateway.execute_predict(engine, object(), device="cpu", imgsz=640)
    second = gateway.execute_predict(engine, object(), device="cpu", imgsz=640)

    assert first["imgsz"] == 448
    assert second["imgsz"] == 448
    resize_logs = [
        call for call in gateway.logger.warning.call_args_list if "动态缩减" in call.args[0]
    ]
    assert len(resize_logs) == 1


def test_degraded_resize_does_not_claim_change_at_minimum_size(monkeypatch) -> None:
    gateway = _gateway({"prediction.imgsz": 320})
    gateway.check_memory_breaker = MagicMock(return_value=0.7)
    monkeypatch.setattr(inference_gateway, "run_on_inference_worker", lambda func, source, **kwargs: kwargs)
    engine = SimpleNamespace(
        model=SimpleNamespace(ckpt_path="model.pt", pt_path=""),
        _execute_predict_original=lambda source, **kwargs: kwargs,
    )

    result = gateway.execute_predict(engine, object(), device="cpu", imgsz=320)

    assert result["imgsz"] == 320
    assert not any(
        "动态缩减" in call.args[0] for call in gateway.logger.warning.call_args_list
    )


def test_degraded_resize_log_is_thread_safe(monkeypatch) -> None:
    gateway = _gateway({"prediction.imgsz": 640})
    barrier = threading.Barrier(4)

    def degraded_breaker(device_key):
        barrier.wait(timeout=2.0)
        return 0.7

    gateway.check_memory_breaker = degraded_breaker
    monkeypatch.setattr(inference_gateway, "run_on_inference_worker", lambda func, source, **kwargs: kwargs)
    engine = SimpleNamespace(
        model=SimpleNamespace(ckpt_path="model.pt", pt_path=""),
        _execute_predict_original=lambda source, **kwargs: kwargs,
    )

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [
            executor.submit(gateway.execute_predict, engine, object(), device="cpu", imgsz=640)
            for _ in range(4)
        ]
        for future in futures:
            assert future.result()["imgsz"] == 448

    resize_logs = [
        call for call in gateway.logger.warning.call_args_list if "动态缩减" in call.args[0]
    ]
    assert len(resize_logs) == 1
