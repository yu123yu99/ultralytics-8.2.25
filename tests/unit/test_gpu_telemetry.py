from unittest.mock import MagicMock

from yolov8.utils import gpu_telemetry
from yolov8.utils.gpu_telemetry import GpuTelemetrySnapshot


def test_gpu_telemetry_uses_provider_order(monkeypatch):
    calls = []
    torch_snapshot = GpuTelemetrySnapshot(
        available=True,
        provider="torch",
        memory_used_pct=25.0,
        memory_scope="device",
    )
    monkeypatch.setattr(
        gpu_telemetry,
        "_PROVIDER_SAMPLERS",
        {
            "nvml": lambda device_index, handles: calls.append("nvml") or None,
            "torch": lambda device_index: calls.append("torch") or torch_snapshot,
            "paddle": lambda device_index: calls.append("paddle") or None,
        },
    )

    snapshot = gpu_telemetry.sample_gpu_telemetry(
        providers=("nvml", "torch", "paddle"),
        nvml_handles=[],
    )

    assert snapshot is torch_snapshot
    assert calls == ["nvml", "torch"]


def test_gpu_telemetry_falls_back_to_paddle(monkeypatch):
    paddle_snapshot = GpuTelemetrySnapshot(
        available=True,
        provider="paddle",
        memory_used_pct=12.5,
        memory_scope="process",
    )
    monkeypatch.setattr(
        gpu_telemetry,
        "_PROVIDER_SAMPLERS",
        {
            "torch": lambda device_index: None,
            "paddle": lambda device_index: paddle_snapshot,
        },
    )

    snapshot = gpu_telemetry.sample_gpu_telemetry(providers=("torch", "paddle"))

    assert snapshot.provider == "paddle"
    assert snapshot.memory_scope == "process"
    assert snapshot.memory_used_pct == 12.5


def test_gpu_telemetry_reports_unavailable_when_all_providers_fail(monkeypatch):
    monkeypatch.setattr(
        gpu_telemetry,
        "_PROVIDER_SAMPLERS",
        {"torch": lambda device_index: None},
    )

    snapshot = gpu_telemetry.sample_gpu_telemetry(providers=("torch",))

    assert snapshot.available is False
    assert snapshot.provider == "unavailable"


def test_nvidia_smi_fallback_reports_hottest_gpu_and_device_memory(monkeypatch):
    result = type(
        "Result",
        (),
        {"stdout": "0, 61, 1000, 7000, 8000\n1, 74, 4000, 4000, 8000\n"},
    )()
    monkeypatch.setattr(gpu_telemetry.shutil, "which", lambda name: "nvidia-smi")
    run = MagicMock(return_value=result)
    monkeypatch.setattr(gpu_telemetry.subprocess, "run", run)

    snapshot = gpu_telemetry.sample_gpu_telemetry(
        providers=("nvidia_smi",),
        command_timeout_sec=1.5,
        aggregate_devices=True,
    )

    assert snapshot.provider == "nvidia_smi"
    assert snapshot.device_index == 1
    assert snapshot.temperature_c == 74.0
    assert snapshot.memory_used_pct == 50.0
    assert snapshot.memory_scope == "device"
    assert run.call_args.kwargs["timeout"] == 1.5


def test_nvidia_smi_keeps_memory_when_temperature_is_unavailable(monkeypatch):
    result = type("Result", (), {"stdout": "0, N/A, 1000, N/A, 8000\n"})()
    monkeypatch.setattr(gpu_telemetry.shutil, "which", lambda name: "nvidia-smi")
    monkeypatch.setattr(gpu_telemetry.subprocess, "run", lambda *a, **k: result)

    snapshot = gpu_telemetry.sample_gpu_telemetry(providers=("nvidia_smi",))

    assert snapshot.available is True
    assert snapshot.memory_used_pct == 12.5
    assert snapshot.memory_free_bytes == 7000 * 1024 * 1024
    assert snapshot.temperature_c is None
    assert snapshot.temperature_provider == ""


def test_clear_gpu_cache_uses_matching_torch_provider(monkeypatch):
    class _Cuda:
        empty_cache_calls = 0

        @staticmethod
        def is_available():
            return True

        @classmethod
        def empty_cache(cls):
            cls.empty_cache_calls += 1

    fake_torch = type("Torch", (), {"cuda": _Cuda})
    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch)

    assert gpu_telemetry.clear_gpu_cache("torch") is True
    assert _Cuda.empty_cache_calls == 1


def test_clear_gpu_cache_rejects_unknown_provider():
    assert gpu_telemetry.clear_gpu_cache("runtime_dashboard") is False
