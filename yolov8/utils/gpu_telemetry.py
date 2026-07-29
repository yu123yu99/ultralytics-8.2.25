"""Unified GPU telemetry with explicit provider and metric scope."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
import shutil
import subprocess
from typing import Any, Iterable, Sequence


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GpuTelemetrySnapshot:
    available: bool = False
    provider: str = "unavailable"
    device_index: int = 0
    memory_used_pct: float | None = None
    memory_used_bytes: int | None = None
    memory_free_bytes: int | None = None
    memory_total_bytes: int | None = None
    memory_scope: str = "unavailable"
    temperature_c: float | None = None
    temperature_provider: str = ""


def _memory_values(used: int, total: int) -> tuple[float | None, int | None]:
    if total <= 0:
        return None, None
    bounded_used = max(min(int(used), int(total)), 0)
    return (bounded_used / int(total)) * 100.0, int(total) - bounded_used


def _sample_nvml(
    device_index: int,
    handles: Iterable[tuple[int, Any]] | None,
) -> GpuTelemetrySnapshot | None:
    handle_rows = list(handles or [])
    if not handle_rows:
        return None
    try:
        import pynvml
    except Exception:
        return None

    highest_temp: float | None = None
    highest_memory: tuple[float, int, int, int, int] | None = None
    for index, handle in handle_rows:
        try:
            temperature = float(
                pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            )
            highest_temp = temperature if highest_temp is None else max(highest_temp, temperature)
        except Exception as exc:
            logger.debug("NVML temperature query failed for GPU %s: %s", index, exc)
        try:
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            used = int(memory.used)
            total = int(memory.total)
            used_pct, free = _memory_values(used, total)
            if used_pct is not None and free is not None:
                candidate = (used_pct, used, free, total, int(index))
                if highest_memory is None or candidate[0] > highest_memory[0]:
                    highest_memory = candidate
        except Exception as exc:
            logger.debug("NVML memory query failed for GPU %s: %s", index, exc)

    if highest_temp is None and highest_memory is None:
        return None
    selected_index = int(device_index)
    used_pct = used = free = total = None
    if highest_memory is not None:
        used_pct, used, free, total, selected_index = highest_memory
    return GpuTelemetrySnapshot(
        available=True,
        provider="nvml",
        device_index=selected_index,
        memory_used_pct=used_pct,
        memory_used_bytes=used,
        memory_free_bytes=free,
        memory_total_bytes=total,
        memory_scope="device" if highest_memory is not None else "unavailable",
        temperature_c=highest_temp,
        temperature_provider="nvml" if highest_temp is not None else "",
    )


def _sample_torch(device_index: int) -> GpuTelemetrySnapshot | None:
    try:
        import torch

        if not torch.cuda.is_available() or device_index >= torch.cuda.device_count():
            return None
        free, total = torch.cuda.mem_get_info(device_index)
        used = int(total) - int(free)
        used_pct, bounded_free = _memory_values(used, int(total))
        temperature = None
        if hasattr(torch.cuda, "temperature"):
            try:
                temperature = float(torch.cuda.temperature(device_index))
            except Exception:
                temperature = None
        return GpuTelemetrySnapshot(
            available=True,
            provider="torch",
            device_index=device_index,
            memory_used_pct=used_pct,
            memory_used_bytes=max(used, 0),
            memory_free_bytes=bounded_free,
            memory_total_bytes=int(total),
            memory_scope="device",
            temperature_c=temperature,
            temperature_provider="torch" if temperature is not None else "",
        )
    except Exception:
        return None


def _sample_nvidia_smi(
    device_index: int,
    command_timeout_sec: float,
    aggregate_devices: bool,
) -> GpuTelemetrySnapshot | None:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return None
    command = [
        executable,
        "--query-gpu=index,temperature.gpu,memory.used,memory.free,memory.total",
        "--format=csv,noheader,nounits",
    ]
    creation_flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        result = subprocess.run(  # noqa: S603 - executable resolved with shutil.which
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=max(float(command_timeout_sec), 0.1),
            check=True,
            creationflags=creation_flags,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None

    rows: list[tuple[int, float | None, int, int, int]] = []
    for raw_line in result.stdout.splitlines():
        fields = [field.strip() for field in raw_line.split(",")]
        if len(fields) != 5:
            continue
        try:
            index = int(fields[0])
            used = int(float(fields[2]) * 1024 * 1024)
            total = int(float(fields[4]) * 1024 * 1024)
        except (TypeError, ValueError):
            continue
        try:
            temperature = float(fields[1])
        except (TypeError, ValueError):
            temperature = None
        try:
            free = int(float(fields[3]) * 1024 * 1024)
        except (TypeError, ValueError):
            free = max(total - used, 0)
        rows.append((index, temperature, used, free, total))
    if not rows:
        return None

    matching_rows = [row for row in rows if row[0] == device_index]
    selected_rows = rows if aggregate_devices else (matching_rows or rows)
    memory_row = max(
        selected_rows,
        key=lambda row: (row[2] / row[4]) if row[4] > 0 else 0.0,
    )
    temperatures = [row[1] for row in selected_rows if row[1] is not None]
    hottest_temperature = max(temperatures) if temperatures else None
    used_pct, _ = _memory_values(memory_row[2], memory_row[4])
    return GpuTelemetrySnapshot(
        available=True,
        provider="nvidia_smi",
        device_index=memory_row[0],
        memory_used_pct=used_pct,
        memory_used_bytes=memory_row[2],
        memory_free_bytes=memory_row[3],
        memory_total_bytes=memory_row[4],
        memory_scope="device",
        temperature_c=hottest_temperature,
        temperature_provider="nvidia_smi" if hottest_temperature is not None else "",
    )


def _sample_paddle(device_index: int) -> GpuTelemetrySnapshot | None:
    try:
        import paddle

        if not paddle.is_compiled_with_cuda():
            return None
        if device_index >= int(paddle.device.cuda.device_count()):
            return None
        properties = paddle.device.cuda.get_device_properties(device_index)
        total = int(properties.total_memory)
        allocated = int(paddle.device.cuda.memory_allocated(device_index))
        reserved = int(paddle.device.cuda.memory_reserved(device_index))
        used = max(allocated, reserved)
        used_pct, free = _memory_values(used, total)
        return GpuTelemetrySnapshot(
            available=True,
            provider="paddle",
            device_index=device_index,
            memory_used_pct=used_pct,
            memory_used_bytes=used,
            memory_free_bytes=free,
            memory_total_bytes=total,
            memory_scope="process",
        )
    except Exception:
        return None


def _sample_runtime_dashboard(device_index: int) -> GpuTelemetrySnapshot | None:
    try:
        from yolov8.utils.monitoring.runtime_dashboard import get_dashboard

        snapshot = get_dashboard().get_current_snapshot()
        if snapshot is None:
            return None
        memory_pct = getattr(snapshot, "gpu_memory_percent", None)
        memory_used_mb = getattr(snapshot, "gpu_memory_used_mb", None)
        temperature = getattr(snapshot, "gpu_temperature", None)
        if memory_pct is None and temperature is None:
            return None
        used_bytes = None
        if memory_used_mb is not None:
            used_bytes = int(float(memory_used_mb) * 1024 * 1024)
        return GpuTelemetrySnapshot(
            available=True,
            provider="runtime_dashboard",
            device_index=device_index,
            memory_used_pct=float(memory_pct) if memory_pct is not None else None,
            memory_used_bytes=used_bytes,
            memory_scope="process" if memory_pct is not None else "unavailable",
            temperature_c=float(temperature) if temperature is not None else None,
            temperature_provider="runtime_dashboard" if temperature is not None else "",
        )
    except Exception:
        return None


_PROVIDER_SAMPLERS = {
    "nvml": _sample_nvml,
    "nvidia_smi": _sample_nvidia_smi,
    "torch": _sample_torch,
    "paddle": _sample_paddle,
    "runtime_dashboard": _sample_runtime_dashboard,
}


def sample_gpu_telemetry(
    device_index: int = 0,
    *,
    providers: Sequence[str] = (
        "nvml",
        "nvidia_smi",
        "torch",
        "paddle",
        "runtime_dashboard",
    ),
    nvml_handles: Iterable[tuple[int, Any]] | None = None,
    command_timeout_sec: float = 2.0,
    aggregate_devices: bool = False,
) -> GpuTelemetrySnapshot:
    """Return the first available GPU snapshot in configured provider order."""

    for provider_value in providers:
        provider = str(provider_value or "").strip().lower()
        sampler = _PROVIDER_SAMPLERS.get(provider)
        if sampler is None:
            continue
        if provider == "nvml":
            snapshot = sampler(device_index, nvml_handles)
        elif provider == "nvidia_smi":
            snapshot = sampler(device_index, command_timeout_sec, aggregate_devices)
        else:
            snapshot = sampler(device_index)
        if snapshot is not None and snapshot.available:
            return snapshot
    return GpuTelemetrySnapshot(device_index=device_index)


def clear_gpu_cache(provider: str) -> bool:
    """Release framework caches for the provider that produced the metric."""

    normalized = str(provider or "").strip().lower()
    try:
        if normalized == "torch":
            import torch

            if not torch.cuda.is_available():
                return False
            torch.cuda.empty_cache()
            return True
        if normalized == "paddle":
            import paddle

            if not paddle.is_compiled_with_cuda():
                return False
            paddle.device.cuda.empty_cache()
            return True
    except Exception:
        return False
    return False


__all__ = ["GpuTelemetrySnapshot", "clear_gpu_cache", "sample_gpu_telemetry"]
