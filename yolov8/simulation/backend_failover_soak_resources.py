"""Process and GPU resource telemetry for backend failover soak tests."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable

from yolov8.utils.gpu_telemetry import sample_gpu_telemetry


@dataclass(frozen=True, slots=True)
class SoakResourceSnapshot:
    """One JSON-safe resource sample with explicit memory scope."""

    label: str
    rss_bytes: int | None
    thread_count: int | None
    gpu_available: bool
    gpu_provider: str
    gpu_memory_scope: str
    gpu_memory_used_bytes: int | None
    gpu_memory_total_bytes: int | None
    torch_cuda_available: bool
    torch_allocated_bytes: int | None
    torch_reserved_bytes: int | None
    handle_count: int | None = None
    errors: tuple[str, ...] = ()

    @property
    def process_gpu_memory_bytes(self) -> int | None:
        if self.torch_reserved_bytes is not None:
            return self.torch_reserved_bytes
        if self.gpu_memory_scope == "process":
            return self.gpu_memory_used_bytes
        return None

    @property
    def process_gpu_metric(self) -> str:
        if self.torch_reserved_bytes is not None:
            return "torch_reserved"
        if (
            self.gpu_memory_scope == "process"
            and self.gpu_memory_used_bytes is not None
        ):
            return f"{self.gpu_provider}_process_used"
        return "unavailable"

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["process_gpu_memory_bytes"] = self.process_gpu_memory_bytes
        payload["process_gpu_metric"] = self.process_gpu_metric
        return payload


ResourceSampler = Callable[
    [str, int, tuple[str, ...]],
    SoakResourceSnapshot,
]


def sample_soak_resources(
    label: str,
    gpu_device_index: int,
    providers: tuple[str, ...],
) -> SoakResourceSnapshot:
    """Capture process RSS plus process-scoped CUDA allocator telemetry."""

    errors: list[str] = []
    rss_bytes: int | None = None
    thread_count: int | None = None
    handle_count: int | None = None
    try:
        import psutil

        process = psutil.Process()
        rss_bytes = int(process.memory_info().rss)
        thread_count = int(process.num_threads())
        handle_counter = getattr(process, "num_handles", None) or getattr(
            process,
            "num_fds",
            None,
        )
        if callable(handle_counter):
            handle_count = int(handle_counter())
    except Exception as exc:  # pragma: no cover - environment dependent
        errors.append(f"process telemetry unavailable: {exc}")

    gpu = sample_gpu_telemetry(
        gpu_device_index,
        providers=providers,
        aggregate_devices=False,
    )
    torch_available = False
    torch_allocated: int | None = None
    torch_reserved: int | None = None
    try:
        import torch

        torch_available = bool(
            torch.cuda.is_available()
            and gpu_device_index < int(torch.cuda.device_count())
        )
        if torch_available:
            torch.cuda.synchronize(gpu_device_index)
            torch_allocated = int(torch.cuda.memory_allocated(gpu_device_index))
            torch_reserved = int(torch.cuda.memory_reserved(gpu_device_index))
    except Exception as exc:  # pragma: no cover - environment dependent
        errors.append(f"torch CUDA telemetry unavailable: {exc}")

    return SoakResourceSnapshot(
        label=str(label),
        rss_bytes=rss_bytes,
        thread_count=thread_count,
        gpu_available=bool(gpu.available),
        gpu_provider=str(gpu.provider),
        gpu_memory_scope=str(gpu.memory_scope),
        gpu_memory_used_bytes=gpu.memory_used_bytes,
        gpu_memory_total_bytes=gpu.memory_total_bytes,
        torch_cuda_available=torch_available,
        torch_allocated_bytes=torch_allocated,
        torch_reserved_bytes=torch_reserved,
        handle_count=handle_count,
        errors=tuple(errors),
    )


__all__ = [
    "ResourceSampler",
    "SoakResourceSnapshot",
    "sample_soak_resources",
]
