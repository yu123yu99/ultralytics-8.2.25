"""Helpers for resolving configured runtime device values."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


def _torch_cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
    except Exception:
        return False


def resolve_validation_device(
    value: Any,
    *,
    cuda_available: Callable[[], bool] | None = None,
) -> Any:
    """Resolve validation.device while preserving explicit user choices."""
    if value in (None, ""):
        return value
    if isinstance(value, int):
        return str(value)

    device = str(value).strip()
    if device.lower() != "auto":
        return device

    checker = cuda_available or _torch_cuda_available
    return "0" if checker() else "cpu"


__all__ = ["resolve_validation_device"]
