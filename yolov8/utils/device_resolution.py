"""Helpers for resolving configured runtime device values."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
import os
from typing import Any


def torch_cuda_is_usable(torch_module: Any = None) -> bool:
    """Return whether PyTorch exposes at least one usable CUDA device.

    ``torch.cuda.is_available()`` can remain true while ``device_count()`` is
    zero after a process temporarily changes ``CUDA_VISIBLE_DEVICES``.  Treat
    that contradictory state as unavailable so callers safely fall back to
    CPU instead of selecting an invalid device.
    """

    try:
        if torch_module is None:
            import torch as torch_module

        return bool(
            torch_module.cuda.is_available()
            and int(torch_module.cuda.device_count()) > 0
        )
    except Exception:
        return False


@contextmanager
def preserve_torch_cuda_runtime_state(torch_module: Any = None):
    """Restore CUDA visibility and PyTorch's cached device count on exit.

    Ultralytics changes ``CUDA_VISIBLE_DEVICES`` while resolving a training
    device.  That is useful for a standalone CLI process but must not leak from
    an embedded training workflow into later inference operations.
    """

    if torch_module is None:
        try:
            import torch as torch_module
        except ImportError:
            torch_module = None

    env_key = "CUDA_VISIBLE_DEVICES"
    env_existed = env_key in os.environ
    previous_visibility = os.environ.get(env_key)
    cuda_module = getattr(torch_module, "cuda", None)
    cache_existed = hasattr(cuda_module, "_cached_device_count")
    previous_cached_count = getattr(cuda_module, "_cached_device_count", None)

    try:
        yield
    finally:
        if env_existed:
            os.environ[env_key] = previous_visibility or ""
        else:
            os.environ.pop(env_key, None)
        if cache_existed:
            cuda_module._cached_device_count = previous_cached_count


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

    checker = cuda_available or torch_cuda_is_usable
    return "0" if checker() else "cpu"


def canonicalize_runtime_device_key(
    value: Any,
    *,
    cuda_available: Callable[[], bool] | None = None,
    cuda_current_device: Callable[[], int] | None = None,
) -> str:
    """Return one canonical lock/cache key for equivalent runtime devices."""

    device = value
    if device is None or (
        isinstance(device, str) and device.strip().casefold() == "auto"
    ):
        checker = cuda_available or torch_cuda_is_usable
        if not checker():
            return "cpu"
        if cuda_current_device is not None:
            index = int(cuda_current_device())
        else:
            try:
                import torch

                index = int(torch.cuda.current_device())
            except Exception:
                index = 0
        return f"cuda:{index}"

    if isinstance(device, int) and not isinstance(device, bool):
        return f"cuda:{device}" if device >= 0 else str(device)

    normalized = str(device).strip().casefold()
    if normalized.isdigit():
        return f"cuda:{normalized}"
    if normalized in {"cuda", "gpu"}:
        return "cuda:0"
    if normalized.startswith("gpu:") and normalized[4:].isdigit():
        return f"cuda:{normalized[4:]}"
    return normalized


__all__ = [
    "canonicalize_runtime_device_key",
    "preserve_torch_cuda_runtime_state",
    "resolve_validation_device",
    "torch_cuda_is_usable",
]
