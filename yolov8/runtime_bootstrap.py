"""Lightweight runtime bootstrap for mixed Torch and Paddle environments."""

from __future__ import annotations

import os
import sys
from functools import lru_cache


def _should_prime_torch_runtime() -> bool:
    if os.environ.get("YOLOV8_SKIP_TORCH_PRIME", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return False
    return sys.platform.startswith("win")


@lru_cache(maxsize=1)
def prime_torch_runtime() -> bool:
    """Import Torch first on Windows to avoid mixed-runtime DLL conflicts."""
    if not _should_prime_torch_runtime():
        return False
    if "torch" in sys.modules:
        return True
    if "paddle" in sys.modules:
        return False

    try:
        import torch  # noqa: F401
    except Exception:
        return False
    return True


__all__ = ["prime_torch_runtime"]
