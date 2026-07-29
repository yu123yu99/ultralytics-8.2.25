"""Restricted pickle loading for application-owned cache files."""

from __future__ import annotations

import io
import pickle
from typing import BinaryIO, Final


_ALLOWED_GLOBALS: Final[frozenset[tuple[str, str]]] = frozenset(
    {
        ("collections", "OrderedDict"),
        ("numpy", "dtype"),
        ("numpy._core.numeric", "_frombuffer"),
        ("numpy.core.numeric", "_frombuffer"),
        ("torch._utils", "_rebuild_tensor_v2"),
        ("ultralytics.engine.results", "Boxes"),
        ("ultralytics.engine.results", "Keypoints"),
        ("ultralytics.engine.results", "Masks"),
        ("ultralytics.engine.results", "OBB"),
        ("ultralytics.engine.results", "Probs"),
        ("ultralytics.engine.results", "Results"),
    }
)


def _load_torch_storage(data: bytes):
    """Load tensor storage without allowing nested arbitrary pickle globals."""
    import torch

    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


class _CacheUnpickler(pickle.Unpickler):
    """Unpickler that accepts only data types produced by supported cache values."""

    def find_class(self, module: str, name: str):
        if (module, name) == ("torch.storage", "_load_from_bytes"):
            return _load_torch_storage
        if (module, name) not in _ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(f"cache pickle global is not allowed: {module}.{name}")
        return super().find_class(module, name)


def safe_pickle_load(file_obj: BinaryIO):
    """Load one cache value while rejecting arbitrary global callables."""
    return _CacheUnpickler(file_obj).load()


def safe_pickle_loads(data: bytes):
    """Bytes variant used by security and compatibility tests."""
    return safe_pickle_load(io.BytesIO(data))


__all__ = ["safe_pickle_load", "safe_pickle_loads"]
