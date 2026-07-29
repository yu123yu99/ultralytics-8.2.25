#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Thread-safe, device-aware process model cache."""

from __future__ import annotations

import gc
import logging
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

logger = logging.getLogger(__name__)

ModelKey = tuple[str, str]
_FALLBACK_MAX_CACHED_MODELS = 2


def _configured_cache_limit() -> int:
    """Read and validate the shared model-cache capacity."""
    try:
        from yolov8.utils.config import get_config_manager

        config = get_config_manager()
        value = config.get(
            "model_manager.max_cached_models",
            config.get(
                "inference.model_cache_max_entries",
                _FALLBACK_MAX_CACHED_MODELS,
            ),
        )
        if isinstance(value, bool):
            raise ValueError("boolean values are not valid cache limits")
        limit = int(value)
        if limit < 1:
            raise ValueError("cache limit must be at least one")
        return limit
    except Exception as exc:
        logger.warning(
            "Invalid model_manager.max_cached_models configuration; using %s: %s",
            _FALLBACK_MAX_CACHED_MODELS,
            exc,
        )
        return _FALLBACK_MAX_CACHED_MODELS


def _normalize_model_reference(model_path: str | os.PathLike[str]) -> tuple[str, str]:
    if not isinstance(model_path, (str, os.PathLike)):
        raise TypeError("model_path must be a non-empty path or model identifier")
    source = os.fspath(model_path)
    if not isinstance(source, str):
        raise TypeError("model_path must resolve to text")
    source = source.strip()
    if not source:
        raise ValueError("model_path must not be empty")

    if "://" in source:
        return source, source
    identity = os.path.normcase(
        str(Path(source).expanduser().resolve(strict=False))
    )
    return source, identity


def _normalize_device(device: str | int | torch.device) -> str:
    if isinstance(device, bool) or device is None:
        raise TypeError("device must be a string, integer index, or torch.device")
    if isinstance(device, int):
        if device < 0:
            raise ValueError("CUDA device index must not be negative")
        return f"cuda:{device}"

    value = str(device).strip().lower()
    if not value:
        raise ValueError("device must not be empty")
    if value == "auto":
        return value
    if value in {"cuda", "gpu"}:
        return "cuda:0"
    if value.isdigit():
        return f"cuda:{int(value)}"
    if value.startswith("cuda:"):
        index_text = value.partition(":")[2]
        if not index_text.isdigit():
            raise ValueError(f"invalid CUDA device: {device}")
        return f"cuda:{int(index_text)}"
    return value


def model_cache_key(
    model_path: str | os.PathLike[str],
    device: str | int | torch.device = "auto",
) -> ModelKey:
    """Return the canonical identity used by the shared model cache."""
    _source, identity = _normalize_model_reference(model_path)
    return identity, _normalize_device(device)


class ModelManager:
    """Singleton LRU cache for heavyweight YOLO model objects."""

    _instance: ModelManager | None = None
    _instance_lock = threading.Lock()

    def __new__(cls) -> ModelManager:
        with cls._instance_lock:
            if cls._instance is None:
                instance = super().__new__(cls)
                instance._initialized = False
                instance._init_lock = threading.Lock()
                instance._pool_lock = threading.RLock()
                cls._instance = instance
            return cls._instance

    def __init__(self) -> None:
        with self._init_lock:
            if self._initialized:
                return
            self._pool: OrderedDict[ModelKey, Any] = OrderedDict()
            self._max_models = _configured_cache_limit()
            self._initialized = True

    def get_model(
        self,
        model_path: str | os.PathLike[str],
        device: str | int | torch.device = "auto",
    ) -> Any:
        """Return a cached model for the normalized model/device pair."""
        if YOLO is None:
            raise ImportError("Ultralytics package not found.")

        source, _identity = _normalize_model_reference(model_path)
        key = model_cache_key(source, device)
        normalized_device = key[1]

        with self._pool_lock:
            cached = self._pool.get(key)
            if cached is not None:
                self._pool.move_to_end(key)
                logger.info(
                    "[ModelManager] cache hit: %s (device=%s)",
                    source,
                    normalized_device,
                )
                return cached

            logger.info(
                "[ModelManager] loading model: %s (device=%s)",
                source,
                normalized_device,
            )
            try:
                model = YOLO(source)
            except Exception:
                logger.exception(
                    "[ModelManager] model construction failed: %s",
                    source,
                )
                raise

            accelerator_move = normalized_device not in {"auto", "cpu"}
            if normalized_device == "cpu":
                try:
                    model.to(normalized_device)
                except Exception:
                    logger.exception(
                        "[ModelManager] model device transfer failed: %s -> %s",
                        source,
                        normalized_device,
                    )
                    raise

            if len(self._pool) >= self._max_models:
                self._evict_oldest_locked()

            if accelerator_move:
                try:
                    model.to(normalized_device)
                except Exception:
                    logger.exception(
                        "[ModelManager] model device transfer failed: %s -> %s",
                        source,
                        normalized_device,
                    )
                    self._clear_vram()
                    raise

            self._pool[key] = model
            self._pool.move_to_end(key)
            return model

    def _evict_oldest_locked(self) -> None:
        old_key, old_model = self._pool.popitem(last=False)
        logger.warning(
            "[ModelManager] evicting least-recently-used model: %s (device=%s)",
            old_key[0],
            old_key[1],
        )
        del old_model
        self._clear_vram()

    def release_all(self) -> None:
        """Release all managed model references and reclaim accelerator caches."""
        with self._pool_lock:
            logger.info("[ModelManager] clearing shared model cache")
            self._pool.clear()
            self._clear_vram()

    def _clear_vram(self) -> None:
        gc.collect()
        if not torch.cuda.is_available():
            return
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except RuntimeError as exc:
            logger.debug("CUDA cache cleanup was unavailable: %s", exc)


model_manager = ModelManager()


__all__ = ["ModelManager", "model_cache_key", "model_manager"]
