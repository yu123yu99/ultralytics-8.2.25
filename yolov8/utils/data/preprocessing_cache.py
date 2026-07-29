"""Bounded, atomic NumPy cache for preprocessing outputs."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from yolov8.utils.common.filesystem_retry import retry_filesystem_access_error
from yolov8.utils.data.preprocessing_pipeline_config import (
    PreprocessingPipelineSettings,
)


class PreprocessingCache:
    """Persist array outputs atomically and keep cache growth bounded."""

    def __init__(
        self,
        directory: Path,
        enabled: bool,
        settings: PreprocessingPipelineSettings,
        retry_settings: Any,
        logger: logging.Logger,
    ) -> None:
        self.directory = directory
        self.enabled = enabled
        self.settings = settings
        self.retry_settings = retry_settings
        self.logger = logger
        self.lock = threading.RLock()
        self._hits = 0
        self._misses = 0
        self._read_failures = 0
        self._write_failures = 0
        self._writes = 0
        self._evictions = 0
        if enabled:
            self.directory.mkdir(parents=True, exist_ok=True)

    def get(self, cache_key: str) -> np.ndarray | None:
        if not self.enabled:
            return None
        cache_file = self.directory / f"{cache_key}.npy"
        with self.lock:
            if not cache_file.is_file():
                self._misses += 1
                return None
            try:
                if self._is_expired(cache_file):
                    if self._remove(cache_file):
                        self._evictions += 1
                    self._misses += 1
                    return None
                image = np.load(str(cache_file), allow_pickle=False)
                self._validate_image(image)
            except Exception as exc:
                self._read_failures += 1
                self._misses += 1
                self.logger.warning("加载预处理缓存失败: %s", exc)
                if self._remove(cache_file):
                    self._evictions += 1
                return None
            self._hits += 1
            return image

    def save(self, cache_key: str, image: np.ndarray) -> bool:
        if not self.enabled:
            return False
        self._validate_image(image)
        with self.lock:
            return self._save_locked(cache_key, image)

    def _save_locked(self, cache_key: str, image: np.ndarray) -> bool:
        cache_file = self.directory / f"{cache_key}.npy"
        temporary = self.directory / f".{cache_key}.{uuid4().hex}.tmp.npy"
        success = False
        try:
            retry_filesystem_access_error(
                lambda: self.directory.mkdir(parents=True, exist_ok=True),
                self.retry_settings,
            )
            retry_filesystem_access_error(
                lambda: np.save(str(temporary), image, allow_pickle=False),
                self.retry_settings,
            )
            retry_filesystem_access_error(
                lambda: temporary.replace(cache_file),
                self.retry_settings,
            )
            self._writes += 1
            if self._writes % self.settings.cleanup_interval_writes == 0:
                self.prune()
            success = True
        except Exception as exc:
            self._write_failures += 1
            self.logger.warning("保存预处理缓存失败: %s", exc)
        if temporary.exists():
            self._remove(temporary)
        return success

    def prune(self) -> int:
        if not self.enabled:
            return 0
        with self.lock:
            removed = self._remove_stale_temporaries()
            entries: list[tuple[Path, int, float]] = []
            for cache_file in self.directory.glob("*.npy"):
                try:
                    stat = cache_file.stat()
                except OSError:
                    self.logger.warning(
                        "读取预处理缓存元数据失败: %s",
                        cache_file,
                        exc_info=True,
                    )
                    continue
                if self._expired_at(stat.st_mtime):
                    if self._remove(cache_file):
                        removed += 1
                    continue
                entries.append((cache_file, stat.st_size, stat.st_mtime))

            entries.sort(key=lambda item: (item[2], item[0].name))
            total_bytes = sum(item[1] for item in entries)
            while (
                len(entries) > self.settings.max_cache_entries
                or total_bytes > self.settings.max_cache_bytes
            ):
                cache_file, size, _ = entries.pop(0)
                if self._remove(cache_file):
                    removed += 1
                    total_bytes -= size
            self._evictions += removed
            return removed

    def clear(self) -> int:
        if not self.enabled or not self.directory.exists():
            return 0
        removed = 0
        with self.lock:
            candidates = list(self.directory.glob("*.npy"))
            candidates.extend(self.directory.glob(".*.tmp.npy"))
            removed = sum(map(self._remove, candidates))
            self._evictions += removed
        return removed

    def get_statistics(self) -> dict[str, int]:
        with self.lock:
            return {
                "cache_hits": self._hits,
                "cache_misses": self._misses,
                "cache_read_failures": self._read_failures,
                "cache_write_failures": self._write_failures,
                "cache_writes": self._writes,
                "cache_evictions": self._evictions,
            }

    def reset_statistics(self) -> None:
        with self.lock:
            self._hits = 0
            self._misses = 0
            self._read_failures = 0
            self._write_failures = 0
            self._writes = 0
            self._evictions = 0

    def _is_expired(self, path: Path) -> bool:
        return self._expired_at(path.stat().st_mtime)

    @staticmethod
    def _validate_image(image: Any) -> None:
        if not isinstance(image, np.ndarray) or image.size == 0:
            raise ValueError("cache image must be a non-empty numpy array")
        if image.ndim not in {2, 3}:
            raise ValueError("cache image must have 2 or 3 dimensions")
        if not (
            np.issubdtype(image.dtype, np.integer)
            or np.issubdtype(image.dtype, np.floating)
        ):
            raise TypeError(f"cache image has unsupported dtype: {image.dtype}")
        if np.issubdtype(image.dtype, np.floating) and not np.isfinite(image).all():
            raise ValueError("cache image contains NaN or infinity")

    def _expired_at(self, modified_time: float) -> bool:
        return time.time() - modified_time > self.settings.cache_ttl_seconds

    def _remove_stale_temporaries(self) -> int:
        removed = 0
        for temporary in self.directory.glob(".*.tmp.npy"):
            try:
                expired = self._is_expired(temporary)
            except OSError:
                self.logger.warning(
                    "读取预处理缓存临时文件失败: %s",
                    temporary,
                    exc_info=True,
                )
                continue
            if expired and self._remove(temporary):
                removed += 1
        return removed

    def _remove(self, path: Path) -> bool:
        try:
            retry_filesystem_access_error(
                lambda: path.unlink(missing_ok=True),
                self.retry_settings,
            )
            return True
        except OSError:
            self.logger.warning(
                "删除预处理缓存文件失败: %s",
                path,
                exc_info=True,
            )
            return False


__all__ = ["PreprocessingCache"]
