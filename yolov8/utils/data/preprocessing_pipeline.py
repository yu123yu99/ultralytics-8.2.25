#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Configurable and cache-aware image preprocessing pipeline."""

from __future__ import annotations

import copy
import json
import logging
import marshal
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

import numpy as np

from yolov8.utils.common.filesystem_retry import (
    load_filesystem_retry_settings,
    retry_filesystem_access_error,
)
from yolov8.utils.common.hashing import create_hasher
from yolov8.utils.data.preprocessing_cache import PreprocessingCache
from yolov8.utils.data.preprocessing_operations import (
    BuiltinPreprocessingOperations,
)
from yolov8.utils.data.preprocessing_pipeline_config import (
    PreprocessingPipelineSettings,
)


@dataclass(slots=True)
class PreprocessingStep:
    """One named preprocessing operation and its immutable-at-run parameters."""

    name: str
    func: Callable[..., np.ndarray]
    params: dict[str, Any]
    enabled: bool = True


class PreprocessingPipeline:
    """Execute validated image steps with atomic, bounded result caching."""

    def __init__(
        self,
        config: Optional[dict[str, Any]] = None,
        enable_cache: bool = True,
        cache_dir: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
        config_manager: Any = None,
        settings: PreprocessingPipelineSettings | None = None,
    ) -> None:
        if settings is not None and config_manager is not None:
            raise ValueError("settings and config_manager cannot be provided together")
        if not isinstance(enable_cache, bool):
            raise TypeError("enable_cache must be a boolean")
        self.logger = logger if logger is not None else logging.getLogger(__name__)
        self.enable_cache = enable_cache
        self.settings = settings or PreprocessingPipelineSettings.from_config(
            config_manager
        )
        self._retry_settings = load_filesystem_retry_settings(config_manager)
        self._lock = threading.RLock()
        self.steps: list[PreprocessingStep] = []
        self._operations = BuiltinPreprocessingOperations(self.settings)

        self.cache_dir = self._resolve_cache_directory(cache_dir)
        self._cache = PreprocessingCache(
            self.cache_dir,
            enable_cache,
            self.settings,
            self._retry_settings,
            self.logger,
        )
        self._cache_write_lock = self._cache.lock

        self._process_count = 0
        self._successful_processes = 0
        self._failed_processes = 0
        self._total_processing_time = 0.0

        if config is not None:
            self.load_config(config)

    def _resolve_cache_directory(self, cache_dir: str | None) -> Path:
        configured = self.settings.cache_directory if cache_dir is None else cache_dir
        if not isinstance(configured, str) or not configured.strip():
            raise ValueError("cache_dir must be a non-empty path")
        if any(character in configured for character in ("\x00", "\r", "\n")):
            raise ValueError("cache_dir contains unsafe control characters")
        path = Path(configured).expanduser()
        if path.is_absolute():
            return path
        try:
            from yolov8.utils.path import get_path_helper

            return get_path_helper().base_dir / path
        except (ImportError, RuntimeError, AttributeError):
            self.logger.debug(
                "路径管理器不可用，使用当前工作目录解析预处理缓存",
                exc_info=True,
            )
            return Path.cwd() / path

    def add_step(
        self,
        name: str,
        func: Callable[..., np.ndarray],
        params: Optional[Mapping[str, Any]] = None,
        enabled: bool = True,
    ) -> None:
        step = self._validated_step(name, func, params, enabled)
        with self._lock:
            if any(existing.name == step.name for existing in self.steps):
                raise ValueError(f"duplicate preprocessing step name: {step.name}")
            if len(self.steps) >= self.settings.max_steps:
                raise ValueError(
                    f"preprocessing pipeline exceeds {self.settings.max_steps} steps"
                )
            self.steps.append(step)
        self.logger.debug("添加预处理步骤: %s", step.name)

    def _validated_step(
        self,
        name: Any,
        func: Any,
        params: Mapping[str, Any] | None,
        enabled: Any,
    ) -> PreprocessingStep:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("step name must be a non-empty string")
        if not callable(func):
            raise TypeError("step func must be callable")
        if params is not None and not isinstance(params, Mapping):
            raise TypeError("step params must be a mapping")
        if not isinstance(enabled, bool):
            raise TypeError("step enabled must be a boolean")
        copied_params = copy.deepcopy(dict(params or {}))
        self._stable_json(copied_params)
        return PreprocessingStep(name.strip(), func, copied_params, enabled)

    def remove_step(self, name: str) -> bool:
        with self._lock:
            names = list(map(lambda step: step.name, self.steps))
            if name not in names:
                self.logger.warning("预处理步骤不存在: %s", name)
                return False
            del self.steps[names.index(name)]
        self.logger.debug("移除预处理步骤: %s", name)
        return True

    def enable_step(self, name: str, enabled: bool = True) -> bool:
        if not isinstance(enabled, bool):
            raise TypeError("enabled must be a boolean")
        with self._lock:
            names = list(map(lambda step: step.name, self.steps))
            if name not in names:
                self.logger.warning("预处理步骤不存在: %s", name)
                return False
            self.steps[names.index(name)].enabled = enabled
        self.logger.debug(
            "%s预处理步骤: %s",
            "启用" if enabled else "禁用",
            name,
        )
        return True

    def _snapshot_steps(self) -> list[PreprocessingStep]:
        with self._lock:
            snapshot: list[PreprocessingStep] = []
            for step in self.steps:
                snapshot.append(
                    PreprocessingStep(
                    step.name,
                    step.func,
                    copy.deepcopy(step.params),
                    step.enabled,
                )
                )
            return snapshot

    def _get_cache_key(
        self,
        image_path: str,
        image: Optional[np.ndarray] = None,
    ) -> str:
        if not isinstance(image_path, str) or not image_path:
            raise ValueError("image_path must be a non-empty string")
        pipeline = []
        callable_payloads: list[bytes] = []
        for step in self._snapshot_steps():
            pipeline.append(
                {
                    "name": step.name,
                    "function": self._callable_name(step.func),
                    "params": step.params,
                    "enabled": step.enabled,
                }
            )
            callable_payloads.append(self._callable_payload(step.func))
        descriptor: dict[str, Any] = {
            "image_path": image_path,
            "pipeline": pipeline,
        }
        if image is not None:
            self._validate_image(image)
            descriptor["shape"] = list(image.shape)
            descriptor["dtype"] = str(image.dtype)
        hasher = create_hasher()
        hasher.update(self._stable_json(descriptor).encode("utf-8"))
        for payload in callable_payloads:
            hasher.update(payload)
        if image is not None:
            hasher.update(np.ascontiguousarray(image).tobytes(order="C"))
        return hasher.hexdigest()

    @staticmethod
    def _callable_name(func: Callable[..., Any]) -> str:
        target = getattr(func, "__func__", func)
        return (
            f"{getattr(target, '__module__', '')}."
            f"{getattr(target, '__qualname__', type(target).__qualname__)}"
        )

    def _callable_payload(self, func: Callable[..., Any]) -> bytes:
        target = getattr(func, "__func__", func)
        code = getattr(target, "__code__", None)
        closure = getattr(target, "__closure__", None) or ()
        metadata = {
            "defaults": getattr(target, "__defaults__", None),
            "keyword_defaults": getattr(target, "__kwdefaults__", None),
            "closure": [cell.cell_contents for cell in closure],
            "cache_fingerprint": getattr(func, "cache_fingerprint", None),
        }
        code_payload = marshal.dumps(code) if code is not None else b""
        return code_payload + self._stable_json(metadata).encode("utf-8")

    @staticmethod
    def _stable_json(value: Any) -> str:
        try:
            return json.dumps(
                value,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=True,
                allow_nan=False,
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("preprocessing parameters must be finite JSON data") from exc

    def _load_from_cache(self, cache_key: str) -> Optional[np.ndarray]:
        return self._cache.get(cache_key)

    def _save_to_cache(self, cache_key: str, image: np.ndarray) -> bool:
        return self._cache.save(cache_key, image)

    def _save_to_cache_locked(self, cache_key: str, image: np.ndarray) -> bool:
        if not self.enable_cache:
            return False
        with self._cache.lock:
            return self._cache._save_locked(cache_key, image)

    def process(
        self,
        image: np.ndarray,
        image_path: Optional[str] = None,
        use_cache: bool = True,
    ) -> np.ndarray:
        self._validate_image(image)
        if not isinstance(use_cache, bool):
            raise TypeError("use_cache must be a boolean")
        if image_path is not None and (
            not isinstance(image_path, str) or not image_path
        ):
            raise ValueError("image_path must be a non-empty string when provided")

        started = time.perf_counter()
        try:
            cache_key: str | None = None
            cache_requested = self.enable_cache and use_cache and image_path is not None
            if cache_requested:
                cache_key = self._get_cache_key(image_path, image)
                cached_image = self._load_from_cache(cache_key)
                if cached_image is not None:
                    self.logger.debug("从缓存加载: %s", image_path)
                    self._record_process(True, time.perf_counter() - started)
                    return cached_image

            result = image.copy()
            for step in self._snapshot_steps():
                if not step.enabled:
                    continue
                try:
                    result = step.func(result, **step.params)
                    self._validate_image(result, label=f"step {step.name} output")
                except Exception:
                    self.logger.exception("预处理步骤 %s 执行失败", step.name)
                    raise

            if cache_key is not None:
                self._save_to_cache(cache_key, result)
        except Exception:
            self._record_process(False, time.perf_counter() - started)
            raise

        self._record_process(True, time.perf_counter() - started)
        return result

    @staticmethod
    def _validate_image(image: Any, label: str = "image") -> None:
        if not isinstance(image, np.ndarray):
            raise TypeError(f"{label} must be a numpy array")
        if image.size == 0:
            raise ValueError(f"{label} must not be empty")
        if image.ndim not in {2, 3}:
            raise ValueError(f"{label} must have 2 or 3 dimensions")
        if not (
            np.issubdtype(image.dtype, np.integer)
            or np.issubdtype(image.dtype, np.floating)
        ):
            raise TypeError(f"{label} has unsupported dtype: {image.dtype}")
        if np.issubdtype(image.dtype, np.floating) and not np.isfinite(image).all():
            raise ValueError(f"{label} contains NaN or infinity")

    def _record_process(self, success: bool, elapsed: float) -> None:
        with self._lock:
            self._process_count += 1
            self._successful_processes += int(success)
            self._failed_processes += int(not success)
            self._total_processing_time += elapsed

    def load_config(
        self,
        config: Mapping[str, Any],
        function_registry: Mapping[str, Callable[..., np.ndarray]] | None = None,
    ) -> None:
        if not isinstance(config, Mapping):
            raise TypeError("config must be a mapping")
        raw_steps = config.get("steps", [])
        if isinstance(raw_steps, (str, bytes)) or not isinstance(raw_steps, Sequence):
            raise TypeError("config steps must be a sequence")
        registry = self._get_builtin_functions()
        if function_registry is not None:
            if not isinstance(function_registry, Mapping):
                raise TypeError("function_registry must be a mapping")
            for name, func in function_registry.items():
                if not isinstance(name, str) or not name or not callable(func):
                    raise ValueError("function_registry entries must be named callables")
                registry[name] = func

        loaded: list[PreprocessingStep] = []
        names: set[str] = set()
        for index, step_config in enumerate(raw_steps):
            if not isinstance(step_config, Mapping):
                raise TypeError(f"step {index} configuration must be a mapping")
            if "name" not in step_config:
                raise ValueError(f"step {index} is missing name")
            name = step_config["name"]
            func_name = step_config.get("func", name)
            if not isinstance(func_name, str) or not func_name:
                raise ValueError(f"step {index} func must be a non-empty string")
            func = registry.get(func_name)
            if func is None:
                self.logger.warning("未知的预处理函数: %s，跳过", func_name)
                continue
            step = self._validated_step(
                name,
                func,
                step_config.get("params", {}),
                step_config.get("enabled", True),
            )
            if step.name in names:
                raise ValueError(f"duplicate preprocessing step name: {step.name}")
            names.add(step.name)
            loaded.append(step)
        if len(loaded) > self.settings.max_steps:
            raise ValueError(
                f"preprocessing pipeline exceeds {self.settings.max_steps} steps"
            )
        with self._lock:
            self.steps = loaded
        self.logger.info("从配置加载了 %d 个预处理步骤", len(loaded))

    def load_config_file(
        self,
        config_path: str | Path,
        function_registry: Mapping[str, Callable[..., np.ndarray]] | None = None,
    ) -> None:
        path = Path(config_path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"failed to load preprocessing config: {path}: {exc}") from exc
        self.load_config(data, function_registry=function_registry)

    def save_config(self, config_path: str | Path) -> None:
        builtins = {
            self._callable_identity(func): name
            for name, func in self._get_builtin_functions().items()
        }
        config = {"steps": []}
        for step in self._snapshot_steps():
            identity = self._callable_identity(step.func)
            function_name = builtins.get(identity)
            if function_name is None:
                function_name = getattr(
                    getattr(step.func, "__func__", step.func),
                    "__name__",
                    self._callable_name(step.func),
                )
            config["steps"].append(
                {
                    "name": step.name,
                    "func": function_name,
                    "params": step.params,
                    "enabled": step.enabled,
                }
            )
        payload = json.dumps(
            config,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

        target = Path(config_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
        try:
            retry_filesystem_access_error(
                lambda: temporary.write_text(payload, encoding="utf-8"),
                self._retry_settings,
            )
            retry_filesystem_access_error(
                lambda: temporary.replace(target),
                self._retry_settings,
            )
        finally:
            if temporary.exists():
                try:
                    retry_filesystem_access_error(
                        temporary.unlink,
                        self._retry_settings,
                    )
                except OSError:
                    self.logger.warning(
                        "清理预处理配置临时文件失败: %s",
                        temporary,
                        exc_info=True,
                    )
        self.logger.info("配置已保存到: %s", config_path)

    @staticmethod
    def _callable_identity(func: Callable[..., Any]) -> Any:
        return getattr(func, "__func__", func)

    def get_statistics(self) -> dict[str, Any]:
        cache_stats = self._cache.get_statistics()
        with self._lock:
            total = self._process_count
            enabled_steps = sum(1 for step in self.steps if step.enabled)
            statistics = {
                "total_processes": total,
                "successful_processes": self._successful_processes,
                "failed_processes": self._failed_processes,
                "total_processing_time": self._total_processing_time,
                "average_processing_time": (
                    self._total_processing_time / total if total else 0.0
                ),
                "steps_count": len(self.steps),
                "enabled_steps": enabled_steps,
            }
        statistics.update(cache_stats)
        attempts = cache_stats["cache_hits"] + cache_stats["cache_misses"]
        statistics["cache_hit_rate"] = (
            cache_stats["cache_hits"] / attempts if attempts else 0.0
        )
        return statistics

    def reset_statistics(self) -> None:
        with self._lock:
            self._process_count = 0
            self._successful_processes = 0
            self._failed_processes = 0
            self._total_processing_time = 0.0
        self._cache.reset_statistics()
        self.logger.info("预处理管道统计信息已重置。")

    def clear_cache(self) -> int:
        return self._cache.clear()

    def prune_cache(self) -> int:
        return self._cache.prune()

    def __enter__(self) -> "PreprocessingPipeline":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self.logger.info("预处理管道退出。")
        return False

    def _get_builtin_functions(self) -> dict[str, Callable[..., np.ndarray]]:
        return {
            "resize": self._resize,
            "normalize": self._normalize,
            "grayscale": self._grayscale,
            "blur": self._blur,
            "sharpen": self._sharpen,
            "brightness": self._adjust_brightness,
            "contrast": self._adjust_contrast,
            "crop": self._crop,
            "flip": self._flip,
            "rotate": self._rotate,
        }

    def _resize(self, image: np.ndarray, **kwargs: Any) -> np.ndarray:
        return self._operations.resize(image, **kwargs)

    def _normalize(self, image: np.ndarray, **kwargs: Any) -> np.ndarray:
        return self._operations.normalize(image, **kwargs)

    def _grayscale(self, image: np.ndarray, **kwargs: Any) -> np.ndarray:
        return self._operations.grayscale(image, **kwargs)

    def _blur(self, image: np.ndarray, **kwargs: Any) -> np.ndarray:
        return self._operations.blur(image, **kwargs)

    def _sharpen(self, image: np.ndarray, **kwargs: Any) -> np.ndarray:
        return self._operations.sharpen(image, **kwargs)

    def _adjust_brightness(self, image: np.ndarray, **kwargs: Any) -> np.ndarray:
        return self._operations.adjust_brightness(image, **kwargs)

    def _adjust_contrast(self, image: np.ndarray, **kwargs: Any) -> np.ndarray:
        return self._operations.adjust_contrast(image, **kwargs)

    def _crop(self, image: np.ndarray, **kwargs: Any) -> np.ndarray:
        return self._operations.crop(image, **kwargs)

    def _flip(self, image: np.ndarray, **kwargs: Any) -> np.ndarray:
        return self._operations.flip(image, **kwargs)

    def _rotate(self, image: np.ndarray, **kwargs: Any) -> np.ndarray:
        return self._operations.rotate(image, **kwargs)


def create_preprocessing_pipeline(
    config: Optional[dict[str, Any]] = None,
    enable_cache: bool = True,
    cache_dir: Optional[str] = None,
    logger: Optional[logging.Logger] = None,
    config_manager: Any = None,
    settings: PreprocessingPipelineSettings | None = None,
) -> PreprocessingPipeline:
    """Create a configured preprocessing pipeline."""
    return PreprocessingPipeline(
        config=config,
        enable_cache=enable_cache,
        cache_dir=cache_dir,
        logger=logger,
        config_manager=config_manager,
        settings=settings,
    )


__all__ = [
    "PreprocessingPipeline",
    "PreprocessingPipelineSettings",
    "PreprocessingStep",
    "create_preprocessing_pipeline",
]
