#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统一模型工具集 (Consolidated Model Utilities)
整合自:
- model_loader.py
- model_preloader.py
- unified_model_manager.py
- model_health_checker.py
"""

import time
import threading
import logging
from pathlib import Path
from typing import Optional, Dict, List, Any
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

from yolov8.utils.common.error_management import (
    safe_import,
    handle_model_errors,
)

logger = logging.getLogger(__name__)

# --- 1. 数据结构 ---


class ModelState(Enum):
    UNLOADED = "unloaded"
    LOADING = "loading"
    LOADED = "loaded"
    ERROR = "error"
    UPDATING = "updating"


class HealthStatus(Enum):
    HEALTHY = "healthy"
    WARNING = "warning"
    CRITICAL = "critical"
    UNKNOWN = "unknown"


@dataclass
class ModelMetadata:
    model_id: str
    model_path: str
    version: str
    created_at: datetime
    size_mb: float
    accuracy: Optional[float] = None
    inference_time_ms: Optional[float] = None
    tags: List[str] = field(default_factory=list)


@dataclass
class ModelPerformanceMetrics:
    map50: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None
    fps: Optional[float] = None
    inference_time: Optional[float] = None
    memory_usage_mb: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}


@dataclass
class ModelLoadResult:
    model: Any
    source: str  # path / cache / name


# --- 2. 核心加载器 (ModelLoader) ---


class ModelLoader:
    """统一模型加载器"""

    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger(__name__)
        self._cache = {}
        self._lock = threading.RLock()

        ultralytics = safe_import("ultralytics")
        self._YOLO = getattr(ultralytics, "YOLO", None) if ultralytics else None

    @handle_model_errors
    def load(self, weights: str, use_cache: bool = True, **kwargs) -> Any:
        with self._lock:
            if use_cache and weights in self._cache:
                return self._cache[weights]

            if self._YOLO is None:
                raise ImportError("ultralytics.YOLO 不可用")

            # 过滤不支持的 kwargs
            yolo_kwargs = {
                k: v for k, v in kwargs.items() if k not in ["logger", "config"]
            }
            model = self._YOLO(weights, **yolo_kwargs)

            if use_cache:
                self._cache[weights] = model
            return model


# --- 3. 预加载器 (ModelPreloader) ---


class ModelPreloader:
    """模型异步预加载器"""

    def __init__(self, loader: ModelLoader):
        self.loader = loader
        self._models = {}
        self._statuses = {}
        self._lock = threading.Lock()

    def preload(self, key: str, path: str):
        with self._lock:
            if key in self._statuses and self._statuses[key] in ["loading", "loaded"]:
                return
            self._statuses[key] = "loading"

        def _target():
            try:
                model = self.loader.load(path)
                with self._lock:
                    self._models[key] = model
                    self._statuses[key] = "loaded"
            except Exception as e:
                with self._lock:
                    self._statuses[key] = "error"
                logger.warning(f"预加载 {key} 失败: {e}")

        threading.Thread(target=_target, daemon=True).start()


# --- 4. 管理器 (UnifiedModelManager) ---


class UnifiedModelManager:
    """模型生命周期与健康管理器"""

    def __init__(
        self, loader: Optional[ModelLoader] = None, config_manager=None, logger=None
    ):
        self.loader = loader if loader else _loader
        self.config = config_manager
        self.logger = logger or logging.getLogger(__name__)

        self._model_metadata = {}
        self._model_cache = {}
        self._performance_history = {}

        self.cache_size = 3
        self.enable_preloading = True
        self.enable_monitoring = True

        self._stats = {
            "models_loaded": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "total_load_time": 0.0,
            "performance_checks": 0,
        }

    def load_model(self, model_path: str) -> Any:
        start_t = time.time()
        model_id = Path(model_path).stem
        if model_id in self._model_cache:
            self._stats["cache_hits"] += 1
            return self._model_cache[model_id]

        self._stats["cache_misses"] += 1
        model = self.loader.load(model_path, use_cache=True)
        dt = time.time() - start_t

        self._stats["models_loaded"] += 1
        self._stats["total_load_time"] += dt

        # 保存 Metadata 与 Cache
        self._model_cache[model_id] = model
        self._model_metadata[model_id] = ModelMetadata(
            model_id=model_id,
            model_path=model_path,
            version="1.0",
            created_at=datetime.now(),
            size_mb=Path(model_path).stat().st_size / (1024 * 1024)
            if Path(model_path).exists()
            else 0.0,
            inference_time_ms=0.0,
        )
        return model

    def _remove_from_cache(self, model_id: str):
        if model_id in self._model_cache:
            del self._model_cache[model_id]
            if model_id in self.loader._cache:
                m_path = self._model_metadata[model_id].model_path
                if m_path in self.loader._cache:
                    del self.loader._cache[m_path]

    def health_check(self, model_id: str) -> Dict[str, Any]:
        self._stats["performance_checks"] += 1
        if model_id not in self._model_cache:
            return {"status": "unloaded", "issues": ["Model not loaded in memory"]}

        return {"status": "healthy", "issues": []}


# --- 5. 全局实例与快捷函数 ---

_loader = ModelLoader()
_preloader = ModelPreloader(_loader)
_manager = UnifiedModelManager(_loader)


def get_model_loader():
    return _loader


def get_model_preloader():
    return _preloader


def get_model_manager():
    return _manager


def load_model(weights: str, **kwargs):
    return _loader.load(weights, **kwargs)


__all__ = [
    "ModelState",
    "HealthStatus",
    "ModelMetadata",
    "ModelPerformanceMetrics",
    "ModelLoader",
    "ModelPreloader",
    "UnifiedModelManager",
    "get_model_loader",
    "get_model_preloader",
    "get_model_manager",
    "load_model",
]
