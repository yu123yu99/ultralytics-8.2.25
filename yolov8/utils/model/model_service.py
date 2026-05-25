#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型生命周期后台服务调度器 (model_service.py)
由部署智能体维护 — 严禁修改模型结构或训练代码

职责：
  - 为 yolov8/api/server.py 提供线程安全的全局模型单例托管
  - 实现 Lazy Loading（首次请求时才加载）与 Warm-up（预热推理）策略
  - 监控显存使用，在低于配置阈值（oom_memory_threshold_gb）时自动释放闲置模型
  - 支持显式的 Hot-swap 模型热切换（不重启服务替换权重）

所有模型路径和配置参数均从 ConfigManager 读取，禁止硬编码。
"""

from __future__ import annotations

import gc
import logging
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional
from yolov8.utils.inference_config import build_inference_params

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 配置辅助
# ---------------------------------------------------------------------------

try:
    from yolov8.utils.config import ConfigManager, config as _global_cfg
except ImportError:
    _global_cfg = None


def _cfg_get(cfg: Any, key: str, default=None):
    if cfg is None:
        return default
    try:
        return cfg.get(key, default=default)
    except Exception:
        return default


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

class ModelSlotState(Enum):
    """模型槽位的生命周期状态。"""
    EMPTY = "empty"         # 未加载
    LOADING = "loading"     # 正在加载
    READY = "ready"         # 可对外服务
    WARMING_UP = "warming"  # 预热中
    SWAPPING = "swapping"   # 热切换中
    ERROR = "error"         # 加载/推理失败


@dataclass
class ModelSlot:
    """一个已注册的模型槽位，保存模型实例及其元信息。"""
    name: str                        # 逻辑名称，如 "default", "fast"
    model_path: str                  # 实际权重文件路径
    state: ModelSlotState = ModelSlotState.EMPTY
    model: Optional[Any] = None      # YOLO 模型实例
    loaded_at: Optional[float] = None
    last_used_at: Optional[float] = None
    request_count: int = 0
    error_message: Optional[str] = None
    warmup_done: bool = False
    tags: List[str] = field(default_factory=list)

    def mark_used(self) -> None:
        self.last_used_at = time.time()
        self.request_count += 1


# ---------------------------------------------------------------------------
# ModelService 核心类
# ---------------------------------------------------------------------------

class ModelService:
    """
    模型生命周期后台服务调度器（线程安全单例托管）。

    设计原则：
      1. 单例模式 — API server 启动时调用 ModelService.get_instance()，
         后续所有调用共享同一个服务对象。
      2. RLock 保护 — 所有读写操作均在可重入锁（RLock）保护下执行，
         适配 FastAPI asyncio 线程池模型。
      3. Lazy Loading — 模型首次被 get_model() 请求时才真正加载权重，
         减少 API 冷启动耗时。
      4. Warm-up 预热 — 模型加载后立即用随机噪声图推理一次，消除首请求延迟抖动。
      5. OOM 保护 — 当 GPU/CPU 可用内存低于阈值时，释放最久未使用的模型权重。

    示例::

        svc = ModelService.get_instance()
        svc.register("default", "yolov8/weights/yolov8n.pt")
        model = svc.get_model("default")
        results = model("image.jpg", verbose=False)
    """

    _instance: Optional["ModelService"] = None
    _singleton_lock = threading.Lock()

    # ------------------------------------------------------------------
    # 单例入口
    # ------------------------------------------------------------------

    @classmethod
    def get_instance(cls, cfg: Optional[Any] = None) -> "ModelService":
        """获取全局单例（线程安全）。"""
        if cls._instance is None:
            with cls._singleton_lock:
                if cls._instance is None:
                    cls._instance = cls(cfg=cfg)
        return cls._instance

    # ------------------------------------------------------------------
    # 初始化
    # ------------------------------------------------------------------

    def __init__(self, cfg: Optional[Any] = None) -> None:
        self._cfg = cfg or _global_cfg
        self._lock = threading.RLock()
        self._slots: Dict[str, ModelSlot] = {}

        # 从配置读取参数
        self._oom_threshold_gb: float = float(
            _cfg_get(self._cfg, "api.oom_memory_threshold_gb", default=1.0)
        )
        self._max_concurrent: int = int(
            _cfg_get(self._cfg, "api.max_concurrent_requests", default=4)
        )
        inference_params = build_inference_params(self._cfg or {})
        self._imgsz: int = int(inference_params["imgsz"])
        self._device: str = self._resolve_device(inference_params["device"])
        self._enable_warmup: bool = True

        logger.info(
            f"[ModelService] 初始化完成: "
            f"device={self._device}, oom_threshold={self._oom_threshold_gb}GB, "
            f"max_concurrent={self._max_concurrent}"
        )

    # ------------------------------------------------------------------
    # 注册与卸载
    # ------------------------------------------------------------------

    def register(
        self,
        name: str,
        model_path: str,
        tags: Optional[List[str]] = None,
        preload: bool = False,
    ) -> None:
        """
        注册一个模型槽位。

        Args:
            name:       逻辑名称（如 "default", "fp16"）。
            model_path: 权重文件路径。
            tags:       可选的标签列表，用于筛选。
            preload:    True 则立即异步加载（而非 Lazy Loading）。
        """
        with self._lock:
            if name in self._slots:
                logger.warning(f"[ModelService] 槽位 '{name}' 已存在，将被覆盖")
            slot = ModelSlot(
                name=name,
                model_path=model_path,
                tags=tags or [],
            )
            self._slots[name] = slot
            logger.info(f"[ModelService] 已注册模型槽位: name={name}, path={model_path}")

        if preload:
            t = threading.Thread(
                target=self._load_slot,
                args=(name,),
                daemon=True,
                name=f"ModelService-preload-{name}",
            )
            t.start()

    def unregister(self, name: str) -> bool:
        """卸载并移除模型槽位，释放显存。"""
        with self._lock:
            if name not in self._slots:
                return False
            slot = self._slots.pop(name)
            self._release_slot(slot)
            logger.info(f"[ModelService] 已卸载模型槽位: {name}")
            return True

    # ------------------------------------------------------------------
    # 获取模型
    # ------------------------------------------------------------------

    def get_model(self, name: Optional[str] = None) -> Any:
        """
        获取指定名称的 YOLO 模型实例（线程安全）。
        若模型尚未加载（Lazy），则同步加载后返回。

        Args:
            name: 槽位名称。None 则返回第一个 READY 的模型，或默认注册路径。

        Returns:
            YOLO 模型实例。

        Raises:
            RuntimeError: 没有可用的模型槽位。
            ValueError:   指定的 name 不存在。
        """
        with self._lock:
            target_name = name or self._pick_default_name()
            if target_name is None:
                raise RuntimeError("[ModelService] 没有可用的模型槽位，请先调用 register()")

            if target_name not in self._slots:
                raise ValueError(f"[ModelService] 未知模型槽位: {target_name}")

            slot = self._slots[target_name]

        # 若未加载则触发同步加载
        if slot.state in (ModelSlotState.EMPTY, ModelSlotState.ERROR):
            self._load_slot(target_name)

        # 等待加载中的槽位（最多 60 秒）
        deadline = time.time() + 60
        while True:
            with self._lock:
                slot = self._slots.get(target_name)
                if slot is None:
                    raise RuntimeError(f"[ModelService] 槽位 {target_name} 已被卸载")
                if slot.state == ModelSlotState.READY:
                    slot.mark_used()
                    return slot.model
                if slot.state == ModelSlotState.ERROR:
                    raise RuntimeError(
                        f"[ModelService] 模型 '{target_name}' 加载失败: {slot.error_message}"
                    )
            if time.time() > deadline:
                raise TimeoutError(f"[ModelService] 等待模型 '{target_name}' 加载超时")
            time.sleep(0.1)

    # ------------------------------------------------------------------
    # Hot-swap 热切换
    # ------------------------------------------------------------------

    def hot_swap(self, name: str, new_model_path: str) -> None:
        """
        在不停服的情况下替换指定槽位的模型权重。

        流程：先标记为 SWAPPING 状态（禁止新请求进入），
        待新模型加载完成后，原子切换并释放旧模型。

        Args:
            name:           要热切换的槽位名称。
            new_model_path: 新的权重文件路径。
        """
        logger.info(f"[ModelService] 热切换开始: {name} -> {new_model_path}")
        with self._lock:
            if name not in self._slots:
                raise ValueError(f"[ModelService] 热切换：槽位 '{name}' 不存在")
            old_slot = self._slots[name]
            old_slot.state = ModelSlotState.SWAPPING

        # 加载新模型
        new_model = self._do_load(new_model_path)

        with self._lock:
            slot = self._slots[name]
            old_model = slot.model
            slot.model = new_model
            slot.model_path = new_model_path
            slot.loaded_at = time.time()
            slot.warmup_done = False
            slot.state = ModelSlotState.WARMING_UP

        # 预热新模型
        if self._enable_warmup:
            self._do_warmup(new_model)

        with self._lock:
            self._slots[name].state = ModelSlotState.READY
            self._slots[name].warmup_done = True

        # 释放旧模型显存
        if old_model is not None:
            try:
                del old_model
                gc.collect()
                self._try_empty_gpu_cache()
            except Exception as exc:
                logger.warning(f"[ModelService] 释放旧模型显存失败: {exc}")

        logger.info(f"[ModelService] 热切换完成: {name} -> {new_model_path}")

    # ------------------------------------------------------------------
    # OOM 保护：释放最久未使用的模型
    # ------------------------------------------------------------------

    def check_and_evict_oom(self) -> int:
        """
        检测可用 GPU 显存，若低于阈值则释放最久未使用的模型。

        Returns:
            本次实际释放的模型数量。
        """
        available_gb = self._get_available_gpu_memory_gb()
        if available_gb >= self._oom_threshold_gb:
            return 0

        logger.warning(
            f"[ModelService] GPU 显存告警: 可用 {available_gb:.2f}GB < "
            f"阈值 {self._oom_threshold_gb}GB，开始 OOM 保护驱逐"
        )

        # 按最后使用时间升序排序（最久未用的优先释放）
        with self._lock:
            candidates = [
                slot for slot in self._slots.values()
                if slot.state == ModelSlotState.READY and slot.model is not None
            ]
        candidates.sort(key=lambda s: s.last_used_at or 0)

        evicted = 0
        for slot in candidates:
            if self._get_available_gpu_memory_gb() >= self._oom_threshold_gb:
                break
            with self._lock:
                if slot.name in self._slots and self._slots[slot.name].state == ModelSlotState.READY:
                    logger.info(f"[ModelService] OOM 驱逐: {slot.name}")
                    self._release_slot(self._slots[slot.name])
                    self._slots[slot.name].state = ModelSlotState.EMPTY
                    evicted += 1

        return evicted

    # ------------------------------------------------------------------
    # 状态查询
    # ------------------------------------------------------------------

    def status(self) -> Dict[str, Any]:
        """返回所有槽位的当前状态快照。"""
        with self._lock:
            return {
                "gpu_available_gb": self._get_available_gpu_memory_gb(),
                "oom_threshold_gb": self._oom_threshold_gb,
                "registered_slots": len(self._slots),
                "slots": {
                    name: {
                        "state": slot.state.value,
                        "model_path": slot.model_path,
                        "warmup_done": slot.warmup_done,
                        "request_count": slot.request_count,
                        "last_used_ago_sec": (
                            round(time.time() - slot.last_used_at, 1)
                            if slot.last_used_at else None
                        ),
                        "error": slot.error_message,
                    }
                    for name, slot in self._slots.items()
                },
            }

    # ------------------------------------------------------------------
    # 私有实现
    # ------------------------------------------------------------------

    def _pick_default_name(self) -> Optional[str]:
        """选择第一个 READY 的槽位；否则返回第一个已注册的槽位名称。"""
        for name, slot in self._slots.items():
            if slot.state == ModelSlotState.READY:
                return name
        if self._slots:
            return next(iter(self._slots))
        return None

    def _load_slot(self, name: str) -> None:
        """同步加载一个槽位的模型权重并做预热。"""
        with self._lock:
            if name not in self._slots:
                return
            slot = self._slots[name]
            if slot.state in (ModelSlotState.LOADING, ModelSlotState.READY, ModelSlotState.WARMING_UP):
                return
            slot.state = ModelSlotState.LOADING

        try:
            model = self._do_load(slot.model_path)
            with self._lock:
                self._slots[name].model = model
                self._slots[name].loaded_at = time.time()
                self._slots[name].state = ModelSlotState.WARMING_UP

            if self._enable_warmup:
                self._do_warmup(model)

            with self._lock:
                self._slots[name].state = ModelSlotState.READY
                self._slots[name].warmup_done = True

            logger.info(f"[ModelService] 模型加载完成: {name} ({slot.model_path})")

        except Exception as exc:
            with self._lock:
                if name in self._slots:
                    self._slots[name].state = ModelSlotState.ERROR
                    self._slots[name].error_message = str(exc)
            logger.error(f"[ModelService] 模型加载失败: {name} — {exc}")

    def _do_load(self, model_path: str) -> Any:
        """实际加载 YOLO 模型权重。"""
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        from ultralytics import YOLO
        model = YOLO(str(path))
        logger.debug(f"[ModelService] 权重已加载: {model_path}")
        return model

    def _do_warmup(self, model: Any) -> None:
        """用随机噪声图对模型执行一次预热推理，消除首请求开销。"""
        try:
            import numpy as np
            dummy = np.random.randint(0, 255, (self._imgsz, self._imgsz, 3), dtype=np.uint8)
            model(dummy, verbose=False)
            logger.debug("[ModelService] Warm-up 推理完成")
        except Exception as exc:
            logger.warning(f"[ModelService] Warm-up 推理失败（模型可能仍可用）: {exc}")

    @staticmethod
    def _release_slot(slot: ModelSlot) -> None:
        """释放槽位的模型实例并触发 GC。"""
        if slot.model is not None:
            try:
                del slot.model
                slot.model = None
                gc.collect()
                ModelService._try_empty_gpu_cache()
            except Exception as exc:
                logger.warning(f"[ModelService] 释放模型实例失败: {exc}")

    @staticmethod
    def _try_empty_gpu_cache() -> None:
        """尝试释放 PyTorch CUDA 缓存（有 GPU 时才执行）。"""
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    @staticmethod
    def _get_available_gpu_memory_gb() -> float:
        """返回当前 GPU0 可用显存（GB）；无 GPU 时返回一个大值（不触发 OOM 保护）。"""
        try:
            import torch
            if torch.cuda.is_available():
                free, _ = torch.cuda.mem_get_info(0)
                return free / (1024 ** 3)
        except Exception:
            pass
        return 99.0  # CPU 环境，不做 OOM 保护

    @staticmethod
    def _resolve_device(device_str: str) -> str:
        if device_str == "auto":
            try:
                import torch
                return "cuda:0" if torch.cuda.is_available() else "cpu"
            except ImportError:
                return "cpu"
        return device_str


# ---------------------------------------------------------------------------
# 模块级快捷函数
# ---------------------------------------------------------------------------

def get_model_service(cfg: Optional[Any] = None) -> ModelService:
    """快速获取全局 ModelService 单例。"""
    return ModelService.get_instance(cfg=cfg)


__all__ = [
    "ModelSlotState",
    "ModelSlot",
    "ModelService",
    "get_model_service",
]
