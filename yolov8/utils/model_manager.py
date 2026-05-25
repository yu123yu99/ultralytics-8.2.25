#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
【统一模型与显存管理器 - Global Model Pool】
解决多个 GUI 对话框同时加载重型模型导致 CUDA OOM 的恶疾。
采用单例缓存 + 自动 LRU 淘汰机制。
"""

import gc
import torch
import logging
import threading
from typing import Dict, Any

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

logger = logging.getLogger(__name__)

class ModelManager:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(ModelManager, cls).__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self):
        if self._initialized: return
        self._initialized = True
        self._pool: Dict[str, Any] = {}
        self._max_models = 2 # 工业工作站通常限制 2 个重型模型驻留

    def get_model(self, model_path: str, device: str = "auto") -> Any:
        """从池中获取模型，若不存在则智能加载"""
        if YOLO is None:
            raise ImportError("Ultralytics package not found.")
            
        with self._lock:
            if model_path in self._pool:
                logger.info(f"[ModelManager] 命中缓存模型: {model_path}")
                return self._pool[model_path]

            # 检查显存压力，执行 LRU 策略
            if len(self._pool) >= self._max_models:
                # 简单 LRU：弹出一个旧模型
                old_key = next(iter(self._pool))
                logger.warning(f"[ModelManager] 显存预紧! 正在卸载旧模型以腾出空间: {old_key}")
                del self._pool[old_key]
                self._clear_vram()

            try:
                logger.info(f"[ModelManager] 正在冷启动加载模型: {model_path} (Device: {device})")
                model = YOLO(model_path)
                if device != "auto":
                    model.to(device)
                
                self._pool[model_path] = model
                return model
            except Exception as e:
                logger.error(f"[ModelManager] 模型载入失败: {e}")
                raise

    def release_all(self):
        """强制清空所有模型，用于深度清理"""
        with self._lock:
            logger.info("[ModelManager] 正在清空全局模型池...")
            self._pool.clear()
            self._clear_vram()

    def _clear_vram(self):
        """物理层级的显存回收逻辑"""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            logger.info("[ModelManager] 已触发 CUDA 显存强制回收 (Empty Cache)")

# 全局访问入口
model_manager = ModelManager()
