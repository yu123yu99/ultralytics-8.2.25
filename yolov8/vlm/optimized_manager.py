#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
优化后的 VLM 管理器 (V2)
集成了量化、缓存和真正支持 GPU 并推的批处理优化
"""

import sys
import logging
import math
from pathlib import Path
from typing import Any, List, Union, Optional

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from .vlm_manager import VLMManager
from .optimizations import ModelQuantizer, ResultCache, BatchOptimizer
from .batch_optimizer import GPUBatchOptimizer
from .warmup import ModelWarmer, AutoWarmer

logger = logging.getLogger(__name__)


def _positive_int(value: Any, default: int) -> int:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    number = int(number)
    return number if number > 0 else default


class OptimizedVLMManager(VLMManager):
    """
    深度优化后的 VLM 管理中心
    承担了资源调度、缓存决策和批处理分发职责
    """
    
    def __init__(
        self,
        backend: str = 'auto',
        model_path: Optional[str] = None,
        use_quantization: bool = False,
        quantization_bits: int = 8,
        use_cache: bool = True,
        cache_dir: Optional[str] = None,
        batch_size: int = 8,
        warmup_on_init: bool = False,
        warmup_iterations: int = 3,
        **kwargs
    ):
        # 1. 设置优化参数 (父类初始化前需缓存，以便父类 load_model 时可能用到)
        self.use_quantization = use_quantization
        self.quantization_bits = _positive_int(quantization_bits, 8)
        self.use_cache = use_cache
        self.batch_size = _positive_int(batch_size, 8)
        self.backend_type = str(backend or "auto").strip().lower() or "auto"
        
        # 2. 初始化核心组件
        self.cache = ResultCache(cache_dir=cache_dir) if use_cache else None
        self.batch_optimizer = BatchOptimizer(batch_size=self.batch_size)
        self.gpu_optimizer = GPUBatchOptimizer()
        self.warmer = AutoWarmer(warmup_on_init=warmup_on_init)
        
        # 🚀 3. 强化显存清理：在加载新模型前清空旧残留
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        # 4. 单次父类初始化 (解决重复加载 Bug)
        super().__init__(backend=backend, model_path=model_path, **kwargs)
        
        # 4. 执行预热
        if warmup_on_init:
            logger.info(f"正在进行 VLM 预热 ({warmup_iterations} 轮)...")
            self.warmer.warmup(self, iterations=warmup_iterations)

    def _load_model_with_quantization(self):
        """覆盖该方法以支持量化加载路径"""
        if not self.use_quantization:
            return None
        
        logger.info(f"⚡ 使用 {self.quantization_bits}-bit 量化技术加载 VLM 权重...")
        
        if self.quantization_bits == 4:
            return ModelQuantizer.load_4bit_model(self.model_path)
        elif self.quantization_bits == 8:
            return ModelQuantizer.load_8bit_model(self.model_path)
        return None

    def _cache_model_key(self) -> str:
        backend_name = getattr(self.backend, "api_type", None)
        if backend_name is None:
            backend_name = getattr(self, "backend_type", "local")
        backend_name = str(backend_name).strip().lower()
        return backend_name or "local"

    def analyze(self, image_path: str, prompt: str, use_cache: bool = None) -> str:
        """带缓存感知的图像分析接口"""
        should_use_cache = use_cache if use_cache is not None else self.use_cache
        cache_model = self._cache_model_key()
        
        if should_use_cache and self.cache:
            cached = self.cache.get(image_path, prompt, cache_model)
            if cached:
                return cached
        
        # 调用基类推理
        result = super().analyze(image_path, prompt)
        
        if should_use_cache and self.cache:
            self.cache.set(image_path, prompt, result, cache_model)
        
        return result

    def analyze_batch(
        self,
        images: list,
        prompts: list,
        use_cache: bool = None,
        show_progress: bool = True
    ) -> list:
        """
        高可用批处理推理 (支持 GPU 真正并推)
        逻辑：
        1. 检查全量缓存。
        2. 将未命中的项按 batch_size 进行切片。
        3. 尝试调用后端的原生 _inference_batch 以利用 GPU 并行性。
        """
        should_use_cache = use_cache if use_cache is not None else self.use_cache
        images, prompts = self._normalize_batch_inputs(images, prompts)
        cache_model = self._cache_model_key()
        
        final_results = [None] * len(images)
        uncached_indices = []
        
        # 提取有效项
        for i, (img, prompt) in enumerate(zip(images, prompts)):
            if should_use_cache and self.cache:
                cached = self.cache.get(img, prompt, cache_model)
                if cached:
                    final_results[i] = cached
                    continue
            uncached_indices.append(i)

        if not uncached_indices:
            return final_results

        # 🚀 深度优化：根据显存动态调整 Batch 大小
        optimized_batch_size = self.gpu_optimizer.optimize_for_gpu(
            batch_size=self.batch_size, 
            image_size=(640, 640) # 假设默认大小
        )
        optimized_batch_size = _positive_int(optimized_batch_size, self.batch_size)
        if optimized_batch_size != self.batch_size:
            logger.info(f"VLM: 显存资源受限，动态调整 Batch 大小 {self.batch_size} -> {optimized_batch_size}")
        
        # 🚀 异步并行图像预处理 (优化 CPU 瓶颈)
        from concurrent.futures import ThreadPoolExecutor
        
        def preprocess_image(img_path):
            # 模拟后端预处理逻辑
            if hasattr(self.backend, 'preprocess'):
                return self.backend.preprocess(img_path)
            return img_path # fallback

        # 批处理循环
        total_uncached = len(uncached_indices)
        for i in range(0, total_uncached, optimized_batch_size):
            current_indices = uncached_indices[i : i + optimized_batch_size]
            batch_imgs = [images[idx] for idx in current_indices]
            batch_pts = [prompts[idx] for idx in current_indices]
            
            # 使用线程池加速预处理
            with ThreadPoolExecutor(max_workers=min(len(batch_imgs), 8)) as executor:
                processed_imgs = list(executor.map(preprocess_image, batch_imgs))
            
            # 使用后端的原生高性能接口
            batch_res = self.backend.analyze_batch(processed_imgs, batch_pts)
            if len(batch_res) != len(current_indices):
                raise RuntimeError(
                    "VLM optimized batch returned "
                    f"{len(batch_res)} responses for {len(current_indices)} requests"
                )
            
            # 回填缓存与结果
            for idx, res in zip(current_indices, batch_res):
                final_results[idx] = res
                if should_use_cache and self.cache:
                    self.cache.set(images[idx], prompts[idx], res, cache_model)

        # ✅ 资源回收：提示 GPU 释放缓存
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return final_results

    def get_cache_stats(self):
        return self.cache.get_stats() if self.cache else None

    def clear_cache(self):
        if self.cache:
            self.cache.clear()
