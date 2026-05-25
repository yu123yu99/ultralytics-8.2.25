#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
预处理管道模块
支持自定义预处理步骤，配置化管道，预处理结果缓存
"""

import cv2
import numpy as np
import logging
from typing import Dict, List, Optional, Callable, Any, Tuple
from pathlib import Path
from dataclasses import dataclass
import json
import hashlib
import pickle


@dataclass
class PreprocessingStep:
    """预处理步骤"""

    name: str
    func: Callable
    params: Dict[str, Any]
    enabled: bool = True


class PreprocessingPipeline:
    """
    预处理管道
    支持自定义预处理步骤的配置和执行
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        enable_cache: bool = True,
        cache_dir: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
    ):
        """
        初始化预处理管道

        Args:
            config: 管道配置字典
            enable_cache: 是否启用缓存
            cache_dir: 缓存目录
            logger: 日志记录器
        """
        self.logger = logger or logging.getLogger(__name__)
        self.enable_cache = enable_cache

        if cache_dir:
            self.cache_dir = Path(cache_dir)
        else:
            try:
                from yolov8.utils.path import get_path_helper
                self.cache_dir = get_path_helper().base_dir / "temp/preprocessing_cache"
            except ImportError:
                self.cache_dir = Path("temp/preprocessing_cache")

        if self.enable_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        # 预处理步骤列表
        self.steps: List[PreprocessingStep] = []

        # ✅ 新增：处理统计
        self._process_count = 0
        self._cache_hits = 0
        self._cache_misses = 0
        self._total_processing_time = 0.0

        # 加载配置
        if config:
            self.load_config(config)

    def add_step(self, name: str, func: Callable, params: Optional[Dict[str, Any]] = None, enabled: bool = True):
        """
        添加预处理步骤

        Args:
            name: 步骤名称
            func: 处理函数
            params: 参数字典
            enabled: 是否启用
        """
        step = PreprocessingStep(name=name, func=func, params=params or {}, enabled=enabled)
        self.steps.append(step)
        self.logger.debug(f"添加预处理步骤: {name}")

    def remove_step(self, name: str):
        """移除预处理步骤"""
        self.steps = [s for s in self.steps if s.name != name]
        self.logger.debug(f"移除预处理步骤: {name}")

    def enable_step(self, name: str, enabled: bool = True):
        """启用/禁用预处理步骤"""
        for step in self.steps:
            if step.name == name:
                step.enabled = enabled
                self.logger.debug(f"{'启用' if enabled else '禁用'}预处理步骤: {name}")
                return
        self.logger.warning(f"预处理步骤不存在: {name}")

    def _get_cache_key(self, image_path: str) -> str:
        """生成缓存键"""
        # 使用图像路径和管道配置生成唯一键
        config_str = json.dumps(
            [{"name": s.name, "params": s.params, "enabled": s.enabled} for s in self.steps], sort_keys=True
        )

        key_str = f"{image_path}_{config_str}"
        return hashlib.md5(key_str.encode()).hexdigest()

    def _load_from_cache(self, cache_key: str) -> Optional[np.ndarray]:
        """从缓存加载"""
        if not self.enable_cache:
            return None

        cache_file = self.cache_dir / f"{cache_key}.npy"
        if cache_file.exists():
            try:
                return np.load(str(cache_file), allow_pickle=False)
            except Exception as e:
                self.logger.warning(f"加载缓存失败: {e}")
        return None

    def _save_to_cache(self, cache_key: str, image: np.ndarray):
        """保存到缓存 (加入防并发崩溃与损坏写入保护)"""
        if not self.enable_cache:
            return

        cache_file = self.cache_dir / f"{cache_key}.npy"
        temp_file = self.cache_dir / f"{cache_key}_tmp.npy"
        
        try:
            # 🚀 提升：原子化写入防并发写入一半中止导致数据永久毁坏
            np.save(str(temp_file), image)
            temp_file.replace(cache_file)
        except Exception as e:
            self.logger.warning(f"保存缓存失败: {e}")
            if temp_file.exists():
                try: temp_file.unlink()
                except Exception: pass

    def process(self, image: np.ndarray, image_path: Optional[str] = None, use_cache: bool = True) -> np.ndarray:
        """
        处理图像

        Args:
            image: 输入图像
            image_path: 图像路径（用于缓存）
            use_cache: 是否使用缓存

        Returns:
            处理后的图像
        """
        import time

        start_time = time.time()

        # 检查缓存
        if use_cache and image_path:
            cache_key = self._get_cache_key(image_path)
            cached_image = self._load_from_cache(cache_key)
            if cached_image is not None:
                self.logger.debug(f"从缓存加载: {image_path}")
                self._cache_hits += 1
                self._process_count += 1
                return cached_image
            self._cache_misses += 1

        # 执行预处理步骤
        result = image.copy()
        for step in self.steps:
            if not step.enabled:
                continue

            try:
                result = step.func(result, **step.params)
            except Exception as e:
                self.logger.error(f"预处理步骤 {step.name} 执行失败: {e}")
                raise

        # 保存到缓存
        if use_cache and image_path:
            cache_key = self._get_cache_key(image_path)
            self._save_to_cache(cache_key, result)

        # 更新统计
        self._process_count += 1
        self._total_processing_time += time.time() - start_time

        return result

    def load_config(self, config: Dict[str, Any]):
        """
        从配置加载管道

        Args:
            config: 配置字典
        """
        self.steps.clear()

        # 注册内置预处理函数
        builtin_funcs = self._get_builtin_functions()

        for step_config in config.get("steps", []):
            name = step_config["name"]
            func_name = step_config.get("func", name)
            params = step_config.get("params", {})
            enabled = step_config.get("enabled", True)

            # 获取处理函数
            if func_name in builtin_funcs:
                func = builtin_funcs[func_name]
            else:
                self.logger.warning(f"未知的预处理函数: {func_name}，跳过")
                continue

            self.add_step(name, func, params, enabled)

        self.logger.info(f"从配置加载了 {len(self.steps)} 个预处理步骤")

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取预处理统计信息（增强版：新增功能）

        Returns:
            统计字典
        """
        stats = {
            "total_processes": self._process_count,
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "total_processing_time": self._total_processing_time,
            "average_processing_time": (
                self._total_processing_time / self._process_count if self._process_count > 0 else 0.0
            ),
            "cache_hit_rate": (
                self._cache_hits / (self._cache_hits + self._cache_misses)
                if (self._cache_hits + self._cache_misses) > 0
                else 0.0
            ),
            "steps_count": len(self.steps),
            "enabled_steps": sum(1 for s in self.steps if s.enabled),
        }
        return stats

    def __enter__(self):
        """上下文管理器入口（增强版：新增功能）"""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """上下文管理器出口（增强版：新增功能）"""
        if self.logger:
            self.logger.info("预处理管道退出。")
        return False

    def reset_statistics(self):
        """重置统计信息（增强版：新增功能）"""
        self._process_count = 0
        self._cache_hits = 0
        self._cache_misses = 0
        self._total_processing_time = 0.0
        self.logger.info("预处理管道统计信息已重置。")

    def save_config(self, config_path: str):
        """保存配置到文件"""
        config = {
            "steps": [
                {
                    "name": s.name,
                    "func": s.func.__name__ if hasattr(s.func, "__name__") else str(s.func),
                    "params": s.params,
                    "enabled": s.enabled,
                }
                for s in self.steps
            ]
        }

        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)

        self.logger.info(f"配置已保存到: {config_path}")

    def _get_builtin_functions(self) -> Dict[str, Callable]:
        """获取内置预处理函数"""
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

    # 内置预处理函数
    @staticmethod
    def _resize(image: np.ndarray, width: int = 640, height: int = 640, **kwargs) -> np.ndarray:
        """调整大小"""
        return cv2.resize(image, (width, height))

    @staticmethod
    def _normalize(image: np.ndarray, mean: List[float] = None, std: List[float] = None, **kwargs) -> np.ndarray:
        """归一化"""
        if mean is None:
            mean = [0.485, 0.456, 0.406]
        if std is None:
            std = [0.229, 0.224, 0.225]

        image = image.astype(np.float32) / 255.0
        image = (image - np.array(mean)) / np.array(std)
        return (image * 255).astype(np.uint8)

    @staticmethod
    def _grayscale(image: np.ndarray, **kwargs) -> np.ndarray:
        """转灰度"""
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image

    @staticmethod
    def _blur(image: np.ndarray, kernel_size: int = 5, **kwargs) -> np.ndarray:
        """模糊"""
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)

    @staticmethod
    def _sharpen(image: np.ndarray, **kwargs) -> np.ndarray:
        """锐化"""
        kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
        return cv2.filter2D(image, -1, kernel)

    @staticmethod
    def _adjust_brightness(image: np.ndarray, factor: float = 1.0, **kwargs) -> np.ndarray:
        """调整亮度"""
        return cv2.convertScaleAbs(image, alpha=1, beta=int((factor - 1.0) * 100))

    @staticmethod
    def _adjust_contrast(image: np.ndarray, factor: float = 1.0, **kwargs) -> np.ndarray:
        """调整对比度"""
        return cv2.convertScaleAbs(image, alpha=factor, beta=0)

    @staticmethod
    def _crop(image: np.ndarray, x: int = 0, y: int = 0, width: int = None, height: int = None, **kwargs) -> np.ndarray:
        """裁剪"""
        h, w = image.shape[:2]
        if width is None:
            width = w - x
        if height is None:
            height = h - y
        return image[y : y + height, x : x + width]

    @staticmethod
    def _flip(image: np.ndarray, direction: str = "horizontal", **kwargs) -> np.ndarray:
        """翻转"""
        if direction == "horizontal":
            return cv2.flip(image, 1)
        elif direction == "vertical":
            return cv2.flip(image, 0)
        else:
            return cv2.flip(image, -1)

    @staticmethod
    def _rotate(image: np.ndarray, angle: float = 90, **kwargs) -> np.ndarray:
        """旋转"""
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(image, matrix, (w, h))


def create_preprocessing_pipeline(
    config: Optional[Dict[str, Any]] = None,
    enable_cache: bool = True,
    cache_dir: Optional[str] = None,
    logger: Optional[logging.Logger] = None,
) -> PreprocessingPipeline:
    """
    创建预处理管道实例

    Args:
        config: 管道配置
        enable_cache: 是否启用缓存
        cache_dir: 缓存目录
        logger: 日志记录器

    Returns:
        PreprocessingPipeline实例
    """
    return PreprocessingPipeline(config, enable_cache, cache_dir, logger)
