#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据增强管道模块。

提供图像增强处理、异步预取和配置导出能力。
"""

import queue
import random
import threading
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from yolov8.utils.common.standardized_logger import get_logger

try:
    import albumentations as A

    ALBUMENTATIONS_AVAILABLE = True
except ImportError:
    ALBUMENTATIONS_AVAILABLE = False


class AugmentationStrategy(ABC):
    """增强策略基类。"""

    @abstractmethod
    def apply(self, image: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class FlipStrategy(AugmentationStrategy):
    def apply(self, image: np.ndarray) -> np.ndarray:
        return (
            cv2.flip(image, 1)
            if random.random() < 0.5  # noqa: S311 - image augmentation
            else image
        )


class BrightnessStrategy(AugmentationStrategy):
    def apply(self, image: np.ndarray) -> np.ndarray:
        if random.random() < 0.5:  # noqa: S311 - image augmentation
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            h, s, v = cv2.split(hsv)
            v = cv2.add(
                v,
                random.randint(-40, 40),  # noqa: S311 - brightness augmentation
            )
            return cv2.cvtColor(cv2.merge((h, s, v)), cv2.COLOR_HSV2BGR)
        return image


class NoiseStrategy(AugmentationStrategy):
    """可调标准差的高斯噪声策略。"""

    def __init__(self, std_dev: float = 15.0, prob: float = 0.3):
        self.std_dev = std_dev
        self.prob = prob

    def apply(self, image: np.ndarray) -> np.ndarray:
        if random.random() < self.prob:  # noqa: S311 - noise augmentation
            noise = np.random.normal(0, self.std_dev, image.shape).astype(np.float32)
            noisy = image.astype(np.float32) + noise
            return np.clip(noisy, 0, 255).astype(image.dtype)
        return image


class BlurStrategy(AugmentationStrategy):
    """轻量模糊策略。"""

    def apply(self, image: np.ndarray) -> np.ndarray:
        if random.random() < 0.2:  # noqa: S311 - blur augmentation
            ksize = random.choice([3, 5])  # noqa: S311 - blur kernel sampling
            return cv2.GaussianBlur(image, (ksize, ksize), 0)
        return image


class AugmentationPipeline:
    """图像增强管道。"""

    def __init__(self, config: Optional[Dict[str, Any]] = None, logger=None):
        self.config = config or {}
        self.logger = logger or get_logger(__name__)
        self.pipeline: List[AugmentationStrategy] = []

        # 异步预取相关组件。
        self._executor: Optional[ThreadPoolExecutor] = None
        self._prefetch_queue: queue.Queue = queue.Queue(maxsize=self.config.get("prefetch_size", 16))
        self._stop_event = threading.Event()
        self._workers: List[threading.Thread] = []

        # 训练反馈驱动的增强强度调节状态。
        self._intensity_multiplier = 1.0  # 基础强度系数
        self._loss_history: List[float] = []
        self._target_loss = self.config.get("target_loss", 0.5)
        self._is_prefetching = False

        self._setup_pipeline()

    def _setup_pipeline(self):
        """按配置加载增强策略。"""
        strategies = self.config.get("strategies", ["flip", "brightness", "noise", "blur"])
        mapping = {
            "flip": FlipStrategy,
            "brightness": BrightnessStrategy,
            "noise": NoiseStrategy,
            "blur": BlurStrategy,
        }

        for name in strategies:
            if name in mapping:
                nested_params = self.config.get("params", {})
                params = self.config.get(f"{name}_params")
                if params is None and isinstance(nested_params, dict):
                    params = nested_params.get(f"{name}_params")
                params = params or {}
                self.pipeline.append(mapping[name](**params))
                self.logger.info(f"[Augmentation] 已启用策略: {name}, 参数: {params}")

    def apply_batch_transform(self, images: List[np.ndarray]) -> List[np.ndarray]:
        """批量执行增强，优先使用 Albumentations。"""
        if ALBUMENTATIONS_AVAILABLE:
            aug_list = []
            for strategy in self.pipeline:
                if isinstance(strategy, FlipStrategy):
                    aug_list.append(A.HorizontalFlip(p=0.5))
                elif isinstance(strategy, BrightnessStrategy):
                    aug_list.append(A.RandomBrightnessContrast(p=0.5))
                elif isinstance(strategy, NoiseStrategy):
                    aug_list.append(A.GaussNoise(var_limit=(10.0, strategy.std_dev**2), p=strategy.prob))
                elif isinstance(strategy, BlurStrategy):
                    aug_list.append(A.GaussianBlur(blur_limit=(3, 7), p=0.3))

            if aug_list:
                transform = A.Compose(aug_list)
                return [transform(image=img)["image"] for img in images]

        # 降级方案：逐张顺序处理。
        return [self.process(img) for img in images]

    def realtime_preview(self, frame: np.ndarray):
        """实时预览接口，供 GUI 调用。"""
        return self.process(frame)

    def process(self, image: np.ndarray) -> np.ndarray:
        """同步处理单帧图像。"""
        if image is None:
            return None
        try:
            augmented = image.copy()
            for strategy in self.pipeline:
                augmented = strategy.apply(augmented)
            return augmented
        except Exception as exc:
            self.logger.warning(f"增强处理出错: {exc}")
            return image

    # ==================== 异步预取核心流程 ====================

    def start_prefetch(self, source_images: List[np.ndarray]):
        """启动异步预取增强图像。"""
        if self._is_prefetching:
            self.stop_prefetch()

        if not source_images:
            self.logger.warning("[Augmentation] source_images is empty; prefetch was not started")
            return

        self._stop_event.clear()
        self._is_prefetching = True
        num_workers = self.config.get("num_workers", 4)
        self._executor = ThreadPoolExecutor(max_workers=num_workers, thread_name_prefix="AugmentWorker")

        worker = threading.Thread(target=self._worker_loop, args=(source_images,), daemon=True)
        self._workers = [worker]
        worker.start()
        self.logger.info(f"[Augmentation] 异步预取已启动，工作线程数: {num_workers}")

    def update_feedback(self, batch_loss: float):
        """根据训练反馈动态调整增强强度。"""
        self._loss_history.append(batch_loss)
        if len(self._loss_history) > 10:
            avg_loss = sum(self._loss_history[-10:]) / 10
            if avg_loss > self._target_loss:
                self._intensity_multiplier = min(2.0, self._intensity_multiplier + 0.1)
            else:
                self._intensity_multiplier = max(0.5, self._intensity_multiplier - 0.05)

            if len(self._loss_history) > 100:
                self._loss_history.pop(0)

    def _worker_loop(self, images: List[np.ndarray]):
        """执行异步增强工作循环。"""
        import time

        while not self._stop_event.is_set():
            if self._prefetch_queue.full():
                time.sleep(0.01)
                continue

            src = random.choice(images)  # noqa: S311 - prefetch augmentation
            if self._executor:
                augmented = self.process(src)
                if self._intensity_multiplier > 1.2:
                    noise = np.random.randint(0, 5, src.shape, dtype="uint8")
                    augmented = np.clip(augmented + noise, 0, 255).astype("uint8")

                try:
                    self._prefetch_queue.put(augmented, timeout=1.0)
                except queue.Full:
                    continue

    def get_next(self, block: bool = True, timeout: Optional[float] = None) -> Optional[np.ndarray]:
        """获取下一张已预取的增强图像。"""
        try:
            return self._prefetch_queue.get(block=block, timeout=timeout)
        except queue.Empty:
            return None

    def stop_prefetch(self):
        """停止预取并释放资源。"""
        self._stop_event.set()
        self._is_prefetching = False
        if self._executor:
            self._executor.shutdown(wait=False)
            self._executor = None

        self._workers = []
        while not self._prefetch_queue.empty():
            try:
                self._prefetch_queue.get_nowait()
            except queue.Empty:
                break
        self.logger.info("[Augmentation] 异步预取已停止。")

    def to_json_config(self) -> Dict[str, Any]:
        """导出当前管线配置，便于持久化复用。"""
        config_export = {"strategies": [], "params": {}}
        for strategy in self.pipeline:
            name = strategy.__class__.__name__.lower().replace("strategy", "")
            config_export["strategies"].append(name)
            config_export["params"][f"{name}_params"] = {
                key: value for key, value in strategy.__dict__.items() if not key.startswith("_")
            }
        return config_export


def create_augmentation_pipeline(
    config: Optional[Dict[str, Any]] = None, logger: Optional[Any] = None
) -> AugmentationPipeline:
    """创建增强管道实例。"""
    return AugmentationPipeline(config, logger)
