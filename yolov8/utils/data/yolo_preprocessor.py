#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLO 图像预处理算子集 (YOLO Preprocessor)
包含 Letterbox 缩放、归一化、HWC->CHW 转换等基础算子。
所有参数（如 imgsz、颜色、均值/标准差）均通过 config.yaml 动态读取。
"""

import cv2
import numpy as np
from typing import Dict, Any, Tuple, Optional, List


class YOLOPreprocessor:
    """
    YOLO 专属预处理算子类。
    """

    def __init__(self, config=None):
        """
        初始化预处理算子。

        Args:
            config: ConfigManager 实例。
        """
        if config is None:
            from yolov8.utils.config import get_config_manager
            config = get_config_manager()
        self._config = config

        # 读取全局参数
        self._target_size: int = config.get("training.imgsz", 640)
        
        # 读取数据流专属预处理参数
        dp_prep = "data_pipeline.preprocess."
        self._fill_color: List[int] = config.get(dp_prep + "letterbox_fill_color", [114, 114, 114])
        self._mean: List[float] = config.get(dp_prep + "normalize_mean", [0.0, 0.0, 0.0])
        self._std: List[float] = config.get(dp_prep + "normalize_std", [1.0, 1.0, 1.0])
        self._auto_orient: bool = config.get(dp_prep + "auto_orient", True)

    def letterbox(
        self, 
        img: np.ndarray, 
        new_shape: Optional[int] = None, 
        color: Optional[Tuple[int, int, int]] = None,
        auto: bool = False,
        scaleFill: bool = False,
        scaleup: bool = True,
        stride: int = 32
    ) -> Tuple[np.ndarray, Tuple[float, float], Tuple[int, int]]:
        """
        YOLO 风格的 Letterbox 保持长宽比缩放。
        
        Args:
            img: 输入图像 (BGR)。
            new_shape: 目标图像大小（正方形时传单个 int）。默认通过 config 获取。
            color: 填充色 (BGR)。默认通过 config 获取。
            auto: 最小化矩形。
            scaleFill: 拉伸填充（不推荐）。
            scaleup: 是否允许放大。
            stride: 步长约束。

        Returns:
            处理后的图像, (缩放系数x, 缩放系数y), (填充宽, 填充高)。
        """
        shape = img.shape[:2]  # current shape [height, width]
        new_shape = new_shape or self._target_size
        if isinstance(new_shape, int):
            new_shape = (new_shape, new_shape)
        color = color or tuple(self._fill_color)

        # Scale ratio (new / old)
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
        if not scaleup:  # only scale down, do not scale up (for better test mAP)
            r = min(r, 1.0)

        # Compute padding
        ratio = r, r  # width, height ratios
        new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
        dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]  # wh padding

        if auto:  # minimum rectangle
            dw, dh = np.mod(dw, stride), np.mod(dh, stride)  # wh padding
        elif scaleFill:  # stretch
            dw, dh = 0.0, 0.0
            new_unpad = (new_shape[1], new_shape[0])
            ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]  # width, height ratios

        dw /= 2  # divide padding into 2 sides
        dh /= 2

        if shape[::-1] != new_unpad:  # resize
            img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)  # add border
        return img, ratio, (dw, dh)

    def normalize(self, img: np.ndarray) -> np.ndarray:
        """
        归一化处理。默认执行 img / 255.0 并减去均值除以标准差。
        
        Args:
            img: 输入图像，通常是 Letterbox 后的 numpy 数组。

        Returns:
            浮点型图像数组。
        """
        img = img.astype(np.float32) / 255.0
        
        mean = np.array(self._mean, dtype=np.float32)
        std = np.array(self._std, dtype=np.float32)
        
        if (mean != 0.0).any() or (std != 1.0).any():
            img = (img - mean) / std
            
        return img

    def to_tensor(self, img: np.ndarray) -> np.ndarray:
        """
        转换维度顺序: HWC -> CHW。
        
        Note: 为了保持智能体的职责单一，这里不转换为 torch.Tensor，
        而是返回符合深度学习预期的 numpy 数组，后续由算法工程师决定转换时机。
        """
        return np.ascontiguousarray(img.transpose((2, 0, 1)))

    def process_for_inference(self, img: np.ndarray) -> Dict[str, Any]:
        """
        组合式一键推理预处理流程。
        
        Returns:
            包含 'processed', 'ratio', 'pad' 的字典。
        """
        lettered, ratio, pad = self.letterbox(img)
        normed = self.normalize(lettered)
        tensor_like = self.to_tensor(normed)
        
        return {
            "processed": tensor_like,
            "ratio": ratio,
            "pad": pad,
            "original_shape": img.shape[:2]
        }
