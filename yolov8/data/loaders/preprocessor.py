#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLO 专属预处理流水线 (YOLO Preprocessor)
由数据管道智能体维护 — 2026-02-21

实现 Letterbox 等比缩放 + 标准 YOLO 预处理步骤：
  1. Letterbox Resize（等比 + 灰色填充）
  2. BGR → RGB 转换
  3. 归一化 /255.0，转 float32
  4. HWC → CHW 维度转换
  5. 添加 batch 维度 → (1, C, H, W)

约束：
  - img_size 等参数从 ConfigManager 读取，禁止硬编码
  - 禁止引入推理/训练逻辑
"""

import logging
from typing import Tuple, List, Sequence, Any

import cv2
import numpy as np

from yolov8.utils.config import ConfigManager

logger = logging.getLogger(__name__)


class Preprocessor:
    """
    YOLO 标准输入预处理器。

    示例用法::

        from yolov8.utils.config import get_config
        from yolov8.data.loaders.preprocessor import Preprocessor

        cfg = get_config()
        pre = Preprocessor(cfg)

        image_bgr = cv2.imread("image.jpg")
        tensor = pre(image_bgr)     # (1, 3, 640, 640) float32 np.ndarray
        original_shape = image_bgr.shape[:2]  # (H, W)
        # 推理完成后反映射坐标：
        restored_boxes = pre.postprocess_coords(pred_boxes, original_shape)
    """

    def __init__(self, cfg: ConfigManager) -> None:
        """
        初始化预处理器，从配置读取所有参数。

        Args:
            cfg: ConfigManager 实例。
        """
        # 目标推理尺寸（正方形），从 training.imgsz 读取
        self.img_size: int = cfg.get("training.imgsz", default=640)

        # Letterbox 填充颜色（BGR），从 data_pipeline.preprocess 读取
        fill_color = cfg.get(
            "data_pipeline.preprocess.letterbox_fill_color",
            default=[114, 114, 114]
        )
        self._fill_color: Tuple[int, int, int] = tuple(fill_color)

        # 归一化参数
        self._normalize_mean: List[float] = cfg.get(
            "data_pipeline.preprocess.normalize_mean",
            default=[0.0, 0.0, 0.0]
        )
        self._normalize_std: List[float] = cfg.get(
            "data_pipeline.preprocess.normalize_std",
            default=[1.0, 1.0, 1.0]
        )

        # EXIF 自动旋转
        self._auto_orient: bool = cfg.get(
            "data_pipeline.preprocess.auto_orient",
            default=True
        )

        # 记录实际 letterbox 变换参数（供坐标反映射使用）
        self._pad_top: int = 0
        self._pad_left: int = 0
        self._scale: float = 1.0

        logger.info(
            f"[Preprocessor] 初始化: img_size={self.img_size}, "
            f"fill_color={self._fill_color}"
        )

    # -------------------------------------------------------------------------
    # 公开 API
    # -------------------------------------------------------------------------

    def letterbox(self, image: np.ndarray) -> np.ndarray:
        """
        等比例缩放并填充到 img_size × img_size。

        同时记录 scale / pad_top / pad_left 供坐标反映射使用。

        Args:
            image: BGR uint8 原始图像 (H, W, 3)。

        Returns:
            BGR uint8 letterbox 结果 (img_size, img_size, 3)。
        """
        h, w = image.shape[:2]
        target = self.img_size

        # 计算等比缩放比
        scale = min(target / h, target / w)
        self._scale = scale
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))

        # 缩放
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # 计算 Padding（居中）
        pad_top  = (target - new_h) // 2
        pad_left = (target - new_w) // 2
        pad_bottom = target - new_h - pad_top
        pad_right  = target - new_w - pad_left

        self._pad_top  = pad_top
        self._pad_left = pad_left

        # 填充
        padded = cv2.copyMakeBorder(
            resized,
            pad_top, pad_bottom, pad_left, pad_right,
            borderType=cv2.BORDER_CONSTANT,
            value=self._fill_color,
        )
        return padded

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """
        完整预处理流水线：Letterbox → RGB → 归一化 → CHW → batch 维度。

        Args:
            image: BGR uint8 原始图像 (H, W, 3)。

        Returns:
            float32 ndarray (1, 3, img_size, img_size)，像素范围 [0, 1]。

        Raises:
            ValueError: 输入图像不是 3 通道时。
        """
        if image is None or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(
                f"[Preprocessor] 输入图像格式错误，期望 (H, W, 3)，"
                f"实际 shape={getattr(image, 'shape', None)}"
            )

        # 步骤 1：Letterbox
        lb_image = self.letterbox(image)

        # 步骤 2：BGR → RGB
        rgb_image = cv2.cvtColor(lb_image, cv2.COLOR_BGR2RGB)

        # 步骤 3：转 float32 并归一化
        normalized = rgb_image.astype(np.float32) / 255.0

        # 应用 mean/std（若非默认值）
        mean = np.array(self._normalize_mean, dtype=np.float32)
        std  = np.array(self._normalize_std,  dtype=np.float32)
        if not (np.all(mean == 0.0) and np.all(std == 1.0)):
            normalized = (normalized - mean) / std

        # 步骤 4：HWC → CHW
        chw = np.transpose(normalized, (2, 0, 1))  # (3, H, W)

        # 步骤 5：添加 batch 维度
        batch = np.expand_dims(chw, axis=0)  # (1, 3, H, W)

        return batch

    def postprocess_coords(
        self,
        boxes: Sequence[Sequence[Any]],
        original_shape: Tuple[int, int],
    ) -> List[List[float]]:
        """
        将预测框坐标从 letterbox 尺寸反映射回原始图片坐标。

        Args:
            boxes:          预测框列表，每项格式 [x1, y1, x2, y2, ...]。
                            接受 list / tuple / np.ndarray 等任意 Sequence。
            original_shape: 原始图片尺寸 (H, W)。

        Returns:
            反映射后的预测框列表，格式与输入相同。
        """
        restored: List[List[float]] = []
        orig_h, orig_w = original_shape

        for box in boxes:
            box_list = list(box)  # 统一转为 list，消除 Sequence 切片类型歧义
            x1, y1, x2, y2 = float(box_list[0]), float(box_list[1]), float(box_list[2]), float(box_list[3])
            extra = [float(v) for v in box_list[4:]]

            # 去除 padding
            x1 = (x1 - self._pad_left) / self._scale
            y1 = (y1 - self._pad_top)  / self._scale
            x2 = (x2 - self._pad_left) / self._scale
            y2 = (y2 - self._pad_top)  / self._scale

            # Clip 到原始图片范围
            x1 = max(0.0, min(x1, float(orig_w)))
            y1 = max(0.0, min(y1, float(orig_h)))
            x2 = max(0.0, min(x2, float(orig_w)))
            y2 = max(0.0, min(y2, float(orig_h)))

            restored.append([x1, y1, x2, y2] + extra)

        return restored
