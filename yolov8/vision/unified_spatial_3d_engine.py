#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unified Spatial 3D Engine for Adaptive Stereo/Monocular Ranging."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional
import numpy as np

from yolov8.vision.depth_learning.depth_estimator import DepthEstimator
from yolov8.vision.stereo_depth import StereoDepthEstimator
from yolov8.vision.depth_utils import enrich_detections_with_3d

logger = logging.getLogger(__name__)


class UnifiedSpatial3DEngine:
    """边缘端单双目自适应 3D 空间测距引擎"""

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self._depth_estimator: Optional[DepthEstimator] = None
        self._stereo_estimator: Optional[StereoDepthEstimator] = None

        from yolov8.vision.online_calibration import OnlineCameraCalibrator
        self._online_calibrator = OnlineCameraCalibrator(cfg)

    def _get_bool_config(self, key: str, default: bool = False) -> bool:
        if self.cfg is None or not hasattr(self.cfg, "get"):
            return default
        try:
            return bool(self.cfg.get(key, default))
        except Exception:
            return default

    def process_frames(
        self,
        left_frame: np.ndarray,
        right_frame: Optional[np.ndarray] = None,
        detections_2d: Optional[List[Dict]] = None,
    ) -> List[Dict]:
        """
        输入单/双目帧以及 2D 检测框，自适应计算并生成包含 3D 世界坐标的丰富检测结果。

        Args:
            left_frame: 单目图像或双目左图像
            right_frame: 双目右图像 (可选)
            detections_2d: 2D YOLO 目标检测输出 (格式: List[Dict])

        Returns:
            富集后的目标检测列表，追加了 "depth" 和 "position_3d" 字典字段
        """
        if detections_2d is None:
            detections_2d = []

        if left_frame is None or left_frame.size == 0:
            return detections_2d

        stereo_enabled = self._get_bool_config("vision.stereo.enable", False)

        # 检查是否满足双目条件
        if stereo_enabled and right_frame is not None and right_frame.size > 0:
            try:
                if self._stereo_estimator is None:
                    # 传入配置字典
                    config_dict = {}
                    if hasattr(self.cfg, "get"):
                        config_dict = self.cfg.get("vision.stereo", {})
                        if not isinstance(config_dict, dict):
                            config_dict = {}
                    self._stereo_estimator = StereoDepthEstimator(config_dict)

                # 双目计算视差与深度图
                disparity = self._stereo_estimator.compute_disparity(left_frame, right_frame)
                depth_map = self._stereo_estimator.compute_depth(disparity)

                # 在线相机外参校准自愈
                self._online_calibrator.update(depth_map)

                # 融合 3D 坐标
                return enrich_detections_with_3d(
                    detections_2d,
                    depth_map,
                    self.cfg,
                )
            except Exception as exc:
                logger.error("双目深度估计失败，自动降级为单目模式：%s", exc, exc_info=True)
                # 出现异常，静默降级到单目模式

        # 单目模式 (MiDaS 神经网络)
        try:
            if self._depth_estimator is None:
                self._depth_estimator = DepthEstimator(self.cfg)

            # 单目预测深度图
            depth_map = self._depth_estimator.estimate(left_frame)

            # 在线相机外参校准自愈
            self._online_calibrator.update(depth_map)

            # 融合 3D 坐标
            return enrich_detections_with_3d(
                detections_2d,
                depth_map,
                self.cfg,
                estimator=self._depth_estimator,
            )
        except Exception as exc:
            logger.error("单目深度估计失败，返回原始 2D 目标检测结果：%s", exc, exc_info=True)
            # 全降级：返回原始 2D 检测框，不抛出异常
            return detections_2d
