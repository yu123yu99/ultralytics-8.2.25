# -*- coding: utf-8 -*-
"""
相机外参在线自校准算子 (OnlineCameraCalibrator)
由 3D 视觉智能体维护
职责：
  - 接入 3D 视觉检测流，按特定帧间隔静默从深度图中拟合地平面
  - 基于 RANSAC 平面拟合解算最新的相机倾角与挂高
  - 使用指数移动平均 (EMA) 滤波器渐进更新，消除图像瞬态遮挡对几何估算的奇异突跳
  - 自动热覆写全局配置中的外参值，无缝反哺后续的 3D 反投影测距
  - 杜绝代码内硬编码，所有参数强类型可配置
"""
from __future__ import annotations

import logging
from typing import Any, Optional, Tuple
import numpy as np
from yolov8.vision.ground_calibration import AutoGroundCalibrator

logger = logging.getLogger(__name__)


class OnlineCameraCalibrator:
    """相机外参在线自校准器"""

    def __init__(self, cfg: Any = None) -> None:
        self.cfg = cfg
        self._ground_calibrator = AutoGroundCalibrator(cfg)
        self._frame_count = 0

        # 配置参数强类型校验
        self.enabled = False
        self.calibration_interval_frames = 100
        self.smoothing_alpha = 0.1

        self._load_config()

    def _load_config(self) -> None:
        if self.cfg is None:
            return
        try:
            def _get(key: str, default: Any) -> Any:
                try:
                    return self.cfg.get(key, default)
                except Exception:
                    return default

            self.enabled = bool(_get("online_calibration.enabled", False))
            self.calibration_interval_frames = int(_get("online_calibration.calibration_interval_frames", 100))
            self.smoothing_alpha = float(_get("online_calibration.smoothing_alpha", 0.1))
        except Exception as e:
            logger.warning(f"[OnlineCalibration] 从全局配置读取校准参数失败: {e}")

    def update(self, depth_map: np.ndarray) -> Optional[Tuple[float, float]]:
        """
        输送一帧深度图。算子将自动根据帧率间隔决定是否执行 RANSAC 地面平面的计算和外参平滑热更新。
        
        Args:
            depth_map: 单目估计或双目视差计算得到的深度图 numpy 数组

        Returns:
            若本帧执行了校准并更新，返回最新的平滑外参对 (pitch_degrees, height_m)，
            否则返回 None。
        """
        if not self.enabled:
            return None

        if depth_map is None or depth_map.size == 0:
            return None

        self._frame_count += 1
        
        # 性能保护门：分帧间隔执行标定，不阻塞主流速
        if self._frame_count % self.calibration_interval_frames != 0:
            return None

        try:
            # 1. 调用地面标定器解算最新的外参
            res = self._ground_calibrator.calibrate_ground(depth_map)
            if res is None:
                logger.debug("[OnlineCalibration] 本帧地面平面特征不足，无法估算外参，跳过")
                return None

            pitch_new, height_new = res

            # 2. 读取配置中当前外参作为滑动基准
            def _get_cfg(key: str, default: float) -> float:
                try:
                    val = self.cfg.get(key, default)
                    return float(val) if val is not None else default
                except Exception:
                    return default

            pitch_old = _get_cfg("vision.camera.pitch_degrees", 0.0)
            height_old = _get_cfg("vision.camera.height_m", 0.0)

            # 3. EMA 指数滑动平均滤波，消除突现遮挡引起的参数突跳
            alpha = self.smoothing_alpha
            pitch_smooth = (1.0 - alpha) * pitch_old + alpha * pitch_new
            height_smooth = (1.0 - alpha) * height_old + alpha * height_new

            # 4. 边界约束限制，防止过度校准引起数值奇异
            pitch_smooth = max(0.0, min(89.0, pitch_smooth))
            height_smooth = max(0.01, height_smooth)

            # 5. 热更新覆写到全局配置，反哺 pixel_to_3d 的反投影投影计算
            if hasattr(self.cfg, "set"):
                self.cfg.set("vision.camera.pitch_degrees", float(pitch_smooth))
                self.cfg.set("vision.camera.height_m", float(height_smooth))
                logger.info(
                    f"[OnlineCalibration] 🔧 检测到震动漂移，相机外参已在线自适应校准！"
                    f"俯仰角: {pitch_old:.2f}° -> {pitch_smooth:.2f}° | "
                    f"挂高: {height_old:.2f}m -> {height_smooth:.2f}m"
                )
                return float(pitch_smooth), float(height_smooth)
            
        except Exception as e:
            logger.error(f"[OnlineCalibration] 在线相机自校准发生异常: {e}", exc_info=True)

        return None
