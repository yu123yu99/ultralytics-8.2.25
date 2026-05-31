#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
改进的3D位置估计
Improved 3D Position Estimation

🚨 重要安全警示 (Safety Critical Warning):
- 本模块默认使用单目深度估计 (如 MiDaS 模型) 转换后的相对逆深度。
- 由于单目逆深度估计本身缺乏真实的物理绝对尺度，受光照、镜头畸变、场景遮挡和透视关系影响，
  在极远端或边缘区域存在不可避免的非线性失真与距离漂移。
- 警告：由此得出的 3D 坐标、物理距离及 3D 尺寸仅供全局态势感知、趋势监控或低风险分级预警使用，
  绝对禁止直接将其接入任何安全保护系统、重型工业设备自动紧急刹车（AEB）、行车避障、悬吊防撞等
  直接危害生命财产安全的刚性控制回路！
- 在需要高精度和绝对安全保证的工业现场，必须搭配使用毫米波雷达、激光雷达或双目立体视觉传感器
  以提供符合工控安全等级要求的绝对物理深度图。

功能:
- 使用相机内参的准确3D位置估计
- 支持相机标定
- 深度到3D坐标的转换
"""

import numpy as np
from typing import Tuple, Optional, Dict


class CameraIntrinsics:
    """相机内参"""

    def __init__(self, fx: float, fy: float, cx: float, cy: float,
                 width: int = 640, height: int = 480):
        """
        初始化相机内参

        Args:
            fx, fy: 焦距 (像素)
            cx, cy: 主点 (像素)
            width, height: 图像尺寸
        """
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.width = width
        self.height = height

        # 构建内参矩阵
        self.K = np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ], dtype=np.float32)

    @classmethod
    def from_fov(cls, fov_degrees: float, width: int, height: int):
        """
        从视场角创建内参

        Args:
            fov_degrees: 水平视场角 (度)
            width, height: 图像尺寸

        Returns:
            CameraIntrinsics实例
        """
        fov_rad = np.radians(fov_degrees)
        fx = width / (2 * np.tan(fov_rad / 2))
        fy = fx  # 假设像素是正方形的
        cx = width / 2
        cy = height / 2

        return cls(fx, fy, cx, cy, width, height)

    @classmethod
    def default(cls, width: int = 640, height: int = 480):
        """
        默认内参 (假设60度FOV)

        Args:
            width, height: 图像尺寸

        Returns:
            CameraIntrinsics实例
        """
        return cls.from_fov(60.0, width, height)


class Position3DEstimator:
    """3D位置估计器"""

    def __init__(self, camera_intrinsics: Optional[CameraIntrinsics] = None):
        """
        初始化估计器

        Args:
            camera_intrinsics: 相机内参,如果为None则使用默认值
        """
        self.camera_intrinsics = camera_intrinsics or CameraIntrinsics.default()

    @staticmethod
    def _empty_bbox_result(center_pixel: Tuple[int, int] = (0, 0)) -> Dict:
        return {
            'position_3d': np.zeros(3, dtype=np.float32),
            'depth': 0.0,
            'size_3d': (0.0, 0.0),
            'center_pixel': center_pixel,
        }

    def pixel_to_3d(self, pixel_x: int, pixel_y: int, depth: float) -> np.ndarray:
        """
        像素坐标+深度 → 3D坐标

        Args:
            pixel_x, pixel_y: 像素坐标
            depth: 深度 (米)

        Returns:
            3D坐标 [x, y, z] (米)
        """
        # Normalize pixel coordinates with validated intrinsics.
        try:
            pixel_x = float(pixel_x)
            pixel_y = float(pixel_y)
            depth = float(depth)
            fx = float(self.camera_intrinsics.fx)
            fy = float(self.camera_intrinsics.fy)
            cx = float(self.camera_intrinsics.cx)
            cy = float(self.camera_intrinsics.cy)
        except (TypeError, ValueError):
            return np.zeros(3, dtype=np.float32)
        if (
            not np.all(np.isfinite([pixel_x, pixel_y, depth, fx, fy, cx, cy]))
            or depth <= 0.0
            or fx == 0.0
            or fy == 0.0
        ):
            return np.zeros(3, dtype=np.float32)

        x_norm = (pixel_x - cx) / fx
        y_norm = (pixel_y - cy) / fy

        # 3D坐标
        x = x_norm * depth
        y = y_norm * depth
        z = depth

        return np.array([x, y, z], dtype=np.float32)

    def bbox_to_3d(self, bbox: Tuple[float, float, float, float],
                   depth_map: np.ndarray) -> Dict:
        """
        边界框 + 深度图 → 3D位置

        Args:
            bbox: 边界框 (x1, y1, x2, y2)
            depth_map: 深度图

        Returns:
            包含3D信息的字典
        """
        try:
            x1, y1, x2, y2 = [float(value) for value in bbox[:4]]
        except (TypeError, ValueError):
            return self._empty_bbox_result()
        if not np.all(np.isfinite([x1, y1, x2, y2])):
            return self._empty_bbox_result()

        try:
            depth_values = np.asarray(depth_map, dtype=np.float32)
        except (TypeError, ValueError):
            return self._empty_bbox_result()
        if depth_values.ndim != 2 or depth_values.size == 0:
            return self._empty_bbox_result()

        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        if x2 <= x1 or y2 <= y1:
            return self._empty_bbox_result()

        # 计算中心点
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)

        # 获取深度 (使用中心区域的中位数深度,更鲁棒)
        h, w = depth_values.shape
        cx = np.clip(cx, 0, w - 1)
        cy = np.clip(cy, 0, h - 1)

        # 提取中心区域
        region_size = 5
        y_start = max(0, cy - region_size)
        y_end = min(h, cy + region_size)
        x_start = max(0, cx - region_size)
        x_end = min(w, cx + region_size)

        depth_region = depth_values[y_start:y_end, x_start:x_end]

        # 使用中位数深度
        valid_depths = depth_region[depth_region > 0]
        valid_depths = valid_depths[np.isfinite(valid_depths)]
        if len(valid_depths) > 0:
            depth = np.median(valid_depths)
        else:
            depth = 0.0

        # 转换为3D坐标
        position_3d = self.pixel_to_3d(cx, cy, depth)

        # 估计3D尺寸
        width_pixels = x2 - x1
        height_pixels = y2 - y1

        width_3d = (width_pixels / self.camera_intrinsics.fx) * depth
        height_3d = (height_pixels / self.camera_intrinsics.fy) * depth

        return {
            'position_3d': position_3d,
            'depth': depth,
            'size_3d': (width_3d, height_3d),
            'center_pixel': (cx, cy)
        }

    def batch_bbox_to_3d(self, detections: list, depth_map: np.ndarray) -> list:
        """
        批量处理检测结果

        Args:
            detections: 检测结果列表
            depth_map: 深度图

        Returns:
            添加了3D信息的检测结果
        """
        if not isinstance(detections, list):
            return []

        for det in detections:
            if not isinstance(det, dict):
                continue
            bbox = det.get('bbox')
            if bbox is not None:
                info_3d = self.bbox_to_3d(bbox, depth_map)
                det.update(info_3d)

        return detections


class StereoDepthEstimator:
    """双目视差/绝对绝对物理深度估计器"""

    def __init__(self, baseline_mm: float = 60.0, focal_length_px: float = 718.856):
        """
        初始化双目匹配估计器

        Args:
            baseline_mm: 双目基线距离 (单位: 毫米)
            focal_length_px: 相机焦距 (单位: 像素)
        """
        import cv2
        self.baseline = baseline_mm / 1000.0  # 转换为米
        self.focal_length = focal_length_px

        # 初始化 StereoSGBM 半全局匹配器参数，用于生成高质量视差图
        self.stereo = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=64,  # 必须是 16 的倍数
            blockSize=5,
            P1=8 * 3 * 5 ** 2,
            P2=32 * 3 * 5 ** 2,
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=32,
            preFilterCap=63,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
        )

    def compute_depth(self, left_img: np.ndarray, right_img: np.ndarray) -> np.ndarray:
        """
        利用左右图像计算物理深度图

        Args:
            left_img: 左相机图像 (H, W, 3)
            right_img: 右相机图像 (H, W, 3)

        Returns:
            绝对物理尺度深度图 (H, W)，单位为米
        """
        import cv2
        if left_img is None or right_img is None:
            raise ValueError("左右双目图像均不能为空。")

        # 转为单通道灰度图进行视差图计算
        gray_left = cv2.cvtColor(left_img, cv2.COLOR_BGR2GRAY)
        gray_right = cv2.cvtColor(right_img, cv2.COLOR_BGR2GRAY)

        # 计算视差值
        disparity = self.stereo.compute(gray_left, gray_right).astype(np.float32) / 16.0

        # 避免除以 0，限制最小视差值
        disparity[disparity <= 0] = 0.1

        # 计算绝对深度值：Depth = (Baseline * FocalLength) / Disparity
        depth_map = (self.baseline * self.focal_length) / disparity

        # 将无效深度和极限远处的深度裁剪掉
        depth_map[disparity == 0.1] = 0.0

        return depth_map
