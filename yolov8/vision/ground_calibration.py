#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolov8/vision/ground_calibration.py — 地平面自适应外参标定模块
由 3D 视觉智能体维护

职责：
  - 输入相对/绝对深度图，自动采样图像下方地平面点云。
  - 使用 RANSAC (Random Sample Consensus) 算法拟合地平面方程 Ax + By + Cz + D = 0。
  - 从拟合的平面法向量中自动解算相机的仰角 (pitch) 与挂高 (height)。
  - 自动防抖并更新相机标定参数，降低反投影误差。
"""

import logging
import random
from typing import Any, Optional, Tuple
import numpy as np

logger = logging.getLogger(__name__)


class AutoGroundCalibrator:
    """基于深度图自适应拟合地平面的相机外参标定器"""

    def __init__(self, cfg: Any = None) -> None:
        self.cfg = cfg
        # 默认内参（若配置为空，提供保守值）
        self.default_fx = 640.0
        self.default_fy = 640.0
        self.default_cx = 320.0
        self.default_cy = 240.0

    def _get_cfg(self, key: str, default: Any) -> Any:
        if self.cfg is None or not hasattr(self.cfg, "get"):
            return default
        try:
            return self.cfg.get(key, default)
        except Exception:
            return default

    def project_pixel_to_3d(
        self, u: int, v: int, d: float, fx: float, fy: float, cx: float, cy: float
    ) -> np.ndarray:
        """根据内参将像素点投影到相机坐标系 3D 空间"""
        x = (u - cx) * d / fx
        y = (v - cy) * d / fy
        z = d
        return np.array([x, y, z], dtype=np.float32)

    def fit_plane_ransac(
        self,
        points: np.ndarray,
        max_iterations: int = 150,
        distance_threshold: float = 0.04
    ) -> Optional[Tuple[np.ndarray, float]]:
        """
        RANSAC 平面拟合算法
        输入: points (N, 3) 3D 点云数组
        输出: (normal, D) 平面参数，满足 normal.T * P + D = 0
        """
        num_points = points.shape[0]
        if num_points < 3:
            return None

        best_normal = None
        best_d = 0.0
        max_inliers = -1

        for _ in range(max_iterations):
            # 随机选取 3 个点
            idx = random.sample(range(num_points), 3)
            p1, p2, p3 = points[idx[0]], points[idx[1]], points[idx[2]]

            # 计算两个向量
            v1 = p2 - p1
            v2 = p3 - p1

            # 计算法向量 (叉乘)
            normal = np.cross(v1, v2)
            norm_val = np.linalg.norm(normal)
            if norm_val < 1e-5:
                continue
            normal = normal / norm_val

            # 计算 D
            d = -np.dot(normal, p1)

            # 计算所有点到平面的距离
            distances = np.abs(np.dot(points, normal) + d)
            inliers = np.sum(distances < distance_threshold)

            if inliers > max_inliers:
                max_inliers = inliers
                best_normal = normal
                best_d = d

        if best_normal is None:
            return None

        # 确保法向量朝上（相机坐标系中 y 轴正方向向下，故法向量的 y 轴分量应小于 0 指向天花板）
        if best_normal[1] > 0:
            best_normal = -best_normal
            best_d = -best_d

        return best_normal, best_d

    def calibrate_ground(self, depth_map: np.ndarray) -> Optional[Tuple[float, float]]:
        """
        通过深度图自动估算相机的俯仰角 (pitch) 与挂高 (height)
        返回: (pitch_degrees, height_m)，估算失败返回 None
        """
        if depth_map is None or depth_map.size == 0:
            return None

        h, w = depth_map.shape[:2]
        
        # 1. 读取相机内参
        fx = float(self._get_cfg("vision.camera.fx", self.default_fx))
        fy = float(self._get_cfg("vision.camera.fy", self.default_fy))
        cx = float(self._get_cfg("vision.camera.cx", self.default_cx))
        cy = float(self._get_cfg("vision.camera.cy", self.default_cy))

        # 2. 从画面下半部（65% - 95% 高度，20% - 80% 宽度）采样地面点，排除四周噪点与地平线
        v_min, v_max = int(h * 0.65), int(h * 0.95)
        u_min, u_max = int(w * 0.20), int(w * 0.80)

        sampled_points = []
        # 随机采样 300 个有效的深度像素点，避免全图点云大算力卡死
        num_samples = 400
        for _ in range(num_samples):
            u = random.randint(u_min, u_max - 1)  # noqa: S311 - RANSAC sampling
            v = random.randint(v_min, v_max - 1)  # noqa: S311 - RANSAC sampling
            d = float(depth_map[v, u])
            if d > 0.1 and np.isfinite(d):
                pt_3d = self.project_pixel_to_3d(u, v, d, fx, fy, cx, cy)
                sampled_points.append(pt_3d)

        if len(sampled_points) < 10:
            return None

        points_arr = np.array(sampled_points, dtype=np.float32)

        # 3. 执行 RANSAC 拟合平面
        res = self.fit_plane_ransac(points_arr, max_iterations=100, distance_threshold=0.05)
        if res is None:
            return None

        normal, D = res
        # normal = [nx, ny, nz]，方程 nx*x + ny*y + nz*z + D = 0

        # 4. 计算挂高 height_m: 原点 (0,0,0) 到地面的垂直距离
        height_m = abs(D) / np.linalg.norm(normal)

        # 5. 计算倾角 (pitch_degrees): 相机光轴 [0, 0, 1] 与平面的夹角
        # 在 y 轴正方向朝下的相机坐标系中，当相机向下看时，朝上的地面法向量的 z 分量为负。
        # 因此通过 -arcsin(normal[2]) 来计算俯仰角。
        cos_val = normal[2] / np.linalg.norm(normal)
        cos_val = max(-1.0, min(1.0, cos_val))
        
        pitch_rad = -np.arcsin(cos_val)
        pitch_deg = float(np.degrees(pitch_rad))

        return pitch_deg, float(height_m)


__all__ = ["AutoGroundCalibrator"]
