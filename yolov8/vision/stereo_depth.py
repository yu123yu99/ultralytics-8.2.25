#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
双目深度估计模块
Stereo Depth Estimation Module

功能:
- 立体匹配
- 深度图生成
- 3D点云重建
- 距离测量
"""

import logging

import cv2
import numpy as np
from typing import Tuple, Optional, Dict

logger = logging.getLogger(__name__)


class StereoDepthEstimator:
    """双目深度估计器"""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        初始化双目深度估计器
        
        Args:
            config: 配置字典,包含:
                - algorithm: 'sgbm' or 'bm' (默认: 'sgbm')
                - min_disparity: 最小视差 (默认: 0)
                - num_disparities: 视差范围 (默认: 128)
                - block_size: 块大小 (默认: 11)
                - uniqueness_ratio: 唯一性比率 (默认: 10)
                - speckle_window_size: 斑点窗口大小 (默认: 100)
                - speckle_range: 斑点范围 (默认: 32)
        """
        self.config = config or {}
        self.algorithm = self.config.get('algorithm', 'sgbm')
        
        # 标定参数
        self.camera_matrix_left = None
        self.camera_matrix_right = None
        self.dist_coeffs_left = None
        self.dist_coeffs_right = None
        self.R = None  # 旋转矩阵
        self.T = None  # 平移向量
        self.Q = None  # 重投影矩阵
        
        # 立体校正映射
        self.map1_left = None
        self.map2_left = None
        self.map1_right = None
        self.map2_right = None
        self.current_image_size = None
        
        # 创建立体匹配器
        self._create_stereo_matcher()

    def _config_value(self, keys, default=None):
        for key in keys:
            if isinstance(self.config, dict) and key in self.config:
                return self.config[key]
            if hasattr(self.config, "get"):
                try:
                    value = self.config.get(key)
                except TypeError:
                    value = self.config.get(key, None)
                except Exception as exc:
                    logger.debug("Stereo config lookup failed for %s: %s", key, exc)
                    continue
                if value is not None:
                    return value
        return default

    def _config_float(self, keys, default: float, positive: bool = False) -> float:
        value = self._config_value(keys, default)
        try:
            number = float(value)
        except (TypeError, ValueError):
            return default
        if not np.isfinite(number):
            return default
        if positive and number <= 0.0:
            return default
        return number

    def _projection_params(self, width: int, height: int):
        if self.camera_matrix_left is not None:
            try:
                fx = float(self.camera_matrix_left[0, 0])
                fy = float(self.camera_matrix_left[1, 1])
                cx = float(self.camera_matrix_left[0, 2])
                cy = float(self.camera_matrix_left[1, 2])
                valid_intrinsics = (
                    np.all(np.isfinite([fx, fy, cx, cy]))
                    and fx > 0.0
                    and fy > 0.0
                )
                if valid_intrinsics:
                    return fx, fy, cx, cy
            except (TypeError, ValueError, IndexError):
                pass

        fx = self._config_float(
            ("fx", "vision.stereo.fx", "vision.camera.fx"),
            500.0,
            positive=True,
        )
        fy = self._config_float(
            ("fy", "vision.stereo.fy", "vision.camera.fy"),
            500.0,
            positive=True,
        )
        cx = self._config_float(
            ("cx", "vision.stereo.cx", "vision.camera.cx"),
            width / 2.0,
        )
        cy = self._config_float(
            ("cy", "vision.stereo.cy", "vision.camera.cy"),
            height / 2.0,
        )
        return fx, fy, cx, cy

    def _depth_projection_params(self):
        baseline = self._config_float(
            ("baseline_m", "vision.stereo.baseline_m"),
            0.1,
            positive=True,
        )
        focal_length = self._config_float(
            (
                "focal_length_px",
                "vision.stereo.focal_length_px",
                "fx",
                "vision.stereo.fx",
                "vision.camera.fx",
            ),
            500.0,
            positive=True,
        )
        return baseline, focal_length

    def _max_depth_m(self) -> float:
        return self._config_float(
            ("max_depth_m", "vision.stereo.max_depth_m"),
            10.0,
            positive=True,
        )

    def _create_stereo_matcher(self):
        """创建立体匹配器"""
        min_disp = self.config.get('min_disparity', 0)
        num_disp = self.config.get('num_disparities', 128)
        block_size = self.config.get('block_size', 11)
        
        if self.algorithm == 'sgbm':
            # SGBM算法 - 更精确但较慢
            self.stereo_matcher = cv2.StereoSGBM_create(
                minDisparity=min_disp,
                numDisparities=num_disp,
                blockSize=block_size,
                P1=8 * 3 * block_size ** 2,
                P2=32 * 3 * block_size ** 2,
                disp12MaxDiff=1,
                uniquenessRatio=self.config.get('uniqueness_ratio', 10),
                speckleWindowSize=self.config.get('speckle_window_size', 100),
                speckleRange=self.config.get('speckle_range', 32),
                mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
            )
        else:
            # BM算法 - 更快但精度较低
            self.stereo_matcher = cv2.StereoBM_create(
                numDisparities=num_disp,
                blockSize=block_size
            )
            
    def load_calibration(self, calibration_file: str) -> bool:
        """
        加载标定参数
        
        Args:
            calibration_file: 标定文件路径 (.npz格式)
            
        Returns:
            是否成功加载
        """
        try:
            data = np.load(calibration_file)
            self.camera_matrix_left = data['camera_matrix_left']
            self.camera_matrix_right = data['camera_matrix_right']
            self.dist_coeffs_left = data['dist_coeffs_left']
            self.dist_coeffs_right = data['dist_coeffs_right']
            self.R = data['R']
            self.T = data['T']
            self.Q = data['Q']
            
            # 计算立体校正映射
            self._compute_rectification_maps()
            return True
        except Exception as e:
            print(f"加载标定参数失败: {e}")
            return False
            
    def _compute_rectification_maps(self, image_size: Tuple[int, int] = (640, 480)):
        """计算立体校正映射"""
        if self.camera_matrix_left is None:
            return
            
        self.current_image_size = image_size
        
        # 计算立体校正
        R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
            self.camera_matrix_left,
            self.dist_coeffs_left,
            self.camera_matrix_right,
            self.dist_coeffs_right,
            image_size,
            self.R,
            self.T,
            alpha=0
        )
        
        self.Q = Q
        
        # 计算校正映射
        self.map1_left, self.map2_left = cv2.initUndistortRectifyMap(
            self.camera_matrix_left,
            self.dist_coeffs_left,
            R1,
            P1,
            image_size,
            cv2.CV_16SC2
        )
        
        self.map1_right, self.map2_right = cv2.initUndistortRectifyMap(
            self.camera_matrix_right,
            self.dist_coeffs_right,
            R2,
            P2,
            image_size,
            cv2.CV_16SC2
        )
        
    def rectify_images(self, left_img: np.ndarray, right_img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        立体校正图像
        
        Args:
            left_img: 左图像
            right_img: 右图像
            
        Returns:
            校正后的左右图像
        """
        if self.camera_matrix_left is None:
            # 如果没有标定参数,返回原图
            return left_img, right_img
            
        h, w = left_img.shape[:2]
        if self.map1_left is None or self.current_image_size != (w, h):
            self._compute_rectification_maps((w, h))
            
        left_rectified = cv2.remap(left_img, self.map1_left, self.map2_left, cv2.INTER_LINEAR)
        right_rectified = cv2.remap(right_img, self.map1_right, self.map2_right, cv2.INTER_LINEAR)
        
        return left_rectified, right_rectified
        
    def compute_disparity(self, left_img: np.ndarray, right_img: np.ndarray) -> np.ndarray:
        """
        计算视差图
        
        Args:
            left_img: 左图像
            right_img: 右图像
            
        Returns:
            视差图 (float32)
        """
        # 转换为灰度图
        left_img = np.asarray(left_img)
        right_img = np.asarray(right_img)
        if left_img.size == 0 or right_img.size == 0:
            return np.zeros((0, 0), dtype=np.float32)
        if left_img.ndim < 2 or right_img.ndim < 2:
            return np.zeros((0, 0), dtype=np.float32)
        if left_img.shape[:2] != right_img.shape[:2]:
            return np.zeros(left_img.shape[:2], dtype=np.float32)

        if len(left_img.shape) == 3:
            left_gray = cv2.cvtColor(left_img, cv2.COLOR_BGR2GRAY)
        else:
            left_gray = left_img
            
        if len(right_img.shape) == 3:
            right_gray = cv2.cvtColor(right_img, cv2.COLOR_BGR2GRAY)
        else:
            right_gray = right_img
            
        # 立体校正
        left_rect, right_rect = self.rectify_images(left_gray, right_gray)
        
        # 计算视差
        disparity = self.stereo_matcher.compute(left_rect, right_rect)
        
        # 转换为float32并归一化
        disparity = disparity.astype(np.float32) / 16.0
        
        return disparity
        
    def compute_depth(self, disparity: np.ndarray) -> np.ndarray:
        """
        从视差图计算深度图
        
        Args:
            disparity: 视差图
            
        Returns:
            深度图 (单位: 米)
        """
        try:
            disparity = np.asarray(disparity, dtype=np.float32)
        except (TypeError, ValueError):
            return np.zeros((0, 0), dtype=np.float32)
        if disparity.ndim != 2 or disparity.size == 0:
            return np.zeros((0, 0), dtype=np.float32)

        if self.Q is None:
            # 如果没有Q矩阵,使用简单公式: depth = baseline * focal / disparity
            baseline, focal_length = self._depth_projection_params()
            depth = np.zeros_like(disparity)
            mask = disparity > 0
            depth[mask] = (baseline * focal_length) / disparity[mask]
        else:
            # 使用Q矩阵进行重投影
            points_3d = cv2.reprojectImageTo3D(disparity, self.Q)
            depth = points_3d[:, :, 2]
            
        return depth
        
    def generate_point_cloud(self, depth: np.ndarray, color_img: np.ndarray) -> np.ndarray:
        """
        生成3D点云
        
        Args:
            depth: 深度图
            color_img: 彩色图像
            
        Returns:
            点云数组 (N, 6) - [x, y, z, r, g, b]
        """
        try:
            depth = np.asarray(depth, dtype=np.float32)
        except (TypeError, ValueError):
            return np.empty((0, 6), dtype=np.float32)
        color_img = np.asarray(color_img)
        if depth.ndim != 2 or depth.size == 0:
            return np.empty((0, 6), dtype=np.float32)
        if color_img.shape[:2] != depth.shape:
            return np.empty((0, 6), dtype=np.float32)

        h, w = depth.shape
        
        # 生成像素坐标网格
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        fx, fy, cx, cy = self._projection_params(w, h)
        
        # 计算3D坐标
        z = depth
        with np.errstate(divide="ignore", invalid="ignore"):
            x = (u - cx) * z / fx
            y = (v - cy) * z / fy
        
        # 过滤无效点
        valid_mask = np.isfinite(z) & (z > 0) & (z < self._max_depth_m())
        if not np.any(valid_mask):
            return np.empty((0, 6), dtype=np.float32)
        
        # 提取有效点
        points = np.stack([x[valid_mask], y[valid_mask], z[valid_mask]], axis=1)
        
        # 提取颜色
        if len(color_img.shape) == 3:
            colors = color_img[valid_mask] / 255.0
        else:
            colors = np.stack([color_img[valid_mask]] * 3, axis=1) / 255.0
            
        # 合并点云和颜色
        point_cloud = np.hstack([points, colors]).astype(np.float32, copy=False)
        
        return point_cloud
        
    def measure_distance(self, pixel_x: int, pixel_y: int, depth_map: np.ndarray) -> float:
        """
        测量指定像素的距离
        
        Args:
            pixel_x: 像素x坐标
            pixel_y: 像素y坐标
            depth_map: 深度图
            
        Returns:
            距离 (单位: 米)
        """
        try:
            depth_values = np.asarray(depth_map, dtype=np.float32)
        except (TypeError, ValueError):
            return 0.0
        if depth_values.ndim != 2 or depth_values.size == 0:
            return 0.0
        try:
            x = int(pixel_x)
            y = int(pixel_y)
        except (TypeError, ValueError, OverflowError):
            return 0.0
        if 0 <= y < depth_values.shape[0] and 0 <= x < depth_values.shape[1]:
            distance = float(depth_values[y, x])
            return distance if np.isfinite(distance) else 0.0
        return 0.0
        
    def process_stereo_pair(self, left_img: np.ndarray, right_img: np.ndarray) -> Dict:
        """
        处理双目图像对,返回完整结果
        
        Args:
            left_img: 左图像
            right_img: 右图像
            
        Returns:
            结果字典,包含:
                - disparity: 视差图
                - depth: 深度图
                - point_cloud: 点云 (可选)
        """
        # 计算视差
        disparity = self.compute_disparity(left_img, right_img)
        
        # 计算深度
        depth = self.compute_depth(disparity)
        
        # 生成点云 (可选)
        point_cloud = self.generate_point_cloud(depth, left_img)
        
        return {
            'disparity': disparity,
            'depth': depth,
            'point_cloud': point_cloud
        }
