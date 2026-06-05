#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for AutoGroundCalibrator RANSAC plane fitting and geometry calculation."""

import sys
import unittest
import logging
from pathlib import Path
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

logger = logging.getLogger(__name__)

from yolov8.vision.ground_calibration import AutoGroundCalibrator


class TestAutoGroundCalibration(unittest.TestCase):
    def test_calibrator_empty_and_invalid_inputs(self):
        calibrator = AutoGroundCalibrator(cfg=None)
        
        # 1. 测试空深度图输入
        self.assertIsNone(calibrator.calibrate_ground(None))
        self.assertIsNone(calibrator.calibrate_ground(np.zeros((0, 0))))

        # 2. 测试全部为 0 的深度图（不满足 RANSAC 有效采样点要求）
        zero_depth = np.zeros((100, 100), dtype=np.float32)
        self.assertIsNone(calibrator.calibrate_ground(zero_depth))

    def test_calibrator_perfect_plane_reconstruction(self):
        """
        构建一个数学上完美的倾斜平面深度图：
        高度为 2.0 米，相机向下倾斜 30 度。
        验证 RANSAC 标定器能够成功解算回这两个值。
        """
        # 相机内参
        fx, fy = 600.0, 600.0
        cx, cy = 320.0, 240.0
        
        mock_cfg = {
            "vision.camera.fx": fx,
            "vision.camera.fy": fy,
            "vision.camera.cx": cx,
            "vision.camera.cy": cy,
        }
        calibrator = AutoGroundCalibrator(cfg=mock_cfg)

        # 图像分辨率
        width, height = 640, 480
        depth_map = np.zeros((height, width), dtype=np.float32)

        # 设定真实地平面参数：高度 H = 2.0 米，仰角 pitch = 30.0 度
        # 平面法向量 n = [0, -cos(30), sin(30)] = [0, -0.866025, 0.5]
        # 在相机坐标系下，地面上的点 P = [x, y, z] 满足平面方程:
        # n_x * x + n_y * y + n_z * z + H = 0
        # 0 * x - cos(30)*y + sin(30)*z + H_plane = 0
        # 这里 D = -H = -2.0。法向量方向朝天花板：[0, -cos(30), cos(30)] 也就是 [0, -0.866, 0.5] 乘以合适系数
        # 具体来说，如果相机俯仰角为 theta = 30度（向下看为 30 度）：
        # 地面法向量指向天方向，在相机坐标系中： n_c = [0, -cos(30), -sin(30)]
        # 平面方程: 0 * x - cos(30)*y - sin(30)*z + height_m = 0
        # 从而有: z = (height_m - cos(30)*y) / sin(30)
        # 我们用这个几何约束生成每个像素的深度值
        height_m_target = 2.0
        pitch_deg_target = 30.0
        pitch_rad = np.radians(pitch_deg_target)
        cos_p = np.cos(pitch_rad)
        sin_p = np.sin(pitch_rad)

        for v in range(height):
            for u in range(width):
                # 仅为下半部分（地面区）生成点
                if v < height * 0.6:
                    continue
                # 计算相机系下的归一化射线坐标
                y_ray = (v - cy) / fy
                # 根据平面方程: 0*xc + (-cos_p)*yc + (-sin_p)*zc + height_m = 0
                # yc = y_ray * zc
                # (-cos_p * y_ray - sin_p) * zc + height_m = 0
                # zc = height_m / (cos_p * y_ray + sin_p)
                denominator = cos_p * y_ray + sin_p
                if denominator > 0.05:
                    depth_map[v, u] = height_m_target / denominator

        # 运行标定器解算
        res = calibrator.calibrate_ground(depth_map)
        
        self.assertIsNotNone(res)
        pitch_est, height_est = res
        
        # 验证解算精度：高度误差在 0.08 米以内，俯仰角误差在 2.5 度以内
        logger.info(f"Target Height: {height_m_target}m, Estimated: {height_est:.3f}m")
        logger.info(f"Target Pitch: {pitch_deg_target}°, Estimated: {pitch_est:.2f}°")
        
        self.assertLess(abs(height_est - height_m_target), 0.08)
        self.assertLess(abs(pitch_est - pitch_deg_target), 2.5)


if __name__ == "__main__":
    unittest.main()
