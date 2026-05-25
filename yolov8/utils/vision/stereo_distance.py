#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
双目测距引擎 (Stereo Distance Engine)
基于视差原理计算目标的真实物理距离 (Z轴深度)。
"""

import numpy as np


class StereoMeasurer:
    """双目测距逻辑封装"""

    def __init__(self, focal_length: float = 800.0, baseline: float = 0.065):
        """
        Args:
            focal_length: 摄像头焦距 (像素单位) - 需要通过标定获得
            baseline: 左右摄像头中心点的物理距离 (米)
        """
        self.focal_length = focal_length
        self.baseline = baseline
        print(f"✓ 双目测距引擎已启动: Baseline={baseline}m, Focal={focal_length}px")

    def calculate_distance(self, xl: float, xr: float) -> float:
        """
        计算目标的物理距离
        Args:
            xl: 左图中目标的中心点 X 坐标
            xr: 右图中对应目标的中心点 X 坐标
        Returns:
            distance: 物体到摄像头的距离 (米)
        """
        # 计算视差 (Disparity)
        disparity = abs(xl - xr)

        # 避免除以零
        if disparity < 1e-6:
            return float("inf")

        # 测距公式: Z = (f * b) / d
        distance = (self.focal_length * self.baseline) / disparity
        return float(distance)

    def get_z_for_box(self, left_box, right_box) -> float:
        """
        根据左右图的检测框计算深度
        Args:
            left_box: [x, y, w, h] (归一化或像素)
            right_box: [x, y, w, h]
        """
        xl = left_box[0]
        xr = right_box[0]
        return self.calculate_distance(xl, xr)


def example_usage():
    # 典型基线 65mm, 焦距 800px
    measurer = StereoMeasurer(focal_length=800.0, baseline=0.065)
    # 假设左图中目标中心在 320px, 右图由于视差在 300px
    dist = measurer.calculate_distance(320, 300)
    print(f"目标距离: {dist:.2f} 米")
