#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
单目深度估计统一接口
Monocular Depth Estimation Unified Interface

功能:
- 统一的单目深度估计接口
- 支持多种后端 (MiDaS, 传统方法)
- 自动降级
"""

import cv2
import numpy as np
from typing import Optional, Dict

try:
    from .midas_depth import MiDaSDepthEstimator
except ImportError:
    MiDaSDepthEstimator = None


class MonocularDepthEstimator:
    """单目深度估计器 (统一接口)"""
    
    def __init__(self, backend: str = 'midas', model_type: str = 'DPT_Hybrid'):
        """
        初始化单目深度估计器
        
        Args:
            backend: 后端类型 ('midas', 'traditional')
            model_type: 模型类型 (仅MiDaS)
        """
        self.backend = backend
        self.model_type = model_type
        self.estimator = None
        
        self._init_backend()
        
    def _init_backend(self):
        """初始化后端"""
        if self.backend == 'midas':
            if MiDaSDepthEstimator is None:
                print("⚠️ MiDaS不可用,降级到传统方法")
                self.backend = 'traditional'
            else:
                try:
                    self.estimator = MiDaSDepthEstimator(self.model_type)
                    # 延迟加载模型,在首次使用时加载
                except Exception as e:
                    print(f"⚠️ MiDaS初始化失败: {e},降级到传统方法")
                    self.backend = 'traditional'
                    
    def estimate_depth(self, image: np.ndarray) -> np.ndarray:
        """
        估计深度
        
        Args:
            image: 输入图像
            
        Returns:
            深度图
        """
        if self.backend == 'midas' and self.estimator is not None:
            return self.estimator.estimate_depth(image, normalize=True)
        else:
            # 传统方法降级方案
            return self._traditional_depth_estimation(image)
            
    def _traditional_depth_estimation(self, image: np.ndarray) -> np.ndarray:
        """
        传统深度估计方法 (降级方案)
        
        使用简单的边缘检测和模糊作为深度线索
        
        Args:
            image: 输入图像
            
        Returns:
            深度图 (0-1范围)
        """
        # 转换为灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
            
        # 边缘检测
        edges = cv2.Canny(gray, 50, 150)
        
        # 模糊边缘图
        depth = cv2.GaussianBlur(edges.astype(np.float32), (21, 21), 0)
        
        # 归一化
        if depth.max() > 0:
            depth = depth / depth.max()
            
        return depth
        
    def process_image(self, image: np.ndarray, max_distance: float = 10.0) -> Dict:
        """
        处理图像
        
        Args:
            image: 输入图像
            max_distance: 最大距离
            
        Returns:
            结果字典
        """
        if self.backend == 'midas' and self.estimator is not None:
            return self.estimator.process_image(image, max_distance)
        else:
            # 传统方法
            depth_normalized = self.estimate_depth(image)
            depth_meters = max_distance * (1.0 - depth_normalized)
            depth_colored = cv2.applyColorMap(
                (depth_normalized * 255).astype(np.uint8),
                cv2.COLORMAP_INFERNO
            )
            
            return {
                'depth_normalized': depth_normalized,
                'depth_meters': depth_meters,
                'depth_colored': depth_colored
            }
            
    def get_backend_info(self) -> Dict:
        """
        获取后端信息
        
        Returns:
            后端信息字典
        """
        info = {
            'backend': self.backend,
            'model_type': self.model_type if self.backend == 'midas' else 'N/A',
            'is_loaded': False
        }
        
        if self.backend == 'midas' and self.estimator is not None:
            info['is_loaded'] = self.estimator.is_loaded
            
        return info
