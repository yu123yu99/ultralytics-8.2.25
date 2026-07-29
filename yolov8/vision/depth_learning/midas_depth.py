#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MiDaS深度估计模块
MiDaS Depth Estimation Module

功能:
- MiDaS模型加载
- 单目深度估计
- 深度图后处理
- GPU加速推理
"""

import cv2
import numpy as np
from typing import ClassVar, Optional
import warnings

# 延迟导入PyTorch,避免启动时加载
torch = None
midas = None


class MiDaSDepthEstimator:
    """MiDaS深度估计器"""
    
    # 支持的模型类型
    MODEL_TYPES: ClassVar[dict[str, str]] = {
        'DPT_Large': 'DPT_Large',           # 最精确,最慢
        'DPT_Hybrid': 'DPT_Hybrid',         # 平衡
        'MiDaS_small': 'MiDaS_small',       # 最快,精度较低
    }
    
    def __init__(self, model_type: str = 'DPT_Hybrid', device: Optional[str] = None):
        """
        初始化MiDaS深度估计器
        
        Args:
            model_type: 模型类型 ('DPT_Large', 'DPT_Hybrid', 'MiDaS_small')
            device: 设备 ('cuda', 'cpu', None=自动检测)
        """
        self.model_type = model_type
        self.model = None
        self.transform = None
        self.device = device
        
        # 模型状态
        self.is_loaded = False
        
    def _import_torch(self):
        """延迟导入PyTorch"""
        global torch
        if torch is None:
            try:
                import torch as _torch
                torch = _torch
            except ImportError as exc:
                raise ImportError(
                    "PyTorch未安装。请运行: pip install torch torchvision"
                ) from exc
                
    def load_model(self) -> bool:
        """
        加载MiDaS模型
        
        Returns:
            是否成功加载
        """
        if self.is_loaded:
            return True
            
        try:
            self._import_torch()
            
            # 确定设备
            if self.device is None:
                self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
            
            print(f"正在加载MiDaS模型: {self.model_type} (设备: {self.device})")
            
            # 从torch hub加载模型
            self.model = torch.hub.load(
                'intel-isl/MiDaS',
                self.model_type,
                pretrained=True
            )
            
            # 移动到设备
            self.model.to(self.device)
            self.model.eval()
            
            # 加载对应的transform
            midas_transforms = torch.hub.load('intel-isl/MiDaS', 'transforms')
            
            if self.model_type in ['DPT_Large', 'DPT_Hybrid']:
                self.transform = midas_transforms.dpt_transform
            else:
                self.transform = midas_transforms.small_transform
                
            self.is_loaded = True
            print("✅ MiDaS模型加载成功!")
            return True
            
        except Exception as e:
            print(f"❌ MiDaS模型加载失败: {e}")
            warnings.warn(f"MiDaS模型加载失败,将使用降级方案: {e}", stacklevel=2)
            return False
            
    def estimate_depth(self, image: np.ndarray, normalize: bool = True) -> np.ndarray:
        """
        估计深度
        
        Args:
            image: 输入图像 (BGR格式)
            normalize: 是否归一化深度图
            
        Returns:
            深度图 (单通道,float32)
        """
        if not self.is_loaded:
            if not self.load_model():
                # 降级方案:返回全零深度图
                return np.zeros(image.shape[:2], dtype=np.float32)
        
        try:
            # 转换为RGB
            img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # 应用transform
            input_batch = self.transform(img_rgb).to(self.device)
            
            # 推理
            with torch.no_grad():
                prediction = self.model(input_batch)
                
                # 调整大小到原始尺寸
                prediction = torch.nn.functional.interpolate(
                    prediction.unsqueeze(1),
                    size=img_rgb.shape[:2],
                    mode='bicubic',
                    align_corners=False
                ).squeeze()
                
            # 转换为numpy
            depth = prediction.cpu().numpy()
            
            # 归一化
            if normalize:
                depth = self._normalize_depth(depth)
                
            return depth
            
        except Exception as e:
            print(f"深度估计失败: {e}")
            return np.zeros(image.shape[:2], dtype=np.float32)
            
    def _normalize_depth(self, depth: np.ndarray) -> np.ndarray:
        """
        归一化深度图
        
        Args:
            depth: 原始深度图
            
        Returns:
            归一化后的深度图 (0-1范围)
        """
        depth_min = depth.min()
        depth_max = depth.max()
        
        if depth_max - depth_min > 1e-6:
            depth_normalized = (depth - depth_min) / (depth_max - depth_min)
        else:
            depth_normalized = np.zeros_like(depth)
            
        return depth_normalized
        
    def depth_to_meters(self, depth: np.ndarray, max_distance: float = 10.0) -> np.ndarray:
        """
        将归一化深度转换为米制距离
        
        Args:
            depth: 归一化深度图 (0-1)
            max_distance: 最大距离 (米)
            
        Returns:
            距离图 (米)
        """
        # MiDaS输出的是逆深度,需要反转
        # 归一化深度值越大,实际距离越近
        distance = max_distance * (1.0 - depth)
        return distance
        
    def visualize_depth(self, depth: np.ndarray, colormap: int = cv2.COLORMAP_INFERNO) -> np.ndarray:
        """
        可视化深度图
        
        Args:
            depth: 深度图 (0-1范围)
            colormap: OpenCV颜色映射
            
        Returns:
            彩色深度图 (BGR格式)
        """
        # 转换为uint8
        depth_uint8 = (depth * 255).astype(np.uint8)
        
        # 应用颜色映射
        depth_colored = cv2.applyColorMap(depth_uint8, colormap)
        
        return depth_colored
        
    def process_image(self, image: np.ndarray, max_distance: float = 10.0) -> dict:
        """
        处理图像,返回完整结果
        
        Args:
            image: 输入图像
            max_distance: 最大距离 (米)
            
        Returns:
            结果字典,包含:
                - depth_normalized: 归一化深度图 (0-1)
                - depth_meters: 距离图 (米)
                - depth_colored: 彩色深度图
        """
        # 估计深度
        depth_normalized = self.estimate_depth(image, normalize=True)
        
        # 转换为米制
        depth_meters = self.depth_to_meters(depth_normalized, max_distance)
        
        # 可视化
        depth_colored = self.visualize_depth(depth_normalized)
        
        return {
            'depth_normalized': depth_normalized,
            'depth_meters': depth_meters,
            'depth_colored': depth_colored
        }
        
    def get_depth_at_point(self, depth_meters: np.ndarray, x: int, y: int) -> float:
        """
        获取指定点的深度
        
        Args:
            depth_meters: 距离图
            x, y: 像素坐标
            
        Returns:
            深度值 (米)
        """
        h, w = depth_meters.shape
        if 0 <= y < h and 0 <= x < w:
            return float(depth_meters[y, x])
        return 0.0
        
    def unload_model(self):
        """卸载模型,释放内存"""
        if self.model is not None:
            del self.model
            self.model = None
            
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        self.is_loaded = False
        print("MiDaS模型已卸载")
