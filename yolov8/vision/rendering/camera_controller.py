#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
相机控制器
Camera Controller

功能:
- 相机位置控制
- 旋转和缩放
- 视角切换
"""

import numpy as np
from typing import Tuple, List, Optional


class CameraController:
    """3D相机控制器"""
    
    def __init__(self, cfg=None):
        """初始化相机控制器"""
        self.cfg = cfg
        
        # 从配置中获取初始值，杜绝硬编码
        init_pos = self._get_cfg("vision.radar_3d.camera.init_position", [0.0, -30.0, 20.0])
        init_target = self._get_cfg("vision.radar_3d.camera.init_target", [0.0, 0.0, 0.0])
        init_up = self._get_cfg("vision.radar_3d.camera.init_up", [0.0, 0.0, 1.0])
        
        self.position = np.array(init_pos, dtype=np.float32)
        self.target = np.array(init_target, dtype=np.float32)
        self.up = np.array(init_up, dtype=np.float32)
        
        self.azimuth = float(self._get_cfg("vision.radar_3d.camera.init_azimuth", 0.0))
        self.elevation = float(self._get_cfg("vision.radar_3d.camera.init_elevation", 30.0))
        self.distance = float(self._get_cfg("vision.radar_3d.camera.init_distance", 30.0))
        self.fov = float(self._get_cfg("vision.radar_3d.camera.fov", 45.0))
        
        # 鼠标控制状态
        self.last_mouse_pos = None
        
    def _get_cfg(self, key: str, default):
        """辅助方法从配置代理中读取参数"""
        if self.cfg is not None:
            val = self.cfg.get(key)
            if val is not None:
                return val
        return default
        
    def rotate(self, delta_azimuth: float, delta_elevation: float):
        """
        旋转相机
        
        Args:
            delta_azimuth: 方位角变化 (度)
            delta_elevation: 俯仰角变化 (度)
        """
        self.azimuth += delta_azimuth
        self.elevation += delta_elevation
        
        # 限制俯仰角，从配置读取
        min_elev = float(self._get_cfg("vision.radar_3d.camera.min_elevation", -89.0))
        max_elev = float(self._get_cfg("vision.radar_3d.camera.max_elevation", 89.0))
        self.elevation = np.clip(self.elevation, min_elev, max_elev)
        
        # 归一化方位角
        self.azimuth = self.azimuth % 360.0
        
        self._update_position()
        
    def zoom(self, delta: float):
        """
        缩放
        
        Args:
            delta: 距离变化
        """
        self.distance += delta
        min_dist = float(self._get_cfg("vision.radar_3d.camera.min_distance", 5.0))
        max_dist = float(self._get_cfg("vision.radar_3d.camera.max_distance", 100.0))
        self.distance = np.clip(self.distance, min_dist, max_dist)
        self._update_position()
        
    def pan(self, delta_x: float, delta_y: float):
        """
        平移
        
        Args:
            delta_x, delta_y: 平移量
        """
        # 计算相机的右向量和上向量
        forward = self.target - self.position
        forward = forward / np.linalg.norm(forward)
        
        right = np.cross(forward, self.up)
        right = right / np.linalg.norm(right)
        
        up = np.cross(right, forward)
        
        # 平移目标点
        self.target += right * delta_x + up * delta_y
        
        self._update_position()
        
    def _update_position(self):
        """根据球坐标更新相机位置"""
        # 转换为弧度
        azimuth_rad = np.radians(self.azimuth)
        elevation_rad = np.radians(self.elevation)
        
        # 球坐标转笛卡尔坐标
        x = self.distance * np.cos(elevation_rad) * np.sin(azimuth_rad)
        y = self.distance * np.cos(elevation_rad) * np.cos(azimuth_rad)
        z = self.distance * np.sin(elevation_rad)
        
        self.position = self.target + np.array([x, y, z], dtype=np.float32)
        
    def get_view_matrix(self) -> np.ndarray:
        """
        获取视图矩阵
        
        Returns:
            4x4视图矩阵
        """
        # 计算方向向量
        forward = self.target - self.position
        forward = forward / np.linalg.norm(forward)
        
        # 计算右向量
        right = np.cross(forward, self.up)
        right = right / np.linalg.norm(right)
        
        # 计算上向量
        up = np.cross(right, forward)
        
        # 构建视图矩阵
        view_matrix = np.eye(4, dtype=np.float32)
        view_matrix[0, :3] = right
        view_matrix[1, :3] = up
        view_matrix[2, :3] = -forward
        view_matrix[:3, 3] = -np.array([
            np.dot(right, self.position),
            np.dot(up, self.position),
            np.dot(-forward, self.position)
        ])
        
        return view_matrix
        
    def get_projection_matrix(self, aspect_ratio: float, near: float = None, far: float = None) -> np.ndarray:
        """
        获取透视投影矩阵
        """
        near_val = float(self._get_cfg("vision.radar_3d.camera.near_clip", 0.1)) if near is None else near
        far_val = float(self._get_cfg("vision.radar_3d.camera.far_clip", 100.0)) if far is None else far
        
        fov_rad = np.radians(self.fov)
        f = 1.0 / np.tan(fov_rad / 2.0)
        
        projection_matrix = np.zeros((4, 4), dtype=np.float32)
        projection_matrix[0, 0] = f / aspect_ratio
        projection_matrix[1, 1] = f
        projection_matrix[2, 2] = (far_val + near_val) / (near_val - far_val)
        projection_matrix[2, 3] = (2.0 * far_val * near_val) / (near_val - far_val)
        projection_matrix[3, 2] = -1.0
        
        return projection_matrix
        
    def handle_mouse_press(self, x: int, y: int):
        """处理鼠标按下"""
        self.last_mouse_pos = (x, y)
        
    def handle_mouse_move(self, x: int, y: int, left_button: bool = False, right_button: bool = False):
        """
        处理鼠标移动
        """
        if self.last_mouse_pos is None:
            self.last_mouse_pos = (x, y)
            return
            
        dx = x - self.last_mouse_pos[0]
        dy = y - self.last_mouse_pos[1]
        
        rot_sens = float(self._get_cfg("vision.radar_3d.camera.rotate_sensitivity", 0.5))
        pan_sens = float(self._get_cfg("vision.radar_3d.camera.pan_sensitivity", 0.05))
        
        if left_button:
            # 左键旋转
            self.rotate(dx * rot_sens, -dy * rot_sens)
        elif right_button:
            # 右键平移
            self.pan(-dx * pan_sens, dy * pan_sens)
            
        self.last_mouse_pos = (x, y)
        
    def handle_mouse_release(self):
        """处理鼠标释放"""
        self.last_mouse_pos = None
        
    def handle_wheel(self, delta: int):
        """
        处理鼠标滚轮
        """
        zoom_sens = float(self._get_cfg("vision.radar_3d.camera.zoom_sensitivity", 0.1))
        self.zoom(-delta * zoom_sens)
        
    def reset(self):
        """重置相机"""
        self.azimuth = float(self._get_cfg("vision.radar_3d.camera.init_azimuth", 0.0))
        self.elevation = float(self._get_cfg("vision.radar_3d.camera.init_elevation", 30.0))
        self.distance = float(self._get_cfg("vision.radar_3d.camera.init_distance", 30.0))
        self.target = np.array(self._get_cfg("vision.radar_3d.camera.init_target", [0.0, 0.0, 0.0]), dtype=np.float32)
        self._update_position()
        
    def set_preset_view(self, preset: str):
        """
        设置预设视角
        """
        if preset == 'top':
            preset_val = self._get_cfg("vision.radar_3d.camera.preset_top", [0.0, 89.0])
        elif preset == 'front':
            preset_val = self._get_cfg("vision.radar_3d.camera.preset_front", [0.0, 0.0])
        elif preset == 'side':
            preset_val = self._get_cfg("vision.radar_3d.camera.preset_side", [90.0, 0.0])
        elif preset == 'isometric':
            preset_val = self._get_cfg("vision.radar_3d.camera.preset_isometric", [45.0, 35.264])
        else:
            return
            
        self.azimuth = float(preset_val[0])
        self.elevation = float(preset_val[1])
        
        self._update_position()
