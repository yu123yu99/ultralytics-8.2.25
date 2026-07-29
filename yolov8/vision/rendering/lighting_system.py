#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
光照系统
Lighting System

功能:
- 方向光
- 点光源
- 聚光灯
- 阴影映射
"""

import numpy as np
from typing import List, Tuple
from dataclasses import dataclass

_EPSILON = 1e-8


def _normalize_vector(vector: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float64)
    norm = np.linalg.norm(array)
    if norm > _EPSILON:
        return array / norm

    if fallback is not None:
        fallback_array = np.asarray(fallback, dtype=np.float64)
        fallback_norm = np.linalg.norm(fallback_array)
        if fallback_norm > _EPSILON:
            return fallback_array / fallback_norm

    return np.zeros_like(array, dtype=np.float64)


@dataclass
class Light:
    """光源基类"""
    position: np.ndarray  # 位置
    color: np.ndarray     # 颜色 (RGB)
    intensity: float      # 强度
    enabled: bool = True


class DirectionalLight(Light):
    """方向光"""
    direction: np.ndarray  # 方向向量
    
    def __init__(self, direction: np.ndarray, color: np.ndarray = None, intensity: float = 1.0):
        if color is None:
            color = np.array([1.0, 1.0, 1.0])
        super().__init__(
            position=np.zeros(3),
            color=color,
            intensity=intensity
        )
        self.direction = _normalize_vector(direction, fallback=np.array([0.0, 0.0, -1.0]))


class PointLight(Light):
    """点光源"""
    attenuation: Tuple[float, float, float]  # 衰减系数 (常数, 线性, 二次)
    
    def __init__(self, position: np.ndarray, color: np.ndarray = None, 
                 intensity: float = 1.0, attenuation: Tuple[float, float, float] = (1.0, 0.09, 0.032)):
        if color is None:
            color = np.array([1.0, 1.0, 1.0])
        super().__init__(
            position=position,
            color=color,
            intensity=intensity
        )
        self.attenuation = attenuation


class SpotLight(Light):
    """聚光灯"""
    direction: np.ndarray
    cutoff_angle: float      # 切光角 (度)
    outer_cutoff_angle: float  # 外切光角 (度)
    
    def __init__(self, position: np.ndarray, direction: np.ndarray,
                 color: np.ndarray = None, intensity: float = 1.0,
                 cutoff_angle: float = 12.5, outer_cutoff_angle: float = 17.5,
                 attenuation: Tuple[float, float, float] = (1.0, 0.09, 0.032)):
        if color is None:
            color = np.array([1.0, 1.0, 1.0])
        super().__init__(
            position=position,
            color=color,
            intensity=intensity
        )
        self.direction = _normalize_vector(direction, fallback=np.array([0.0, 0.0, -1.0]))
        self.cutoff_angle = cutoff_angle
        self.outer_cutoff_angle = outer_cutoff_angle
        self.attenuation = attenuation


class LightingSystem:
    """光照系统"""
    
    def __init__(self):
        """初始化光照系统"""
        self.directional_lights: List[DirectionalLight] = []
        self.point_lights: List[PointLight] = []
        self.spot_lights: List[SpotLight] = []
        
        # 环境光
        self.ambient_color = np.array([0.2, 0.2, 0.2])
        self.ambient_intensity = 0.3
        
        # 添加默认光源
        self._setup_default_lights()
        
    def _setup_default_lights(self):
        """设置默认光源"""
        # 主方向光 (模拟太阳)
        main_light = DirectionalLight(
            direction=np.array([1.0, 1.0, -1.0]),
            color=np.array([1.0, 1.0, 0.9]),
            intensity=0.8
        )
        self.add_directional_light(main_light)
        
        # 填充光
        fill_light = DirectionalLight(
            direction=np.array([-1.0, -0.5, -0.5]),
            color=np.array([0.5, 0.5, 0.6]),
            intensity=0.3
        )
        self.add_directional_light(fill_light)
        
    def add_directional_light(self, light: DirectionalLight):
        """添加方向光"""
        self.directional_lights.append(light)
        
    def add_point_light(self, light: PointLight):
        """添加点光源"""
        self.point_lights.append(light)
        
    def add_spot_light(self, light: SpotLight):
        """添加聚光灯"""
        self.spot_lights.append(light)
        
    def remove_all_lights(self):
        """移除所有光源"""
        self.directional_lights.clear()
        self.point_lights.clear()
        self.spot_lights.clear()
        
    def calculate_lighting(self, position: np.ndarray, normal: np.ndarray, 
                          view_dir: np.ndarray) -> np.ndarray:
        """
        计算光照 (Phong模型)
        
        Args:
            position: 表面位置
            normal: 表面法线
            view_dir: 视线方向
            
        Returns:
            光照颜色 (RGB)
        """
        # 环境光
        normal = _normalize_vector(normal, fallback=np.array([0.0, 0.0, 1.0]))
        view_dir = _normalize_vector(view_dir, fallback=np.array([0.0, 0.0, 1.0]))

        result = self.ambient_color * self.ambient_intensity
        
        # 方向光
        for light in self.directional_lights:
            if not light.enabled:
                continue
            result += self._calculate_directional_light(light, normal, view_dir)
            
        # 点光源
        for light in self.point_lights:
            if not light.enabled:
                continue
            result += self._calculate_point_light(light, position, normal, view_dir)
            
        # 聚光灯
        for light in self.spot_lights:
            if not light.enabled:
                continue
            result += self._calculate_spot_light(light, position, normal, view_dir)
            
        return np.clip(result, 0.0, 1.0)
        
    def _calculate_directional_light(self, light: DirectionalLight, 
                                    normal: np.ndarray, view_dir: np.ndarray) -> np.ndarray:
        """计算方向光"""
        # 漫反射
        light_dir = -light.direction
        diff = max(np.dot(normal, light_dir), 0.0)
        diffuse = light.color * diff * light.intensity
        
        # 镜面反射
        reflect_dir = 2 * np.dot(normal, light_dir) * normal - light_dir
        spec = max(np.dot(view_dir, reflect_dir), 0.0) ** 32
        specular = light.color * spec * light.intensity * 0.5
        
        return diffuse + specular
        
    def _calculate_point_light(self, light: PointLight, position: np.ndarray,
                               normal: np.ndarray, view_dir: np.ndarray) -> np.ndarray:
        """计算点光源"""
        # 光线方向和距离
        light_vec = light.position - position
        distance = max(np.linalg.norm(light_vec), _EPSILON)
        light_dir = _normalize_vector(light_vec, fallback=normal)
        
        # 衰减
        const, linear, quad = light.attenuation
        attenuation = 1.0 / (const + linear * distance + quad * distance * distance)
        
        # 漫反射
        diff = max(np.dot(normal, light_dir), 0.0)
        diffuse = light.color * diff * light.intensity * attenuation
        
        # 镜面反射
        reflect_dir = 2 * np.dot(normal, light_dir) * normal - light_dir
        spec = max(np.dot(view_dir, reflect_dir), 0.0) ** 32
        specular = light.color * spec * light.intensity * attenuation * 0.5
        
        return diffuse + specular
        
    def _calculate_spot_light(self, light: SpotLight, position: np.ndarray,
                             normal: np.ndarray, view_dir: np.ndarray) -> np.ndarray:
        """计算聚光灯"""
        # 光线方向
        light_vec = light.position - position
        distance = max(np.linalg.norm(light_vec), _EPSILON)
        light_dir = _normalize_vector(light_vec, fallback=normal)
        
        # 检查是否在聚光范围内
        theta = np.arccos(np.clip(np.dot(light_dir, -light.direction), -1.0, 1.0))
        cutoff_rad = np.radians(light.cutoff_angle)
        outer_cutoff_rad = np.radians(light.outer_cutoff_angle)
        
        if theta > outer_cutoff_rad:
            return np.zeros(3)
            
        # 边缘平滑
        if outer_cutoff_rad <= cutoff_rad:
            intensity = 1.0 if theta <= cutoff_rad else 0.0
        else:
            edge_width = outer_cutoff_rad - cutoff_rad
            intensity = np.clip((outer_cutoff_rad - theta) / edge_width, 0.0, 1.0)

        const, linear, quad = light.attenuation
        attenuation = 1.0 / (const + linear * distance + quad * distance * distance)
        
        # 漫反射
        diff = max(np.dot(normal, light_dir), 0.0)
        diffuse = light.color * diff * light.intensity * intensity * attenuation
        
        # 镜面反射
        reflect_dir = 2 * np.dot(normal, light_dir) * normal - light_dir
        spec = max(np.dot(view_dir, reflect_dir), 0.0) ** 32
        specular = light.color * spec * light.intensity * intensity * attenuation * 0.5
        
        return diffuse + specular
