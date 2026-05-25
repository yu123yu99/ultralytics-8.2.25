#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
高级交互系统
Advanced Interaction System

功能:
- 目标选择
- 信息标签
- 测量工具
- 拾取检测
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass


@dataclass
class SelectableObject:
    """可选择对象"""
    object_id: str
    position: np.ndarray
    size: float
    label: str
    metadata: Dict = None
    selected: bool = False
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class ObjectPicker:
    """对象拾取器"""
    
    def __init__(self):
        """初始化拾取器"""
        self.objects: Dict[str, SelectableObject] = {}
        self.selected_objects: List[str] = []
        
    def add_object(self, obj: SelectableObject):
        """添加对象"""
        self.objects[obj.object_id] = obj
        
    def remove_object(self, object_id: str):
        """移除对象"""
        if object_id in self.objects:
            del self.objects[object_id]
        if object_id in self.selected_objects:
            self.selected_objects.remove(object_id)
            
    def pick_object(self, ray_origin: np.ndarray, ray_direction: np.ndarray) -> Optional[str]:
        """
        射线拾取对象
        
        Args:
            ray_origin: 射线起点
            ray_direction: 射线方向
            
        Returns:
            对象ID,如果没有拾取到返回None
        """
        min_distance = float('inf')
        picked_id = None
        
        for obj_id, obj in self.objects.items():
            # 简化的球体碰撞检测
            distance = self._ray_sphere_intersection(
                ray_origin, ray_direction, obj.position, obj.size
            )
            
            if distance is not None and distance < min_distance:
                min_distance = distance
                picked_id = obj_id
                
        return picked_id
        
    def _ray_sphere_intersection(self, ray_origin: np.ndarray, ray_direction: np.ndarray,
                                 sphere_center: np.ndarray, sphere_radius: float) -> Optional[float]:
        """
        射线-球体相交检测
        
        Returns:
            交点距离,如果不相交返回None
        """
        oc = ray_origin - sphere_center
        a = np.dot(ray_direction, ray_direction)
        b = 2.0 * np.dot(oc, ray_direction)
        c = np.dot(oc, oc) - sphere_radius * sphere_radius
        
        discriminant = b * b - 4 * a * c
        
        if discriminant < 0:
            return None
            
        t = (-b - np.sqrt(discriminant)) / (2.0 * a)
        
        if t < 0:
            return None
            
        return t
        
    def select_object(self, object_id: str, multi_select: bool = False):
        """
        选择对象
        
        Args:
            object_id: 对象ID
            multi_select: 是否多选
        """
        if object_id not in self.objects:
            return
            
        if not multi_select:
            # 清除之前的选择
            for obj_id in self.selected_objects:
                if obj_id in self.objects:
                    self.objects[obj_id].selected = False
            self.selected_objects.clear()
            
        # 选择对象
        self.objects[object_id].selected = True
        if object_id not in self.selected_objects:
            self.selected_objects.append(object_id)
            
    def deselect_object(self, object_id: str):
        """取消选择对象"""
        if object_id in self.objects:
            self.objects[object_id].selected = False
        if object_id in self.selected_objects:
            self.selected_objects.remove(object_id)
            
    def clear_selection(self):
        """清除所有选择"""
        for obj_id in self.selected_objects:
            if obj_id in self.objects:
                self.objects[obj_id].selected = False
        self.selected_objects.clear()
        
    def get_selected_objects(self) -> List[SelectableObject]:
        """获取选中的对象"""
        return [self.objects[obj_id] for obj_id in self.selected_objects if obj_id in self.objects]


class InfoLabel:
    """信息标签"""
    
    def __init__(self, object_id: str, position: np.ndarray, text: str):
        """
        初始化信息标签
        
        Args:
            object_id: 关联对象ID
            position: 3D位置
            text: 显示文本
        """
        self.object_id = object_id
        self.position = position.copy()
        self.text = text
        self.visible = True
        self.offset = np.array([0.0, 0.0, 1.0])  # 标签偏移
        
    def get_screen_position(self, view_matrix: np.ndarray, 
                           projection_matrix: np.ndarray,
                           viewport: Tuple[int, int, int, int]) -> Optional[Tuple[int, int]]:
        """
        获取屏幕坐标
        
        Args:
            view_matrix: 视图矩阵
            projection_matrix: 投影矩阵
            viewport: 视口 (x, y, width, height)
            
        Returns:
            屏幕坐标 (x, y),如果在视野外返回None
        """
        # 世界坐标转裁剪坐标
        pos_4d = np.append(self.position + self.offset, 1.0)
        clip_pos = projection_matrix @ view_matrix @ pos_4d
        
        # 透视除法
        if clip_pos[3] == 0:
            return None
            
        ndc = clip_pos[:3] / clip_pos[3]
        
        # 检查是否在视野内
        if not (-1 <= ndc[0] <= 1 and -1 <= ndc[1] <= 1 and -1 <= ndc[2] <= 1):
            return None
            
        # NDC转屏幕坐标
        x = viewport[0] + (ndc[0] + 1) * viewport[2] / 2
        y = viewport[1] + (1 - ndc[1]) * viewport[3] / 2
        
        return (int(x), int(y))


class MeasurementTool:
    """测量工具"""
    
    def __init__(self):
        """初始化测量工具"""
        self.measurements: List[Dict] = []
        self.current_measurement = None
        
    def start_measurement(self, point: np.ndarray):
        """
        开始测量
        
        Args:
            point: 起点
        """
        self.current_measurement = {
            'start': point.copy(),
            'end': None,
            'distance': 0.0
        }
        
    def update_measurement(self, point: np.ndarray):
        """
        更新测量
        
        Args:
            point: 当前点
        """
        if self.current_measurement is None:
            return
            
        self.current_measurement['end'] = point.copy()
        self.current_measurement['distance'] = np.linalg.norm(
            point - self.current_measurement['start']
        )
        
    def finish_measurement(self):
        """完成测量"""
        if self.current_measurement is not None and self.current_measurement['end'] is not None:
            self.measurements.append(self.current_measurement.copy())
        self.current_measurement = None
        
    def cancel_measurement(self):
        """取消测量"""
        self.current_measurement = None
        
    def clear_measurements(self):
        """清除所有测量"""
        self.measurements.clear()
        self.current_measurement = None
        
    def get_all_measurements(self) -> List[Dict]:
        """获取所有测量"""
        result = self.measurements.copy()
        if self.current_measurement is not None:
            result.append(self.current_measurement)
        return result


class InteractionManager:
    """交互管理器"""
    
    def __init__(self):
        """初始化交互管理器"""
        self.picker = ObjectPicker()
        self.labels: Dict[str, InfoLabel] = {}
        self.measurement_tool = MeasurementTool()
        
        # 交互模式
        self.mode = 'select'  # 'select', 'measure', 'none'
        
    def set_mode(self, mode: str):
        """设置交互模式"""
        self.mode = mode
        
    def add_object(self, obj: SelectableObject):
        """添加可选择对象"""
        self.picker.add_object(obj)
        
    def add_label(self, label: InfoLabel):
        """添加信息标签"""
        self.labels[label.object_id] = label
        
    def remove_label(self, object_id: str):
        """移除信息标签"""
        if object_id in self.labels:
            del self.labels[object_id]
            
    def handle_click(self, ray_origin: np.ndarray, ray_direction: np.ndarray,
                    multi_select: bool = False) -> Optional[str]:
        """
        处理点击
        
        Args:
            ray_origin: 射线起点
            ray_direction: 射线方向
            multi_select: 是否多选
            
        Returns:
            选中的对象ID
        """
        if self.mode == 'select':
            # 拾取对象
            picked_id = self.picker.pick_object(ray_origin, ray_direction)
            if picked_id:
                self.picker.select_object(picked_id, multi_select)
            elif not multi_select:
                self.picker.clear_selection()
            return picked_id
            
        elif self.mode == 'measure':
            # 计算射线与地面的交点
            point = self._ray_ground_intersection(ray_origin, ray_direction)
            if point is not None:
                if self.measurement_tool.current_measurement is None:
                    self.measurement_tool.start_measurement(point)
                else:
                    self.measurement_tool.update_measurement(point)
                    self.measurement_tool.finish_measurement()
            return None
            
        return None
        
    def _ray_ground_intersection(self, ray_origin: np.ndarray, 
                                 ray_direction: np.ndarray) -> Optional[np.ndarray]:
        """
        射线与地面(z=0)相交
        
        Returns:
            交点坐标
        """
        # 地面法线
        normal = np.array([0.0, 0.0, 1.0])
        
        denom = np.dot(normal, ray_direction)
        if abs(denom) < 1e-6:
            return None
            
        t = -np.dot(normal, ray_origin) / denom
        if t < 0:
            return None
            
        return ray_origin + ray_direction * t
        
    def get_selected_objects(self) -> List[SelectableObject]:
        """获取选中的对象"""
        return self.picker.get_selected_objects()
        
    def clear_selection(self):
        """清除选择"""
        self.picker.clear_selection()
