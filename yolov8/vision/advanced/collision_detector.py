#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
碰撞检测模块
Collision Detection Module

功能:
- TTC(Time To Collision)计算
- 碰撞风险评估
- 轨迹交叉检测
"""

import numpy as np
from typing import List, Tuple, Optional
from enum import Enum


class RiskLevel(Enum):
    """风险等级"""
    SAFE = 0        # 安全
    LOW = 1         # 低风险
    MEDIUM = 2      # 中风险
    HIGH = 3        # 高风险
    CRITICAL = 4    # 危急


class CollisionDetector:
    """碰撞检测器"""
    
    def __init__(self, safety_margin: float = 1.0, ttc_threshold: float = 3.0):
        """
        初始化碰撞检测器
        
        Args:
            safety_margin: 安全距离 (米)
            ttc_threshold: TTC阈值 (秒)
        """
        self.safety_margin = safety_margin
        self.ttc_threshold = ttc_threshold
        
    def compute_distance(self, pos1: np.ndarray, pos2: np.ndarray) -> float:
        """
        计算两点距离
        
        Args:
            pos1, pos2: 位置向量
            
        Returns:
            距离 (米)
        """
        return np.linalg.norm(pos1 - pos2)
        
    def compute_ttc(self, pos1: np.ndarray, vel1: np.ndarray,
                    pos2: np.ndarray, vel2: np.ndarray) -> float:
        """
        计算碰撞时间 (Time To Collision)
        
        Args:
            pos1, vel1: 目标1的位置和速度
            pos2, vel2: 目标2的位置和速度
            
        Returns:
            TTC (秒), 如果不会碰撞返回inf
        """
        # 相对位置和速度
        rel_pos = pos2 - pos1
        rel_vel = vel2 - vel1

        if np.linalg.norm(rel_pos) <= self.safety_margin:
            return 0.0
        
        # 如果相对速度接近0,不会碰撞
        rel_speed = np.linalg.norm(rel_vel)
        if rel_speed < 1e-6:
            return np.inf
            
        # 计算最近距离时刻
        t_closest = -np.dot(rel_pos, rel_vel) / (rel_speed ** 2)
        
        # 如果最近时刻在过去,不会碰撞
        if t_closest < 0:
            return np.inf
            
        # 计算最近距离
        closest_pos = rel_pos + rel_vel * t_closest
        closest_distance = np.linalg.norm(closest_pos)
        
        # 如果最近距离大于安全距离,不会碰撞
        if closest_distance > self.safety_margin:
            return np.inf
            
        # 计算碰撞时间
        # 使用二次方程求解
        a = rel_speed ** 2
        b = 2 * np.dot(rel_pos, rel_vel)
        c = np.linalg.norm(rel_pos) ** 2 - self.safety_margin ** 2
        
        discriminant = b ** 2 - 4 * a * c
        
        if discriminant < 0:
            return np.inf
            
        t1 = (-b - np.sqrt(discriminant)) / (2 * a)
        t2 = (-b + np.sqrt(discriminant)) / (2 * a)
        
        # 选择最小的正时间
        if t1 > 0:
            return t1
        elif t2 > 0:
            return t2
        else:
            return np.inf
            
    def check_collision(self, pos1: np.ndarray, vel1: np.ndarray,
                       pos2: np.ndarray, vel2: np.ndarray) -> Tuple[bool, float]:
        """
        检查是否会碰撞
        
        Args:
            pos1, vel1: 目标1的位置和速度
            pos2, vel2: 目标2的位置和速度
            
        Returns:
            (是否碰撞, TTC)
        """
        ttc = self.compute_ttc(pos1, vel1, pos2, vel2)
        will_collide = ttc < self.ttc_threshold
        return will_collide, ttc
        
    def assess_risk(self, pos1: np.ndarray, vel1: np.ndarray,
                   pos2: np.ndarray, vel2: np.ndarray) -> RiskLevel:
        """
        评估碰撞风险等级
        
        Args:
            pos1, vel1: 目标1的位置和速度
            pos2, vel2: 目标2的位置和速度
            
        Returns:
            风险等级
        """
        # 计算当前距离
        distance = self.compute_distance(pos1, pos2)
        
        # 计算TTC
        ttc = self.compute_ttc(pos1, vel1, pos2, vel2)
        
        # 风险评估
        if distance < self.safety_margin:
            return RiskLevel.CRITICAL
        elif ttc < 1.0:
            return RiskLevel.HIGH
        elif ttc < 2.0:
            return RiskLevel.MEDIUM
        elif ttc < self.ttc_threshold:
            return RiskLevel.LOW
        else:
            return RiskLevel.SAFE
            
    def check_trajectory_collision(self, trajectory1: List[np.ndarray],
                                   trajectory2: List[np.ndarray],
                                   threshold: float = 1.0) -> bool:
        """
        检查两条轨迹是否交叉
        
        Args:
            trajectory1, trajectory2: 轨迹点列表
            threshold: 距离阈值 (米)
            
        Returns:
            是否交叉
        """
        min_len = min(len(trajectory1), len(trajectory2))
        
        for i in range(min_len):
            distance = self.compute_distance(trajectory1[i], trajectory2[i])
            if distance < threshold:
                return True
                
        return False
        
    def get_collision_point(self, pos1: np.ndarray, vel1: np.ndarray,
                           pos2: np.ndarray, vel2: np.ndarray) -> Optional[np.ndarray]:
        """
        获取碰撞点位置
        
        Args:
            pos1, vel1: 目标1的位置和速度
            pos2, vel2: 目标2的位置和速度
            
        Returns:
            碰撞点位置,如果不碰撞返回None
        """
        ttc = self.compute_ttc(pos1, vel1, pos2, vel2)
        
        if ttc == np.inf:
            return None
            
        # 计算碰撞点 (两个目标的中点)
        collision_pos1 = pos1 + vel1 * ttc
        collision_pos2 = pos2 + vel2 * ttc
        collision_point = (collision_pos1 + collision_pos2) / 2
        
        return collision_point
