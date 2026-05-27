#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
目标轨迹预测模块
Trajectory Prediction Module

功能:
- 卡尔曼滤波状态估计
- 轨迹预测
- 不确定性估计
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
import time


@dataclass
class TargetState:
    """目标状态"""
    target_id: str
    position: np.ndarray  # [x, y, z]
    velocity: np.ndarray  # [vx, vy, vz]
    timestamp: float
    covariance: Optional[np.ndarray] = None  # 协方差矩阵


class KalmanFilter:
    """卡尔曼滤波器"""
    
    def __init__(self, dt: float = 0.1):
        """
        初始化卡尔曼滤波器
        
        Args:
            dt: 时间步长 (秒)
        """
        self.dt = dt
        
        # 状态向量: [x, y, z, vx, vy, vz]
        self.state = np.zeros(6)
        
        # 状态转移矩阵 (恒速模型)
        self.F = np.array([
            [1, 0, 0, dt, 0, 0],
            [0, 1, 0, 0, dt, 0],
            [0, 0, 1, 0, 0, dt],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1]
        ])
        
        # 观测矩阵 (只观测位置)
        self.H = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0]
        ])
        
        # 过程噪声协方差
        self.Q = np.eye(6) * 0.1
        
        # 观测噪声协方差
        self.R = np.eye(3) * 0.5
        
        # 状态协方差
        self.P = np.eye(6) * 1.0
        
    def predict(self) -> np.ndarray:
        """
        预测下一状态
        
        Returns:
            预测状态
        """
        # 状态预测
        self.state = self.F @ self.state
        
        # 协方差预测
        self.P = self.F @ self.P @ self.F.T + self.Q
        
        return self.state
        
    def update(self, measurement: np.ndarray):
        """
        更新状态
        
        Args:
            measurement: 观测值 [x, y, z]
        """
        # 计算卡尔曼增益
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        
        # 更新状态
        y = measurement - self.H @ self.state
        self.state = self.state + K @ y
        
        # 更新协方差
        self.P = (np.eye(6) - K @ self.H) @ self.P
        
    def get_state(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        获取当前状态
        
        Returns:
            (position, velocity)
        """
        position = self.state[:3]
        velocity = self.state[3:]
        return position, velocity


class TrajectoryPredictor:
    """目标轨迹预测器"""
    
    def __init__(self, prediction_horizon: float = 2.0, dt: float = 0.1):
        """
        初始化轨迹预测器
        
        Args:
            prediction_horizon: 预测时间范围 (秒)
            dt: 时间步长 (秒)
        """
        self.prediction_horizon = prediction_horizon
        self.dt = dt
        
        # 目标跟踪器字典 {target_id: KalmanFilter}
        self.trackers: Dict[str, KalmanFilter] = {}
        
        # 目标历史 {target_id: List[TargetState]}
        self.history: Dict[str, List[TargetState]] = {}
        
        # 最大历史长度
        self.max_history = 50
        
    def update_target(self, target_id: str, position: np.ndarray, timestamp: Optional[float] = None):
        """
        更新目标状态
        
        Args:
            target_id: 目标ID
            position: 位置 [x, y, z]
            timestamp: 时间戳
        """
        if timestamp is None:
            timestamp = time.time()
            
        # 如果是新目标,创建跟踪器
        if target_id not in self.trackers:
            self.trackers[target_id] = KalmanFilter(self.dt)
            self.history[target_id] = []
            
            # 初始化状态
            self.trackers[target_id].state[:3] = position
        else:
            self.trackers[target_id].predict()
            
        # 更新卡尔曼滤波器
        self.trackers[target_id].update(position)
        
        # 获取估计的速度
        pos, vel = self.trackers[target_id].get_state()
        
        # 添加到历史
        state = TargetState(
            target_id=target_id,
            position=pos.copy(),
            velocity=vel.copy(),
            timestamp=timestamp
        )
        self.history[target_id].append(state)
        
        # 限制历史长度
        if len(self.history[target_id]) > self.max_history:
            self.history[target_id].pop(0)
            
    def predict_trajectory(self, target_id: str, num_steps: Optional[int] = None) -> List[np.ndarray]:
        """
        预测目标轨迹
        
        Args:
            target_id: 目标ID
            num_steps: 预测步数 (None=自动计算)
            
        Returns:
            预测位置列表
        """
        if target_id not in self.trackers:
            return []
            
        if num_steps is None:
            num_steps = int(self.prediction_horizon / self.dt)
            
        # 获取当前状态
        tracker = self.trackers[target_id]
        current_state = tracker.state.copy()
        
        # 预测轨迹
        trajectory = []
        state = current_state.copy()
        
        for _ in range(num_steps):
            # 预测下一状态
            state = tracker.F @ state
            trajectory.append(state[:3].copy())
            
        return trajectory
        
    def get_predicted_position(self, target_id: str, time_ahead: float) -> Optional[np.ndarray]:
        """
        获取未来某时刻的预测位置
        
        Args:
            target_id: 目标ID
            time_ahead: 未来时间 (秒)
            
        Returns:
            预测位置 [x, y, z]
        """
        if target_id not in self.trackers:
            return None
            
        num_steps = int(time_ahead / self.dt)
        trajectory = self.predict_trajectory(target_id, num_steps)
        
        if trajectory:
            return trajectory[-1]
        return None
        
    def get_velocity(self, target_id: str) -> Optional[np.ndarray]:
        """
        获取目标速度
        
        Args:
            target_id: 目标ID
            
        Returns:
            速度 [vx, vy, vz]
        """
        if target_id not in self.trackers:
            return None
            
        _, velocity = self.trackers[target_id].get_state()
        return velocity
        
    def remove_target(self, target_id: str):
        """移除目标"""
        if target_id in self.trackers:
            del self.trackers[target_id]
        if target_id in self.history:
            del self.history[target_id]
            
    def clear_all(self):
        """清除所有目标"""
        self.trackers.clear()
        self.history.clear()
