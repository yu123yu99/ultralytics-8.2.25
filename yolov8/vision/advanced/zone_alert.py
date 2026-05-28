#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
区域告警系统
Zone Alert System

功能:
- 区域定义
- 入侵检测
- 告警管理
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
from enum import Enum
from dataclasses import dataclass


class AlertType(Enum):
    """告警类型"""
    ENTRY = "entry"          # 进入区域
    EXIT = "exit"            # 离开区域
    LOITERING = "loitering"  # 徘徊
    SPEEDING = "speeding"    # 超速


@dataclass
class Zone:
    """区域定义"""
    zone_id: str
    name: str
    points: List[Tuple[float, float]]  # 多边形顶点 [(x1,y1), (x2,y2), ...]
    alert_types: List[AlertType]        # 启用的告警类型
    max_speed: float = 5.0              # 最大速度 (m/s)
    loitering_time: float = 5.0         # 徘徊时间阈值 (秒)


@dataclass
class Alert:
    """告警"""
    alert_id: str
    zone_id: str
    target_id: str
    alert_type: AlertType
    timestamp: float
    position: Tuple[float, float]
    message: str


class ZoneAlertSystem:
    """区域告警系统"""
    
    def __init__(self):
        """初始化区域告警系统"""
        self.zones: Dict[str, Zone] = {}
        self.alerts: List[Alert] = []
        self.target_zone_history: Dict[str, List[Tuple[str, float]]] = {}  # {target_id: [(zone_id, timestamp)]}
        self.target_zone_state: Dict[str, Dict[str, Tuple[bool, Optional[float]]]] = {}
        self.max_alerts = 100
        
    def add_zone(self, zone: Zone):
        """添加区域"""
        self.zones[zone.zone_id] = zone
        
    def remove_zone(self, zone_id: str):
        """移除区域"""
        if zone_id in self.zones:
            del self.zones[zone_id]
            
    def point_in_polygon(self, point: Tuple[float, float], polygon: List[Tuple[float, float]]) -> bool:
        """
        判断点是否在多边形内 (射线法)
        
        Args:
            point: 点坐标 (x, y)
            polygon: 多边形顶点列表
            
        Returns:
            是否在多边形内
        """
        if len(polygon) < 3:
            return False

        x, y = point
        n = len(polygon)
        inside = False
        
        p1x, p1y = polygon[0]
        for i in range(1, n + 1):
            p2x, p2y = polygon[i % n]
            if y > min(p1y, p2y):
                if y <= max(p1y, p2y):
                    if x <= max(p1x, p2x):
                        if p1y != p2y:
                            xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or x <= xinters:
                            inside = not inside
            p1x, p1y = p2x, p2y
            
        return inside
        
    def check_target(self, target_id: str, position: Tuple[float, float], 
                    velocity: Optional[Tuple[float, float]] = None,
                    timestamp: Optional[float] = None) -> List[Alert]:
        """
        检查目标并生成告警
        
        Args:
            target_id: 目标ID
            position: 位置 (x, y)
            velocity: 速度 (vx, vy)
            timestamp: 时间戳
            
        Returns:
            告警列表
        """
        import time
        if timestamp is None:
            timestamp = time.time()
            
        new_alerts = []
        
        # 检查每个区域
        for zone_id, zone in self.zones.items():
            is_inside = self.point_in_polygon(position, zone.points)
            
            # 获取目标历史
            if target_id not in self.target_zone_history:
                self.target_zone_history[target_id] = []
            history = self.target_zone_history[target_id]
            zone_states = self.target_zone_state.setdefault(target_id, {})
            was_inside, entry_timestamp = zone_states.get(zone_id, (False, None))
            
            # 检查进入/离开
            if is_inside and not was_inside and AlertType.ENTRY in zone.alert_types:
                # 进入区域
                alert = Alert(
                    alert_id=f"{target_id}_{zone_id}_{timestamp}",
                    zone_id=zone_id,
                    target_id=target_id,
                    alert_type=AlertType.ENTRY,
                    timestamp=timestamp,
                    position=position,
                    message=f"目标 {target_id} 进入区域 {zone.name}"
                )
                new_alerts.append(alert)
                entry_timestamp = timestamp
                
            elif not is_inside and was_inside and AlertType.EXIT in zone.alert_types:
                # 离开区域
                alert = Alert(
                    alert_id=f"{target_id}_{zone_id}_{timestamp}",
                    zone_id=zone_id,
                    target_id=target_id,
                    alert_type=AlertType.EXIT,
                    timestamp=timestamp,
                    position=position,
                    message=f"目标 {target_id} 离开区域 {zone.name}"
                )
                new_alerts.append(alert)
                
            # 检查超速
            if is_inside and velocity is not None and AlertType.SPEEDING in zone.alert_types:
                speed = np.sqrt(velocity[0]**2 + velocity[1]**2)
                if speed > zone.max_speed:
                    alert = Alert(
                        alert_id=f"{target_id}_{zone_id}_{timestamp}_speed",
                        zone_id=zone_id,
                        target_id=target_id,
                        alert_type=AlertType.SPEEDING,
                        timestamp=timestamp,
                        position=position,
                        message=f"目标 {target_id} 在区域 {zone.name} 超速 ({speed:.1f} m/s)"
                    )
                    new_alerts.append(alert)
                    
            # 检查徘徊
            if is_inside and AlertType.LOITERING in zone.alert_types:
                # 计算在区域内的时间
                if entry_timestamp is not None:
                    time_in_zone = timestamp - entry_timestamp
                    if time_in_zone > zone.loitering_time:
                        alert = Alert(
                            alert_id=f"{target_id}_{zone_id}_{timestamp}_loiter",
                            zone_id=zone_id,
                            target_id=target_id,
                            alert_type=AlertType.LOITERING,
                            timestamp=timestamp,
                            position=position,
                            message=f"目标 {target_id} 在区域 {zone.name} 徘徊 ({time_in_zone:.1f}秒)"
                        )
                        new_alerts.append(alert)
                        
            # 更新历史
            if is_inside:
                if entry_timestamp is None:
                    entry_timestamp = timestamp
                history.append((zone_id, timestamp))
                # 限制历史长度
                if len(history) > 100:
                    history.pop(0)
                zone_states[zone_id] = (True, entry_timestamp)
            else:
                zone_states[zone_id] = (False, None)
                    
        # 添加到告警列表
        self.alerts.extend(new_alerts)
        
        # 限制告警数量
        if len(self.alerts) > self.max_alerts:
            self.alerts = self.alerts[-self.max_alerts:]
            
        return new_alerts
        
    def get_active_alerts(self, time_window: float = 10.0) -> List[Alert]:
        """
        获取活跃告警
        
        Args:
            time_window: 时间窗口 (秒)
            
        Returns:
            告警列表
        """
        import time
        current_time = time.time()
        return [a for a in self.alerts if current_time - a.timestamp < time_window]
        
    def clear_alerts(self):
        """清除所有告警"""
        self.alerts.clear()
        
    def get_zone_info(self, zone_id: str) -> Optional[Zone]:
        """获取区域信息"""
        return self.zones.get(zone_id)
