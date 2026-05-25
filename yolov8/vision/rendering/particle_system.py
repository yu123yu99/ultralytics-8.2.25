#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
粒子系统
Particle System

功能:
- 粒子生成和管理
- 粒子动画
- 多种粒子效果
"""

import numpy as np
from typing import List, Tuple, Optional
from enum import Enum
import time


class ParticleType(Enum):
    """粒子类型"""
    SCAN_WAVE = "scan_wave"      # 扫描波
    EXPLOSION = "explosion"      # 爆炸
    TRAIL = "trail"              # 轨迹
    GLOW = "glow"                # 光晕
    SMOKE = "smoke"              # 烟雾
    FIRE = "fire"                # 火焰
    SPARK = "spark"              # 火花
    ELECTRIC_ARC = "electric_arc"  # 电弧


class Particle:
    """粒子"""
    
    def __init__(self, position: np.ndarray, velocity: np.ndarray, 
                 lifetime: float, particle_type: ParticleType,
                 color: Optional[np.ndarray] = None, size: float = 1.0):
        """
        初始化粒子
        """
        self.position = position.copy()
        self.velocity = velocity.copy()
        self.lifetime = lifetime
        self.particle_type = particle_type
        self.age = 0.0
        self.size = size
        self.color = np.array(color if color is not None else [1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        self.initial_alpha = float(self.color[3])
        
    def update(self, dt: float):
        """
        更新粒子
        
        Args:
            dt: 时间步长
        """
        self.age += dt
        self.position += self.velocity * dt
        
        # 根据年龄调整透明度
        alpha = 1.0 - (self.age / self.lifetime)
        self.color[3] = max(0.0, alpha * self.initial_alpha)
        
    def is_alive(self) -> bool:
        """粒子是否存活"""
        return self.age < self.lifetime


class ParticleSystem:
    """粒子系统"""
    
    def __init__(self, cfg=None):
        """
        初始化粒子系统
        """
        self.cfg = cfg
        max_particles = 1000 if cfg is None else cfg.get("vision.radar_3d.max_particles", 1000)
        self.max_particles = max_particles
        self.particles: List[Particle] = []
        self.last_update_time = time.time()
        
    def _get_cfg(self, key: str, default):
        """辅助方法从配置代理中读取参数"""
        if self.cfg is not None:
            val = self.cfg.get(key)
            if val is not None:
                return val
        return default
        
    def emit_scan_wave(self, center: np.ndarray, radius: float, num_particles: int = 50):
        """
        发射扫描波粒子
        """
        lifetime = float(self._get_cfg("vision.radar_3d.particle_lifetime_sec", 1.2))
        color = np.array(self._get_cfg("vision.radar_3d.scan_particle_color", [0.0, 1.0, 0.0, 0.5]))
        base_size = float(self._get_cfg("vision.radar_3d.particle_size", 5.0))
        size = base_size * 0.1
        
        for i in range(num_particles):
            angle = 2 * np.pi * i / num_particles
            
            # 圆周上的位置
            position = center + np.array([
                radius * np.cos(angle),
                radius * np.sin(angle),
                0.0
            ])
            
            # 向外的速度
            velocity = np.array([
                2.0 * np.cos(angle),
                2.0 * np.sin(angle),
                0.0
            ])
            
            particle = Particle(
                position=position,
                velocity=velocity,
                lifetime=lifetime,
                particle_type=ParticleType.SCAN_WAVE,
                color=color,
                size=size
            )
            
            self._add_particle(particle)
            
    def emit_explosion(self, center: np.ndarray, num_particles: int = 100, is_danger: bool = False):
        """
        发射爆炸粒子
        """
        lifetime_base = float(self._get_cfg("vision.radar_3d.particle_lifetime_sec", 1.2))
        color_key = "vision.radar_3d.danger_particle_color" if is_danger else "vision.radar_3d.safe_particle_color"
        color = np.array(self._get_cfg(color_key, [1.0, 0.5, 0.0, 1.0]))
        base_size = float(self._get_cfg("vision.radar_3d.particle_size", 5.0))
        
        for _ in range(num_particles):
            # 随机方向
            theta = np.random.uniform(0, 2 * np.pi)
            phi = np.random.uniform(0, np.pi)
            speed = np.random.uniform(2.0, 5.0)
            
            velocity = np.array([
                speed * np.sin(phi) * np.cos(theta),
                speed * np.sin(phi) * np.sin(theta),
                speed * np.cos(phi)
            ])
            
            lifetime = np.random.uniform(0.5, 1.5) * (lifetime_base / 1.2)
            size = np.random.uniform(0.3, 0.8) * (base_size * 0.2)
            
            particle = Particle(
                position=center.copy(),
                velocity=velocity,
                lifetime=lifetime,
                particle_type=ParticleType.EXPLOSION,
                color=color,
                size=size
            )
            
            self._add_particle(particle)
            
    def emit_trail(self, position: np.ndarray, velocity: np.ndarray, num_particles: int = 5, is_danger: bool = False):
        """
        发射轨迹粒子
        """
        lifetime_base = float(self._get_cfg("vision.radar_3d.particle_lifetime_sec", 1.2))
        color_key = "vision.radar_3d.trail_particle_color"
        color = np.array(self._get_cfg(color_key, [0.0, 0.5, 1.0, 1.0]))
        base_size = float(self._get_cfg("vision.radar_3d.particle_size", 5.0))
        
        for _ in range(num_particles):
            # 添加随机扰动
            perturb = np.random.randn(3) * 0.1
            lifetime = 0.5 * (lifetime_base / 1.2)
            size = 0.3 * (base_size * 0.2)
            
            particle = Particle(
                position=position.copy(),
                velocity=velocity * 0.5 + perturb,
                lifetime=lifetime,
                particle_type=ParticleType.TRAIL,
                color=color,
                size=size
            )
            
            self._add_particle(particle)
            
    def emit_glow(self, position: np.ndarray, color: Optional[np.ndarray] = None):
        """
        发射光晕粒子
        """
        if color is None:
            color = np.array(self._get_cfg("vision.radar_3d.safe_particle_color", [1.0, 1.0, 0.0, 1.0]))
            
        lifetime = 0.3 * (float(self._get_cfg("vision.radar_3d.particle_lifetime_sec", 1.2)) / 1.2)
        base_size = float(self._get_cfg("vision.radar_3d.particle_size", 5.0))
        size = 2.0 * (base_size * 0.2)
        
        particle = Particle(
            position=position.copy(),
            velocity=np.zeros(3),
            lifetime=lifetime,
            particle_type=ParticleType.GLOW,
            color=color,
            size=size
        )
        
        self._add_particle(particle)
        
    def _add_particle(self, particle: Particle):
        """添加粒子"""
        if len(self.particles) < self.max_particles:
            self.particles.append(particle)
            
    def update(self):
        """更新所有粒子"""
        current_time = time.time()
        dt = current_time - self.last_update_time
        self.last_update_time = current_time
        
        # 限制 dt 大小以防调试或掉帧时跳变
        dt = min(dt, 0.1)
        
        # 更新粒子
        for particle in self.particles:
            particle.update(dt)
            
        # 移除死亡粒子
        self.particles = [p for p in self.particles if p.is_alive()]
        
    def get_particles(self) -> List[Particle]:
        """获取所有粒子"""
        return self.particles
        
    def clear(self):
        """清除所有粒子"""
        self.particles.clear()
        
    def get_particle_count(self) -> int:
        """获取粒子数量"""
        return len(self.particles)
