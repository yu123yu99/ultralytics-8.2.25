#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OpenGL 3D雷达组件
OpenGL 3D Radar Widget

功能:
- 真3D雷达渲染
- 目标3D显示
- 粒子效果
- 交互式相机控制
"""

from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QSlider
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtGui import QSurfaceFormat
import numpy as np
from typing import List, Optional

# 延迟导入OpenGL
OpenGL_available = False
try:
    from OpenGL.GL import (
        GL_DEPTH_TEST, GL_LESS, GL_BLEND, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA,
        GL_LINE_SMOOTH, GL_LINE_SMOOTH_HINT, GL_NICEST, GL_COLOR_BUFFER_BIT, GL_DEPTH_BUFFER_BIT,
        GL_PROJECTION, GL_MODELVIEW, GL_LINES, GL_LINE_LOOP, GL_TRIANGLE_FAN, GL_POINTS,
        glEnable, glDepthFunc, glBlendFunc, glHint, glClearColor, glViewport,
        glClear, glMatrixMode, glLoadIdentity, glBegin, glEnd,
        glVertex3f, glColor3f, glColor4f, glLineWidth, glPointSize,
    )
    from OpenGL.GLU import gluPerspective, gluLookAt
    OpenGL_available = True
except ImportError:
    pass

try:
    from .camera_controller import CameraController
    from .particle_system import ParticleSystem, ParticleType, Particle
except ImportError:
    CameraController = None
    ParticleSystem = None
    ParticleType = None
    Particle = None


class OpenGLRadarView(QOpenGLWidget):
    """OpenGL 3D雷达视图"""
    
    def __init__(self, cfg=None, parent=None):
        super().__init__(parent)
        self.cfg = cfg
        
        # 设置OpenGL格式 - 使用 CompatibilityProfile 以保证在支持的系统上能完美兼容固定管线 API 绘制
        fmt = QSurfaceFormat()
        fmt.setVersion(3, 3)
        fmt.setProfile(QSurfaceFormat.CompatibilityProfile)
        fmt.setSamples(4)  # 4x MSAA 抗锯齿
        self.setFormat(fmt)
        
        # 相机控制器
        self.camera = CameraController(self.cfg) if CameraController else None
        
        # 粒子系统
        self.particle_system = ParticleSystem(self.cfg) if ParticleSystem else None
        
        # 雷达参数
        self.max_range = float(self._get_cfg("vision.radar_3d.max_range_m", 20.0))
        self.grid_size = float(self._get_cfg("vision.radar_3d.grid_size_m", 5.0))
        self.num_rings = int(self._get_cfg("vision.radar_3d.num_rings", 4))
        
        # 目标列表
        self.targets = []
        
        # 扫描角度
        self.scan_angle = 0.0
        
        # 鼠标状态
        self.mouse_pressed = False
        self.last_mouse_pos = None
        
        # 渲染选项
        self.show_grid = True
        self.show_particles = True
        self.show_scan_plane = True
        
    def _get_cfg(self, key: str, default):
        """辅助方法从配置代理中读取参数"""
        if self.cfg is not None:
            val = self.cfg.get(key)
            if val is not None:
                return val
        return default
        
    def initializeGL(self):
        """初始化OpenGL"""
        if not OpenGL_available:
            return
            
        # 启用深度测试
        glEnable(GL_DEPTH_TEST)
        glDepthFunc(GL_LESS)
        
        # 启用混合 (透明度)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        
        # 启用抗锯齿
        glEnable(GL_LINE_SMOOTH)
        glHint(GL_LINE_SMOOTH_HINT, GL_NICEST)
        
        # 设置背景色，从配置读取
        bg = self._get_cfg("vision.radar_3d.grid_color", [0.02, 0.02, 0.05, 1.0])
        glClearColor(bg[0] * 0.1, bg[1] * 0.1, bg[2] * 0.2, 1.0)
        
    def resizeGL(self, w, h):
        """窗口大小改变"""
        if not OpenGL_available:
            return
            
        glViewport(0, 0, w, h)
        
    def paintGL(self):
        """绘制场景"""
        if not OpenGL_available or self.camera is None:
            return
            
        # 清除缓冲
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        
        # 设置投影矩阵
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        aspect = self.width() / max(self.height(), 1)
        gluPerspective(self.camera.fov, aspect, 
                       float(self._get_cfg("vision.radar_3d.camera.near_clip", 0.1)), 
                       float(self._get_cfg("vision.radar_3d.camera.far_clip", 100.0)))
        
        # 设置视图矩阵
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        gluLookAt(
            self.camera.position[0], self.camera.position[1], self.camera.position[2],
            self.camera.target[0], self.camera.target[1], self.camera.target[2],
            self.camera.up[0], self.camera.up[1], self.camera.up[2]
        )
        
        # 绘制场景元素
        if self.show_grid:
            self._draw_grid()
            self._draw_distance_rings()
            
        if self.show_scan_plane:
            self._draw_scan_plane()
            
        self._draw_axes()
        self._draw_targets()
        
        if self.show_particles and self.particle_system:
            self._draw_particles()
            
    def _draw_grid(self):
        """绘制网格"""
        grid_color = self._get_cfg("vision.radar_3d.grid_color", [0.2, 0.2, 0.3, 0.5])
        glColor4f(grid_color[0], grid_color[1], grid_color[2], grid_color[3])
        glBegin(GL_LINES)
        
        # 网格线
        limit = int(self.max_range / self.grid_size)
        for i in range(-limit, limit + 1):
            x = i * self.grid_size
            # X方向线
            glVertex3f(x, -self.max_range, 0)
            glVertex3f(x, self.max_range, 0)
            # Y方向线
            glVertex3f(-self.max_range, x, 0)
            glVertex3f(self.max_range, x, 0)
            
        glEnd()
        
    def _draw_distance_rings(self):
        """绘制距离圈"""
        ring_color = self._get_cfg("vision.radar_3d.ring_color", [0.0, 1.0, 0.8, 0.3])
        glColor4f(ring_color[0], ring_color[1], ring_color[2], ring_color[3])
        
        step = self.max_range / self.num_rings
        for i in range(1, self.num_rings + 1):
            radius = step * i
            self._draw_circle(radius, z=0.01)
            
    def _draw_circle(self, radius: float, segments: int = 64, z: float = 0.0):
        """绘制圆"""
        glBegin(GL_LINE_LOOP)
        for i in range(segments):
            angle = 2.0 * np.pi * i / segments
            x = radius * np.cos(angle)
            y = radius * np.sin(angle)
            glVertex3f(x, y, z)
        glEnd()
        
    def _draw_scan_plane(self):
        """绘制扫描平面"""
        scan_plane_color = self._get_cfg("vision.radar_3d.scan_plane_color", [0.0, 1.0, 0.8, 0.1])
        glColor4f(scan_plane_color[0], scan_plane_color[1], scan_plane_color[2], scan_plane_color[3])
        
        # 扫描扇形
        angle_rad = np.radians(self.scan_angle)
        fan_width = np.radians(float(self._get_cfg("vision.radar_3d.scan_width_deg", 30.0)))
        
        glBegin(GL_TRIANGLE_FAN)
        glVertex3f(0, 0, 0.02)  # 中心点
        
        for i in range(21):
            a = angle_rad - fan_width/2 + fan_width * i / 20
            x = self.max_range * np.cos(a)
            y = self.max_range * np.sin(a)
            glVertex3f(x, y, 0.02)
            
        glEnd()
        
        # 扫描线
        scan_line_color = self._get_cfg("vision.radar_3d.scan_line_color", [0.0, 1.0, 0.8, 0.8])
        glColor4f(scan_line_color[0], scan_line_color[1], scan_line_color[2], scan_line_color[3])
        glLineWidth(float(self._get_cfg("vision.radar_3d.box_line_width", 2.0)))
        glBegin(GL_LINES)
        glVertex3f(0, 0, 0.02)
        x = self.max_range * np.cos(angle_rad)
        y = self.max_range * np.sin(angle_rad)
        glVertex3f(x, y, 0.02)
        glEnd()
        glLineWidth(1.0)
        
    def _draw_axes(self):
        """绘制坐标轴 (保持标准的 RGB 轴)"""
        glLineWidth(2.0)
        
        # X轴 (红色)
        glColor3f(1.0, 0.0, 0.0)
        glBegin(GL_LINES)
        glVertex3f(0, 0, 0)
        glVertex3f(5, 0, 0)
        glEnd()
        
        # Y轴 (绿色)
        glColor3f(0.0, 1.0, 0.0)
        glBegin(GL_LINES)
        glVertex3f(0, 0, 0)
        glVertex3f(0, 5, 0)
        glEnd()
        
        # Z轴 (蓝色)
        glColor3f(0.0, 0.0, 1.0)
        glBegin(GL_LINES)
        glVertex3f(0, 0, 0)
        glVertex3f(0, 0, 5)
        glEnd()
        
        glLineWidth(1.0)
        
    def _draw_targets(self):
        """绘制目标并进行安全与越界目标双色区分"""
        alert_distance = float(self._get_cfg("vision.radar.alert_distance_m", 3.0))
        box_size = float(self._get_cfg("vision.radar_3d.box_size_m", 0.8))
        box_line_width = float(self._get_cfg("vision.radar_3d.box_line_width", 2.0))
        pt_size = float(self._get_cfg("vision.radar_3d.box_point_size", 8.0))
        vert_alpha = float(self._get_cfg("vision.radar_3d.target_vertical_line_alpha", 0.4))
        
        for target in self.targets:
            x, y, z = target.get('position', [0, 0, 0])
            
            # 判断越界：使用 z_m (物距) 进行判定
            is_danger = 0.0 < z <= alert_distance
            
            color_key = "vision.radar_3d.danger_particle_color" if is_danger else "vision.radar_3d.safe_particle_color"
            target_color = self._get_cfg(color_key, [1.0, 0.1, 0.2, 0.9] if is_danger else [0.0, 1.0, 0.8, 0.8])
            
            # 1. 绘制目标中心点
            glColor3f(target_color[0], target_color[1], target_color[2])
            glPointSize(pt_size)
            glBegin(GL_POINTS)
            glVertex3f(x, y, z)
            glEnd()
            
            # 2. 绘制到零高度地面的垂直指示线
            glColor4f(target_color[0], target_color[1], target_color[2], vert_alpha)
            glBegin(GL_LINES)
            glVertex3f(x, y, 0)
            glVertex3f(x, y, z)
            glEnd()
            
            # 3. 绘制 3D 目标框
            glLineWidth(box_line_width)
            glColor3f(target_color[0], target_color[1], target_color[2])
            self._draw_cube(x, y, z, box_size)
            glLineWidth(1.0)
            
    def _draw_cube(self, x: float, y: float, z: float, size: float):
        """绘制立方体框架"""
        s = size / 2
        
        glBegin(GL_LINE_LOOP)
        # 底面
        glVertex3f(x-s, y-s, z-s)
        glVertex3f(x+s, y-s, z-s)
        glVertex3f(x+s, y+s, z-s)
        glVertex3f(x-s, y+s, z-s)
        glEnd()
        
        glBegin(GL_LINE_LOOP)
        # 顶面
        glVertex3f(x-s, y-s, z+s)
        glVertex3f(x+s, y-s, z+s)
        glVertex3f(x+s, y+s, z+s)
        glVertex3f(x-s, y+s, z+s)
        glEnd()
        
        glBegin(GL_LINES)
        # 垂直边
        glVertex3f(x-s, y-s, z-s)
        glVertex3f(x-s, y-s, z+s)
        glVertex3f(x+s, y-s, z-s)
        glVertex3f(x+s, y-s, z+s)
        glVertex3f(x+s, y+s, z-s)
        glVertex3f(x+s, y+s, z+s)
        glVertex3f(x-s, y+s, z-s)
        glVertex3f(x-s, y+s, z+s)
        glEnd()
        
    def _draw_particles(self):
        """绘制粒子系统中的点云"""
        if self.particle_system is None:
            return
            
        particles = self.particle_system.get_particles()
        
        pt_size = float(self._get_cfg("vision.radar_3d.particle_size", 5.0))
        glPointSize(pt_size)
        glBegin(GL_POINTS)
        
        for particle in particles:
            color = particle.color
            glColor4f(color[0], color[1], color[2], color[3])
            pos = particle.position
            glVertex3f(pos[0], pos[1], pos[2])
            
        glEnd()
        
    def mousePressEvent(self, event):
        """鼠标按下"""
        self.mouse_pressed = True
        self.last_mouse_pos = (event.pos().x(), event.pos().y())
        if self.camera:
            self.camera.handle_mouse_press(event.pos().x(), event.pos().y())
            
    def mouseMoveEvent(self, event):
        """鼠标移动"""
        if self.camera and self.mouse_pressed:
            left_button = event.buttons() & Qt.LeftButton
            right_button = event.buttons() & Qt.RightButton
            self.camera.handle_mouse_move(
                event.pos().x(),
                event.pos().y(),
                left_button=bool(left_button),
                right_button=bool(right_button)
            )
            self.update()
            
    def mouseReleaseEvent(self, event):
        """鼠标释放"""
        self.mouse_pressed = False
        if self.camera:
            self.camera.handle_mouse_release()
            
    def wheelEvent(self, event):
        """鼠标滚轮"""
        if self.camera:
            self.camera.handle_wheel(event.angleDelta().y() // 120)
            self.update()
            
    def add_target(self, position: List[float], label: str = ""):
        """添加目标"""
        self.targets.append({
            'position': position,
            'label': label
        })
        
    def clear_targets(self):
        """清除所有目标"""
        self.targets.clear()
        
    def update_scan_angle(self, angle: float):
        """更新扫描角度"""
        self.scan_angle = angle


class OpenGLRadarWidget(QWidget):
    """OpenGL 3D雷达组件"""
    
    def __init__(self, cfg=None, parent=None):
        super().__init__(parent)
        self.cfg = cfg
        self.init_ui()
        
        # 更新定时器
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_scene)
        self.timer.start(33)  # ~30fps 刷新率
        
    def init_ui(self):
        """初始化UI"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        # OpenGL视图
        self.radar_view = OpenGLRadarView(self.cfg)
        layout.addWidget(self.radar_view)
        
        # 控制面板
        control_layout = QHBoxLayout()
        
        # 视角按钮
        self.top_view_btn = QPushButton("俯视图")
        self.top_view_btn.clicked.connect(lambda: self.set_view('top'))
        control_layout.addWidget(self.top_view_btn)
        
        self.iso_view_btn = QPushButton("等距视图")
        self.iso_view_btn.clicked.connect(lambda: self.set_view('isometric'))
        control_layout.addWidget(self.iso_view_btn)
        
        self.reset_btn = QPushButton("重置视角")
        self.reset_btn.clicked.connect(self.reset_camera)
        control_layout.addWidget(self.reset_btn)
        
        # 范围控制
        control_layout.addWidget(QLabel("范围:"))
        self.range_slider = QSlider(Qt.Horizontal)
        self.range_slider.setRange(5, 50)
        self.range_slider.setValue(int(self.radar_view.max_range))
        self.range_slider.valueChanged.connect(self.on_range_changed)
        control_layout.addWidget(self.range_slider)
        
        self.range_label = QLabel(f"{int(self.radar_view.max_range)}m")
        control_layout.addWidget(self.range_label)
        
        # 清除按钮
        self.clear_btn = QPushButton("清除目标")
        self.clear_btn.clicked.connect(self.radar_view.clear_targets)
        control_layout.addWidget(self.clear_btn)
        
        # 美化控制面板按钮样式
        btn_qss = """
            QPushButton {
                background: #1A2035;
                border: 1px solid #2A304D;
                border-radius: 4px;
                color: #E2E8F0;
                font-size: 11px;
                padding: 3px 8px;
            }
            QPushButton:hover {
                background: #252D4A;
                border: 1px solid #00E5FF;
            }
            QLabel {
                color: #6B7280;
                font-size: 11px;
            }
        """
        self.setStyleSheet(btn_qss)
        
        layout.addLayout(control_layout)
        
    def update_scene(self):
        """更新场景与粒子特效动画"""
        # 扫描角度增加量，从配置读取
        scan_speed = float(self.radar_view._get_cfg("vision.radar_3d.scan_speed_deg", 2.0))
        self.radar_view.scan_angle = (self.radar_view.scan_angle + scan_speed) % 360
        
        # 产生动态雷达特效粒子
        if self.radar_view.particle_system:
            # 1. 在扫描平面生成绿色的扫描追踪粒子
            if self.radar_view.show_scan_plane:
                angle_rad = np.radians(self.radar_view.scan_angle)
                for _ in range(2):
                    r = np.random.uniform(0.0, self.radar_view.max_range)
                    pos = np.array([r * np.cos(angle_rad), r * np.sin(angle_rad), 0.0])
                    vel = np.array([0.5 * np.cos(angle_rad + np.pi/2), 0.5 * np.sin(angle_rad + np.pi/2), 0.0])
                    p = Particle(
                        position=pos,
                        velocity=vel,
                        lifetime=float(self.radar_view._get_cfg("vision.radar_3d.particle_lifetime_sec", 1.2)) * 0.5,
                        particle_type=ParticleType.SCAN_WAVE,
                        color=np.array(self.radar_view._get_cfg("vision.radar_3d.scan_particle_color", [0.0, 1.0, 0.0, 0.5])),
                        size=float(self.radar_view._get_cfg("vision.radar_3d.particle_size", 5.0)) * 0.6
                    )
                    self.radar_view.particle_system._add_particle(p)
            
            # 2. 为活动目标产生呼吸轨迹粒子与越界霓虹爆炸粒子
            alert_distance = float(self.radar_view._get_cfg("vision.radar.alert_distance_m", 3.0))
            for target in self.radar_view.targets:
                pos = np.array(target.get('position', [0, 0, 0]))
                z_m = pos[2] # 物距
                is_danger = 0.0 < z_m <= alert_distance
                
                # 产生余晖轨迹
                self.radar_view.particle_system.emit_trail(pos, np.zeros(3), num_particles=1, is_danger=is_danger)
                
                # 产生呼吸光晕粒子
                glow_color_key = "vision.radar_3d.danger_particle_color" if is_danger else "vision.radar_3d.safe_particle_color"
                glow_color = np.array(self.radar_view._get_cfg(glow_color_key, [1.0, 0.1, 0.2, 0.9] if is_danger else [0.0, 1.0, 0.8, 0.8]))
                self.radar_view.particle_system.emit_glow(pos, glow_color)
                
                # 越界目标触发霓虹红爆炸闪烁微粒子
                if is_danger and np.random.rand() < 0.2:
                    self.radar_view.particle_system.emit_explosion(pos, num_particles=8, is_danger=True)
                    
            # 3. 更新整个粒子动力学系统
            self.radar_view.particle_system.update()
            
        # 重绘
        self.radar_view.update()
        
    def set_view(self, preset: str):
        """设置视角"""
        if self.radar_view.camera:
            self.radar_view.camera.set_preset_view(preset)
            
    def reset_camera(self):
        """重置相机"""
        if self.radar_view.camera:
            self.radar_view.camera.reset()
            
    def on_range_changed(self, value):
        """范围改变"""
        self.radar_view.max_range = float(value)
        self.range_label.setText(f"{value}m")
        
    def add_target(self, x: float, y: float, z: float, label: str = ""):
        """添加目标"""
        self.radar_view.add_target([x, y, z], label)
