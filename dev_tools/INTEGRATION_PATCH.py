#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检测流程集成补丁
Detection Pipeline Integration Patch

说明:
由于DetectorThread结构复杂,这个文件提供了集成跟踪器和3D功能的补丁代码。
请手动将这些代码添加到相应位置。
"""

# ============================================================================
# 补丁 1: 主窗口初始化 (window.py)
# ============================================================================
# 位置: MainWindow.__init__ 方法末尾
# 添加以下代码:

"""
# ✅ 初始化目标跟踪器
from yolov8.utils.simple_tracker import SimpleTracker
self.object_tracker = SimpleTracker(iou_threshold=0.3, max_age=30)

# ✅ 初始化3D功能集成器
from yolov8.gui.utils.features_3d_integrator import Features3DIntegrator
self.features_3d_integrator = Features3DIntegrator(self)

# 延迟初始化3D集成器 (等待UI组件创建完成)
from PySide6.QtCore import QTimer
QTimer.singleShot(1000, self._init_3d_integrator)
"""

# ============================================================================
# 补丁 2: 3D集成器初始化方法 (window.py)
# ============================================================================
# 位置: MainWindow类中,添加新方法:

"""
def _init_3d_integrator(self):
    \"\"\"初始化3D功能集成器\"\"\"
    try:
        if hasattr(self, 'features_3d_integrator'):
            self.features_3d_integrator.initialize()
            self.logger.info("3D功能集成器初始化成功")
    except Exception as e:
        self.logger.error(f"3D功能集成器初始化失败: {e}")
"""

# ============================================================================
# 补丁 3: DetectorThread信号连接 (window.py 或相关控制器)
# ============================================================================
# 位置: 连接DetectorThread信号的地方
# 添加以下代码:

"""
# 连接检测结果信号到3D功能处理
def on_detections_updated(detections):
    # 1. 添加跟踪
    if hasattr(self, 'object_tracker') and self.object_tracker:
        try:
            detections = self.object_tracker.update(detections)
        except Exception as e:
            self.logger.error(f"目标跟踪失败: {e}")
    
    # 2. 获取当前帧 (需要从video_display或其他地方获取)
    frame = None
    if hasattr(self, 'video_display') and self.video_display:
        frame = self.video_display.current_frame
    
    # 3. 更新3D功能
    if frame is not None and hasattr(self, 'features_3d_integrator'):
        try:
            self.features_3d_integrator.update_from_detections(frame, detections)
        except Exception as e:
            self.logger.error(f"3D功能更新失败: {e}")

# 连接信号
if hasattr(self, 'detector_thread') and self.detector_thread:
    self.detector_thread.detections_updated.connect(on_detections_updated)
"""

# ============================================================================
# 补丁 4: 简化的集成方案 (推荐)
# ============================================================================
# 如果上述方案太复杂,可以使用这个简化方案:
# 在VideoController或DetectionController中添加:

"""
def process_detection_results(self, frame, detections):
    \"\"\"处理检测结果\"\"\"
    # 1. 跟踪
    if hasattr(self.main_window, 'object_tracker'):
        detections = self.main_window.object_tracker.update(detections)
    
    # 2. 3D功能
    if hasattr(self.main_window, 'features_3d_integrator'):
        self.main_window.features_3d_integrator.update_from_detections(frame, detections)
    
    return detections
"""

# ============================================================================
# 使用说明
# ============================================================================
"""
1. 将补丁1的代码添加到 MainWindow.__init__ 方法末尾
2. 将补丁2的代码作为新方法添加到 MainWindow 类中
3. 选择补丁3或补丁4中的一个,根据项目结构选择合适的位置添加

推荐使用补丁4的简化方案,在现有的检测结果处理函数中添加跟踪和3D功能调用。
"""

# ============================================================================
# 测试代码
# ============================================================================
"""
# 测试跟踪器
from yolov8.utils.simple_tracker import SimpleTracker
tracker = SimpleTracker()

detections = [
    {'bbox': (100, 100, 200, 200), 'confidence': 0.9, 'class_id': 0, 'label': 'person'}
]

tracked = tracker.update(detections)
print(f"Track ID: {tracked[0]['track_id']}")

# 测试3D集成器
from yolov8.gui.utils.features_3d_integrator import Features3DIntegrator
import numpy as np

class MockWindow:
    pass

window = MockWindow()
integrator = Features3DIntegrator(window)

frame = np.zeros((480, 640, 3), dtype=np.uint8)
integrator.update_from_detections(frame, tracked)
"""
