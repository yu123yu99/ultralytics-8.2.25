#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Detector State Manager
剥离自 video_detector.py，负责管理推理过程中的所有统计数据、FPS 历史及安全性指标。
"""

import time
from typing import Dict, Any, List
from collections import deque

class DetectorStateManager:
    def __init__(self):
        # 统计计数
        self.total_detections = 0
        self.total_frames_processed = 0
        self.total_videos_processed = 0
        self.successful_detections = 0
        self.failed_detections = 0
        self.total_detection_time = 0.0
        
        # 性能追踪
        self.fps_history = deque(maxlen=30)
        self.fps_window_size = 5
        self.last_resolution_change = time.time()
        
        # 场景分析数据
        self.object_history = deque(maxlen=10)
        self.motion_history = deque(maxlen=10)
        self.keyframe_history = deque(maxlen=20)
        
        # 内部锁 (如果需要线程安全的状态更新)
        import threading
        self._lock = threading.Lock()

    def update_frame_stats(self, frame_processing_time: float):
        """更新单帧处理统计"""
        with self._lock:
            self.total_frames_processed += 1
            self.total_detection_time += frame_processing_time
            if frame_processing_time > 0:
                fps = 1.0 / frame_processing_time
                self.fps_history.append(fps)

    def get_statistics(self) -> Dict[str, Any]:
        """获取汇总报表数据"""
        with self._lock:
            avg_fps = (self.total_frames_processed / self.total_detection_time 
                       if self.total_detection_time > 0 else 0.0)
            
            return {
                "total_detections": self.total_detections,
                "total_videos_processed": self.total_videos_processed,
                "successful_detections": self.successful_detections,
                "failed_detections": self.failed_detections,
                "success_rate": (self.successful_detections / self.total_detections 
                                if self.total_detections > 0 else 0.0),
                "total_frames_processed": self.total_frames_processed,
                "average_fps": round(avg_fps, 2),
                "total_detection_time": round(self.total_detection_time, 2)
            }

    def reset_session(self):
        """重置当前检测会话"""
        with self._lock:
            self.total_frames_processed = 0
            self.total_detection_time = 0.0
            self.fps_history.clear()
