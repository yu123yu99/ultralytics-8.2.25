"""
统一视频检测基类模块
提供基础的视频检测功能，统一视频检测和边缘部署中的重复功能
"""

import cv2
import os
import sys
import time
import argparse
import torch
from pathlib import Path
from typing import Optional, Callable, Dict, Any, Union
from threading import Lock

# 统一日志系统
from yolov8.utils.common.standardized_logger import get_logger
from yolov8.utils.common.event_bus import event_bus
from yolov8.utils.inference_config import DEFAULT_MODEL_PATH

# ✅ 新增：状态管理器与错误服务
from yolov8.core.detector_state import DetectorStateManager
from yolov8.utils.common.error_management import UnifiedErrorHandler

logger = get_logger(__name__)

# ... (创建 monitor 的 mock 逻辑保持不变)

class BaseVideoDetector:
    """
    基础视频检测器类 - 现代化重构版
    具体实现已委托给各个组件类 (VideoStreamHandler, InferenceEngine, DetectorStateManager)
    """

    _model_cache = {}
    _config_manager = None
    _path_helper = None

    @classmethod
    def _get_config_manager(cls):
        if cls._config_manager is None:
            from yolov8.utils.config import config
            cls._config_manager = config
        return cls._config_manager

    def __init__(
        self,
        model_path: str,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        img_size: int = 640,
        monitor=None,
        device: str = "auto",
        dynamic_resolution: bool = False,
        **kwargs
    ):
        self._config = self._get_config_manager()
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.img_size = img_size
        self.monitor = monitor
        self.device = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        self.dynamic_resolution = dynamic_resolution

        # 1. 初始化核心状态机
        self.state = DetectorStateManager()

        # 2. 初始化各种子组件 (由子类或工厂方法注入更好，这里暂时保持 inline 以兼容)
        # 从工具模块导入提取出的类 (KeyframeDetector, MotionDetector, StreamHealthMonitor 已在顶层导入)
        from yolov8.core.video_detector_utils import KeyframeDetector, MotionDetector, StreamHealthMonitor, ResolutionAdapter, FrameSkipManager, SceneAnalyzer
        
        self._resolution_adapter = ResolutionAdapter(
            min_resolution=kwargs.get("min_resolution", 320),
            max_resolution=kwargs.get("max_resolution", 1280),
            resolution_step=kwargs.get("resolution_step", 64),
            min_fps=kwargs.get("min_fps", 15.0),
            max_fps=kwargs.get("max_fps", 30.0)
        )
        self._frame_skip_manager = FrameSkipManager(min_skip=0, max_skip=10)
        self._scene_analyzer = SceneAnalyzer()
        self._motion_detector = MotionDetector()
        self._keyframe_detector = KeyframeDetector()
        self._stream_monitor = StreamHealthMonitor()

        # 3. 加载模型 (核心加速)
        self._load_model(model_path)
        
        # 4. 初始化锁
        self._inference_lock = Lock()

    def _load_model(self, model_path: str):
        """模型加载逻辑，支持缓存"""
        cache_key = f"{model_path}_{self.device}_{self.conf_threshold}"
        if cache_key in self._model_cache:
            self.model = self._model_cache[cache_key]
            logger.debug(f"从缓存载入模型: {model_path}")
        else:
            from ultralytics import YOLO
            try:
                self.model = YOLO(model_path)
                self._model_cache[cache_key] = self.model
            except Exception as e:
                UnifiedErrorHandler.handle_error(e, context=f"模型加载失败: {model_path}")
                raise

    def process_frame(self, frame):
        """处理单帧"""
        h, w = frame.shape[:2]
        if max(h, w) > self.img_size:
            scale = self.img_size / max(h, w)
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

        with self._inference_lock:
            results = self.model(frame, conf=self.conf_threshold, iou=self.iou_threshold, device=self.device, verbose=False)
        return results[0].plot(), results

    def detect_video(self, video_path: str, **kwargs):
        """视频检测高阶流程实现"""
        from yolov8.core.video_detector_stream import VideoStreamHandler
        
        stream = VideoStreamHandler(self._config, None)
        try:
            cap, video_name, is_webcam = stream.open_source(video_path)
            fps, width, height, total_frames = stream.get_video_info()
            
            # 设置输出
            out = stream.setup_writer(kwargs.get("output_path"), width, height, fps)
            
            logger.info(f"开始检测: {video_name} | {width}x{height} @ {fps} FPS")
            self.state.reset_session()
            self.state.total_detections += 1

            while True:
                start_time = time.time()
                ret, frame = cap.read()
                
                if not ret:
                    if is_webcam and self._stream_monitor.update(False):
                        logger.warning("连接丢失，正在重连...")
                        cap, _, _ = stream.open_source(video_path)
                        continue
                    break
                
                # 推理核心
                annotated_frame, results = self.process_frame(frame)
                
                # 更新状态
                self.state.update_frame_stats(time.time() - start_time)
                
                # 动态调整 (如果启用)
                if self.dynamic_resolution:
                    new_res, _ = self._resolution_adapter.calculate_new_resolution(self.img_size, list(self.state.fps_history))
                    self.img_size = new_res

                # 显示与保存
                if kwargs.get("show_result", True):
                    cv2.imshow("Detection", annotated_frame)
                if out:
                    out.write(annotated_frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                    
            self.state.successful_detections += 1
        except Exception as e:
            self.state.failed_detections += 1
            UnifiedErrorHandler.handle_error(e, context="视频流检测异常")
        finally:
            stream.release()
            stats = self.state.get_statistics()
            logger.info(f"检测概要: {stats}")

    def get_statistics(self):
        return self.state.get_statistics()

# 保持对外的兼容性类
class VideoDetector(BaseVideoDetector):
    pass

# 向后兼容的函数接口
def detect_video(video_path, **kwargs):
    detector = VideoDetector(kwargs.get("model_path", DEFAULT_MODEL_PATH), **kwargs)
    detector.detect_video(video_path, **kwargs)

def run_video_detection(*args, **kwargs):
    from yolov8.core.video_detector_api import run_video_detection as _run
    return _run(*args, **kwargs)

if __name__ == "__main__":
    from yolov8.core.video_detector_cli import main
    main()
