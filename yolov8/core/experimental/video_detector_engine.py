import cv2
import time
import threading
from typing import Dict, Any, Optional, Tuple, List
from yolov8.utils.logger import get_logger

logger = get_logger(__name__)

class InferenceEngine:
    """专门负责模型推理、分辨率自适应和性能监控的类"""

    def __init__(self, model, conf_threshold, iou_threshold, img_size, device, monitor=None):
        self.model = model
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.img_size = img_size
        self.device = device
        self.monitor = monitor
        self._inference_lock = threading.Lock()
        
        # 性能状态
        self.fps_history = []
        self.last_resolution_change = time.time()
        
    def process_frame(self, frame) -> Tuple[Any, Any]:
        """单帧执行推理并绘图"""
        h, w = frame.shape[:2]
        if max(h, w) > self.img_size:
            scale = self.img_size / max(h, w)
            new_w, new_h = int(w * scale), int(h * scale)
            frame = cv2.resize(frame, (new_w, new_h))

        with self._inference_lock:
            results = self.model(
                frame, 
                conf=self.conf_threshold, 
                iou=self.iou_threshold, 
                device=self.device, 
                verbose=False
            )
        
        annotated_frame = results[0].plot()
        return annotated_frame, results

    def update_stats(self, fps_real):
        """记录帧率并检查是否需要调整分辨率"""
        self.fps_history.append(fps_real)
        if len(self.fps_history) > 30:
            self.fps_history.pop(0)
            
    def adjust_resolution(self, current_res: int, min_fps: float, max_fps: float) -> int:
        """简单的分辨率调整逻辑（待进一步优化）"""
        if len(self.fps_history) < 10:
            return current_res
            
        avg_fps = sum(self.fps_history) / len(self.fps_history)
        if avg_fps < min_fps:
            new_res = max(320, current_res - 64)
            if new_res != current_res:
                logger.info(f"性能过低 (FPS={avg_fps:.1f}), 降低分辨率至 {new_res}")
                return new_res
        elif avg_fps > max_fps:
            new_res = min(1280, current_res + 64)
            if new_res != current_res:
                logger.info(f"性能充裕 (FPS={avg_fps:.1f}), 提高分辨率至 {new_res}")
                return new_res
        return current_res
