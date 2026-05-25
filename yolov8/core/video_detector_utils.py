import cv2
import numpy as np
import time
from typing import List, Tuple, Dict, Any, Optional

class FrameSkipManager:
    """智能帧跳过管理器
    负责根据场景复杂度、运动强度和 FPS 等信息计算推荐的帧跳过数。
    """
    def __init__(self, min_skip: int, max_skip: int):
        self.min_skip = min_skip
        self.max_skip = max_skip
        self._prev_frame_skip = None
        self._frame_skip_effectiveness = []

    def update(
        self,
        base_score: float,
        fps_history: List[float],
        object_history: List[int],
        last_keyframe_idx: int,
        max_skip_between_keyframes: int,
    ) -> int:
        adaptive_learning_rate = 0.2
        if self._frame_skip_effectiveness and len(fps_history) >= 3:
            recent_fps_avg = sum(fps_history[-3:]) / 3
            previous_fps_avg = (
                sum(fps_history[-6:-3]) / 3 if len(fps_history) >= 6 else recent_fps_avg
            )
            if recent_fps_avg > previous_fps_avg * 1.1:
                adaptive_learning_rate = 0.3
            elif recent_fps_avg < previous_fps_avg * 0.9:
                adaptive_learning_rate = 0.1

        target_skip = int((1 - base_score) * self.max_skip)
        if self._prev_frame_skip is not None:
            smoothed_skip = int(
                self._prev_frame_skip * (1 - adaptive_learning_rate)
                + target_skip * adaptive_learning_rate
            )
            new_skip = smoothed_skip
        else:
            new_skip = target_skip

        new_skip = max(self.min_skip, min(new_skip, self.max_skip))
        self._prev_frame_skip = new_skip
        if fps_history:
            self._frame_skip_effectiveness.append((new_skip, fps_history[-1]))
            if len(self._frame_skip_effectiveness) > 10:
                self._frame_skip_effectiveness.pop(0)
        return new_skip


class ResolutionAdapter:
    """自适应分辨率调整器
    负责根据 FPS 历史、场景复杂度等信息智能调整分辨率。
    """
    def __init__(
        self,
        min_resolution: int,
        max_resolution: int,
        resolution_step: int,
        min_fps: float,
        max_fps: float,
        fps_window_size: int = 5,
        resolution_change_interval: float = 2.0,
    ):
        self.min_resolution = min_resolution
        self.max_resolution = max_resolution
        self.resolution_step = resolution_step
        self.min_fps = min_fps
        self.max_fps = max_fps
        self.fps_window_size = fps_window_size
        self.resolution_change_interval = resolution_change_interval
        self.last_resolution_change = 0.0

    def should_adjust(self, fps_history: List[float], current_time: float) -> bool:
        if len(fps_history) < self.fps_window_size:
            return False
        if current_time - self.last_resolution_change < self.resolution_change_interval:
            return False
        return True

    def calculate_new_resolution(
        self, current_resolution: int, fps_history: List[float]
    ) -> Tuple[int, str]:
        current_time = time.time()
        if not self.should_adjust(fps_history, current_time):
            return current_resolution, "none"

        average_fps = sum(fps_history) / len(fps_history)
        fps_std = np.std(fps_history) if len(fps_history) > 1 else 0

        if fps_std > average_fps * 0.3:
            return current_resolution, "none"

        if average_fps < self.min_fps:
            fps_gap = self.min_fps - average_fps
            adaptive_step = int(self.resolution_step * min(2.0, 1.0 + fps_gap / 5.0))
            new_resolution = max(current_resolution - adaptive_step, self.min_resolution)
            if new_resolution != current_resolution:
                self.last_resolution_change = current_time
                return new_resolution, "decrease"

        elif average_fps > self.max_fps:
            fps_gap = average_fps - self.max_fps
            adaptive_step = int(self.resolution_step * min(2.0, 1.0 + fps_gap / 5.0))
            new_resolution = min(current_resolution + adaptive_step, self.max_resolution)
            if new_resolution != current_resolution:
                self.last_resolution_change = current_time
                return new_resolution, "increase"

        return current_resolution, "none"


class SceneAnalyzer:
    """场景复杂度分析器
    负责分析视频场景的复杂度，包括物体数量、边缘密度、纹理复杂度等。
    """
    def __init__(self, complexity_window_size: int = 3):
        self.complexity_window_size = complexity_window_size
        self.object_history = []

    def calculate_complexity(self, input_data: Any) -> float:
        if hasattr(input_data, "__len__") and len(input_data) > 0 and hasattr(input_data[0], "boxes"):
            results = input_data
            num_objects = len(results[0].boxes)
            self.object_history.append(num_objects)
            if len(self.object_history) > self.complexity_window_size:
                self.object_history.pop(0)
            avg_objects = sum(self.object_history) / len(self.object_history)
            complexity = min(avg_objects / 100.0, 1.0)
        else:
            frame = input_data
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 100, 200)
            edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
            texture_complexity = np.var(gray) / 10000
            complexity = 0.5 * min(edge_density * 5, 1.0) + 0.5 * min(texture_complexity, 1.0)
        return complexity


class MotionDetector:
    """运动检测器
    负责计算视频帧之间的运动强度。
    """
    def __init__(self, sensitivity: float = 1.0, window_size: int = 3):
        self.sensitivity = sensitivity
        self.window_size = window_size
        self.last_frame = None
        self.motion_history = []
        self.adaptive_threshold = 0.05

    def detect(self, current_frame: np.ndarray) -> float:
        if self.last_frame is None:
            self.last_frame = current_frame.copy()
            return 0.0

        # 转换为灰度图像
        gray_current = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
        gray_last = cv2.cvtColor(self.last_frame, cv2.COLOR_BGR2GRAY)

        # 计算帧差
        diff = cv2.absdiff(gray_last, gray_current)

        # 应用动态阈值
        noise_level = cv2.mean(diff)[0] * 0.1 * self.sensitivity
        threshold_value = int(20 + noise_level)
        threshold_value = max(5, min(100, threshold_value))

        _, thresh = cv2.threshold(diff, threshold_value, 255, cv2.THRESH_BINARY)

        # 形态学操作
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        # 运动区域百分比
        motion_area = cv2.countNonZero(thresh) / (thresh.shape[0] * thresh.shape[1])

        self.last_frame = current_frame.copy()

        # 更新历史和自适应阈值
        self.motion_history.append(motion_area)
        if len(self.motion_history) > self.window_size:
            self.motion_history.pop(0)

        if self.motion_history:
            avg_motion = sum(self.motion_history) / len(self.motion_history)
            self.adaptive_threshold = max(0.01, min(0.5, avg_motion * 1.5))

        return motion_area


class StreamHealthMonitor:
    """视频流健康监控器
    负责检测流状态、统计丢帧并触发重连。
    """
    def __init__(self, reconnect_threshold: int = 5, check_interval: float = 1.0):
        self.reconnect_threshold = reconnect_threshold
        self.check_interval = check_interval
        self.consecutive_failures = 0
        self.last_check_time = time.time()
        self.restart_count = 0
        self.is_healthy = True

    def update(self, frame_received: bool) -> bool:
        """
        更新流状态
        Returns:
            bool: 是否需要触发重连
        """
        current_time = time.time()
        
        if frame_received:
            self.consecutive_failures = 0
            self.is_healthy = True
        else:
            self.consecutive_failures += 1
            if self.consecutive_failures >= self.reconnect_threshold:
                self.is_healthy = False
        
        # 决定是否重连
        if not self.is_healthy:
            # 如果是首次尝试重连，或者已过检查间隔
            if self.restart_count == 0 or current_time - self.last_check_time >= self.check_interval:
                self.last_check_time = current_time
                self.restart_count += 1
                return True
        return False

    def reset(self):
        """重置状态"""
        self.consecutive_failures = 0
        self.is_healthy = True
        self.last_check_time = time.time()


class KeyframeDetector:
    """关键帧检测器
    负责检测视频中的关键帧，基于运动强度、场景复杂度、物体变化等。
    """
    def __init__(
        self,
        threshold: float = 0.15,
        complexity_weight: float = 0.5,
        motion_weight: float = 0.5,
        adaptive_threshold: bool = True,
        complexity_window_size: int = 3,
    ):
        self.threshold = threshold
        self.complexity_weight = complexity_weight
        self.motion_weight = motion_weight
        self.adaptive_threshold = adaptive_threshold
        self.complexity_window_size = complexity_window_size
        self.keyframe_history = []
        self._prev_edge_density = None

    def detect(
        self,
        frame: np.ndarray,
        motion_intensity: float,
        scene_complexity: float,
        object_history: List[int],
        motion_history: List[float],
    ) -> bool:
        base_score = self.complexity_weight * scene_complexity + self.motion_weight * motion_intensity
        object_change_score = 0.0
        if len(object_history) >= 2:
            object_change = abs(object_history[-1] - object_history[-2]) / max(1, object_history[-2])
            object_change_score = min(object_change * 2.0, 1.0)

        edge_change_score = 0.0
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 100, 200)
        current_edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        if self._prev_edge_density is not None:
            edge_change = abs(current_edge_density - self._prev_edge_density) / max(0.01, self._prev_edge_density)
            edge_change_score = min(edge_change * 3.0, 1.0)
        self._prev_edge_density = current_edge_density

        combined_score = base_score + 0.3 * object_change_score + 0.2 * edge_change_score

        dynamic_threshold = self.threshold
        if len(motion_history) >= self.complexity_window_size:
            motion_std = np.std(motion_history)
            dynamic_threshold = max(0.05, self.threshold * (1 - motion_std * 2.0))

        is_keyframe = combined_score > dynamic_threshold

        if self.adaptive_threshold and is_keyframe:
            keyframe_info = {
                "motion": motion_intensity,
                "complexity": scene_complexity,
                "score": combined_score,
                "object_change": object_change_score,
                "edge_change": edge_change_score,
            }
            self.keyframe_history.append(keyframe_info)
            if len(self.keyframe_history) > 20:
                self.keyframe_history.pop(0)
            self._update_adaptive_threshold()

        return is_keyframe

    def _update_adaptive_threshold(self):
        if len(self.keyframe_history) < self.complexity_window_size * 2:
            return
        avg_keyframe_motion = sum([kf["motion"] for kf in self.keyframe_history[-10:]]) / min(
            10, len(self.keyframe_history)
        )
        avg_keyframe_complexity = sum([kf["complexity"] for kf in self.keyframe_history[-10:]]) / min(
            10, len(self.keyframe_history)
        )
        self.threshold = max(0.05, min(0.5, avg_keyframe_motion * 0.8 + avg_keyframe_complexity * 0.2))
