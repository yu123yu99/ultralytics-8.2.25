"""Thread-safe statistics for the single-video detection runtime."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any


class DetectorStateManager:
    def __init__(self) -> None:
        self.total_detections = 0
        self.total_frames_processed = 0
        self.total_videos_processed = 0
        self.successful_detections = 0
        self.failed_detections = 0
        self.total_detection_time = 0.0
        self.fps_history = deque(maxlen=30)
        self.fps_window_size = 5
        self.last_resolution_change = time.time()
        self.object_history = deque(maxlen=10)
        self.motion_history = deque(maxlen=10)
        self.keyframe_history = deque(maxlen=20)
        self._lock = threading.Lock()

    def begin_video(self) -> None:
        with self._lock:
            self.total_videos_processed += 1
            self.total_frames_processed = 0
            self.total_detection_time = 0.0
            self.fps_history.clear()

    def finish_video(self, *, success: bool) -> None:
        with self._lock:
            if success:
                self.successful_detections += 1
            else:
                self.failed_detections += 1

    def update_frame_stats(
        self,
        frame_processing_time: float,
        *,
        detection_count: int = 0,
    ) -> None:
        duration = float(frame_processing_time)
        count = int(detection_count)
        if duration < 0:
            raise ValueError("frame_processing_time must not be negative")
        if count < 0:
            raise ValueError("detection_count must not be negative")
        with self._lock:
            self.total_frames_processed += 1
            self.total_detections += count
            self.total_detection_time += duration
            if duration > 0:
                self.fps_history.append(1.0 / duration)

    def get_statistics(self) -> dict[str, Any]:
        with self._lock:
            average_fps = (
                self.total_frames_processed / self.total_detection_time
                if self.total_detection_time > 0
                else 0.0
            )
            success_rate = (
                self.successful_detections / self.total_videos_processed
                if self.total_videos_processed > 0
                else 0.0
            )
            return {
                "total_detections": self.total_detections,
                "total_videos_processed": self.total_videos_processed,
                "successful_detections": self.successful_detections,
                "failed_detections": self.failed_detections,
                "success_rate": success_rate,
                "total_frames_processed": self.total_frames_processed,
                "average_fps": round(average_fps, 2),
                "total_detection_time": round(self.total_detection_time, 2),
            }

    def reset_session(self) -> None:
        """Compatibility alias for callers that reset only per-video timing."""
        with self._lock:
            self.total_frames_processed = 0
            self.total_detection_time = 0.0
            self.fps_history.clear()


__all__ = ["DetectorStateManager"]
