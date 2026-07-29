"""OpenCV stream and writer ownership for single-video detection."""

from __future__ import annotations

import os
import queue
import threading
import time
from pathlib import Path
from typing import Any, Optional

import cv2

from yolov8.utils.logger import get_logger

logger = get_logger(__name__)


class VideoStreamHandler:
    """Own one capture and one optional writer."""

    def __init__(self, config_manager, path_helper) -> None:
        self.config = config_manager
        self.path_helper = path_helper
        self.cap = None
        self.out = None
        self.is_webcam = False
        self.video_name = ""

    def open_source(self, video_path: str | None):
        """Open a file or camera source using configured retry behavior."""
        from yolov8.utils.common.retry import retry

        configured_source = self.config.get("inference.source", None)
        if configured_source in (None, ""):
            configured_source = self.config.get("video.default_source", "")
        source = str(video_path if video_path not in (None, "") else configured_source).strip()
        if not source:
            raise ValueError("video source must not be empty")
        max_attempts = int(self.config.get("video.open_retry_attempts"))
        initial_delay = float(
            self.config.get("video.open_retry_initial_delay_seconds")
        )
        if max_attempts < 1 or initial_delay < 0:
            raise ValueError("video source retry configuration is invalid")

        @retry(
            max_attempts=max_attempts,
            initial_delay=initial_delay,
            backoff="exponential",
        )
        def _open():
            hardware_acceleration = str(
                self.config.get("video.hardware_acceleration")
            ).lower()
            api_preference = cv2.CAP_ANY
            if hardware_acceleration == "cuda" or (
                hardware_acceleration == "auto" and os.name != "nt"
            ):
                api_preference = cv2.CAP_FFMPEG

            is_camera = source.isdigit()
            if is_camera:
                source_id = int(source)
                capture = cv2.VideoCapture(source_id)
                video_name = f"webcam_{source_id}"
            else:
                capture = cv2.VideoCapture(source, api_preference)
                if hardware_acceleration in {"cuda", "cuvid"}:
                    capture.set(
                        cv2.CAP_PROP_HW_ACCELERATION,
                        cv2.VIDEO_ACCELERATION_ANY,
                    )
                video_name = Path(source).stem

            if not capture.isOpened():
                capture.release()
                raise ConnectionError(f"unable to open video source: {source}")
            return capture, video_name, is_camera

        if self.cap is not None:
            self.cap.release()
        self.cap, self.video_name, self.is_webcam = _open()
        return self.cap, self.video_name, self.is_webcam

    def get_video_info(self) -> tuple[int, int, int, int]:
        if self.cap is None:
            return 0, 0, 0, 0
        fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0:
            fps = int(self.config.get("video.fps"))
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return fps, width, height, total_frames

    def setup_writer(
        self,
        output_path: str,
        width: int,
        height: int,
        fps: int,
        fourcc_str: Optional[str] = None,
    ):
        """Create a validated writer and raise when the backend rejects it."""
        if not output_path:
            return None
        width = int(width)
        height = int(height)
        if width <= 0 or height <= 0:
            raise ValueError("video writer dimensions must be positive")

        if fourcc_str is None:
            platform_name = "windows" if os.name == "nt" else "linux"
            fourcc_str = self.config.get(f"video.encoders.{platform_name}", None)
            if not fourcc_str:
                fourcc_str = self.config.get("video.codec")
        codec = str(fourcc_str)
        if len(codec) != 4:
            raise ValueError("video codec must contain exactly four characters")

        target = Path(output_path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        target_fps = (
            float(self.config.get("webcam.fps", self.config.get("video.fps")))
            if self.is_webcam
            else float(fps)
        )
        if target_fps <= 0:
            raise ValueError("video writer FPS must be positive")

        writer = cv2.VideoWriter(
            str(target),
            cv2.VideoWriter_fourcc(*codec),
            target_fps,
            (width, height),
        )
        if not writer.isOpened():
            writer.release()
            raise RuntimeError(f"video writer failed to open: {target}")
        if self.out is not None:
            self.out.release()
        self.out = writer
        return writer

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self.out is not None:
            self.out.release()
            self.out = None
        try:
            cv2.destroyAllWindows()
        except cv2.error as exc:
            logger.debug("OpenCV window cleanup skipped: %s", exc)


class QueuedVideoStreamHandler(VideoStreamHandler):
    """Background capture reader with bounded backpressure."""

    def __init__(
        self,
        config_manager,
        path_helper,
        queue_size: int | None = None,
    ) -> None:
        super().__init__(config_manager, path_helper)
        configured_size = int(self.config.get("video.queue_size"))
        resolved_size = configured_size if queue_size is None else int(queue_size)
        if resolved_size < 1:
            raise ValueError("video queue size must be positive")
        self.frame_queue: queue.Queue[Any] = queue.Queue(maxsize=resolved_size)
        self.stop_event = threading.Event()
        self.read_thread: threading.Thread | None = None
        self.last_frame = None
        self.is_running = False

    def start_reading(self, video_path: str) -> None:
        if self.read_thread is not None and self.read_thread.is_alive():
            return
        self.stop_event.clear()
        self.open_source(video_path)
        self.is_running = True
        self.read_thread = threading.Thread(target=self._read_worker, daemon=True)
        self.read_thread.start()
        logger.info("Queued video reader started: %s", video_path)

    def _read_worker(self) -> None:
        threshold = float(self.config.get("video.queue_backpressure_threshold"))
        webcam_sleep = float(
            self.config.get("video.queue_webcam_backpressure_sleep_seconds")
        )
        file_sleep = float(
            self.config.get("video.queue_file_backpressure_sleep_seconds")
        )
        put_timeout = float(self.config.get("video.queue_put_timeout_seconds"))
        try:
            while not self.stop_event.is_set():
                if self.cap is None or not self.cap.isOpened():
                    time.sleep(file_sleep)
                    continue
                fill_rate = self.frame_queue.qsize() / self.frame_queue.maxsize
                if fill_rate > threshold:
                    time.sleep(webcam_sleep if self.is_webcam else file_sleep)
                ret, frame = self.cap.read()
                if not ret:
                    break
                if self.is_webcam and self.frame_queue.full():
                    try:
                        self.frame_queue.get_nowait()
                    except queue.Empty:
                        pass
                try:
                    self.frame_queue.put(frame, timeout=put_timeout)
                except queue.Full:
                    logger.warning("Video frame queue is full; dropping one frame")
        finally:
            self.is_running = False

    def read_frame(self) -> tuple[bool, Optional[Any]]:
        timeout = float(self.config.get("video.queue_read_timeout_seconds"))
        try:
            return True, self.frame_queue.get(timeout=timeout)
        except queue.Empty:
            return False, None

    def release(self) -> None:
        self.stop_event.set()
        if self.read_thread is not None:
            timeout = float(self.config.get("video.queue_join_timeout_seconds"))
            self.read_thread.join(timeout=timeout)
            if self.read_thread.is_alive():
                logger.warning("Queued video reader did not stop within %.2f seconds", timeout)
        self.read_thread = None
        super().release()
        with self.frame_queue.mutex:
            self.frame_queue.queue.clear()
        self.is_running = False


__all__ = ["QueuedVideoStreamHandler", "VideoStreamHandler"]
