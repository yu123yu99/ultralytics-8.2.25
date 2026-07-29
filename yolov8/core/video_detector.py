"""Backward-compatible single-video detection runtime."""

from __future__ import annotations

import threading
import time
import weakref
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar

import cv2
import numpy as np
import torch

from yolov8.core.detector_state import DetectorStateManager
from yolov8.core.experimental.video_detector_stream import VideoStreamHandler
from yolov8.utils.common.error_management import UnifiedErrorHandler
from yolov8.utils.common.standardized_logger import get_logger
from yolov8.utils.inference_config import DEFAULT_MODEL_PATH

logger = get_logger(__name__)


def _validate_probability(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number between 0 and 1")
    normalized = float(value)
    if not 0.0 <= normalized <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1")
    return normalized


def _detection_count(results: Any) -> int:
    if not results:
        return 0
    boxes = getattr(results[0], "boxes", None)
    if boxes is None:
        return 0
    try:
        return len(boxes)
    except TypeError:
        return 0


class BaseVideoDetector:
    """Single-source detector with shared model ownership and deterministic cleanup."""

    # Kept as a weak compatibility view; ModelManager owns the strong LRU cache.
    _model_cache: ClassVar[weakref.WeakValueDictionary[str, Any]] = (
        weakref.WeakValueDictionary()
    )
    _model_inference_locks: ClassVar[
        weakref.WeakValueDictionary[tuple[str, str], threading.Lock]
    ] = weakref.WeakValueDictionary()
    _model_cache_lock = threading.Lock()
    _config_manager = None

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
        **kwargs,
    ) -> None:
        self._config = self._get_config_manager()
        self.conf_threshold = _validate_probability(
            conf_threshold,
            "conf_threshold",
        )
        self.iou_threshold = _validate_probability(iou_threshold, "iou_threshold")
        self.img_size = int(img_size)
        if self.img_size <= 0:
            raise ValueError("img_size must be greater than zero")
        self.monitor = monitor
        requested_device = str(device).strip().lower()
        if not requested_device:
            raise ValueError("device must not be empty")
        self.device = (
            "cuda:0"
            if requested_device == "auto" and torch.cuda.is_available()
            else "cpu"
            if requested_device == "auto"
            else requested_device
        )
        self.dynamic_resolution = bool(dynamic_resolution)
        self.state = DetectorStateManager()

        from yolov8.core.video_detector_utils import (
            FrameSkipManager,
            KeyframeDetector,
            MotionDetector,
            ResolutionAdapter,
            SceneAnalyzer,
            StreamHealthMonitor,
        )

        min_resolution = int(kwargs.get("min_resolution", 320))
        max_resolution = int(kwargs.get("max_resolution", 1280))
        resolution_step = int(kwargs.get("resolution_step", 64))
        min_fps = float(kwargs.get("min_fps", 15.0))
        max_fps = float(kwargs.get("max_fps", 30.0))
        if min_resolution <= 0 or max_resolution < min_resolution:
            raise ValueError("resolution bounds are invalid")
        if resolution_step <= 0:
            raise ValueError("resolution_step must be greater than zero")
        if min_fps <= 0 or max_fps < min_fps:
            raise ValueError("FPS bounds are invalid")
        self._resolution_adapter = ResolutionAdapter(
            min_resolution=min_resolution,
            max_resolution=max_resolution,
            resolution_step=resolution_step,
            min_fps=min_fps,
            max_fps=max_fps,
        )
        self._frame_skip_manager = FrameSkipManager(min_skip=0, max_skip=10)
        self._scene_analyzer = SceneAnalyzer()
        self._motion_detector = MotionDetector()
        self._keyframe_detector = KeyframeDetector()
        self._stream_monitor = StreamHealthMonitor()
        self._load_model(model_path)

    def _load_model(self, model_path: str) -> None:
        """Load through the process-wide model manager and share an inference lock."""
        from yolov8.utils.model_manager import model_cache_key, model_manager

        try:
            model = model_manager.get_model(model_path, device=self.device)
            lock_key = model_cache_key(model_path, self.device)
            with self._model_cache_lock:
                self.model = model
                try:
                    self._model_cache[str(lock_key)] = model
                except TypeError:
                    logger.debug("Loaded model does not support weak references")
                self._inference_lock = self._model_inference_locks.setdefault(
                    lock_key,
                    threading.Lock(),
                )
        except Exception as exc:
            UnifiedErrorHandler.handle_error(
                exc,
                context=f"model load failed: {model_path}",
            )
            raise

    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, Any]:
        """Run one inference while preserving the source frame dimensions."""
        if not isinstance(frame, np.ndarray) or frame.ndim < 2 or frame.size == 0:
            raise ValueError("frame must be a non-empty numpy array")
        with self._inference_lock:
            results = self.model(
                frame,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                imgsz=self.img_size,
                device=self.device,
                verbose=False,
            )
        if not results:
            raise RuntimeError("model returned no result objects")
        annotated = results[0].plot()
        if not isinstance(annotated, np.ndarray) or annotated.size == 0:
            raise RuntimeError("model returned an invalid annotated frame")
        if annotated.shape[:2] != frame.shape[:2]:
            annotated = cv2.resize(
                annotated,
                (int(frame.shape[1]), int(frame.shape[0])),
            )
        return annotated, results

    def _default_output_path(self, video_path: str, is_webcam: bool) -> str:
        output_dir = Path(str(self._config.get("video.output_dir"))).expanduser()
        suffix = str(self._config.get("video.output_suffix"))
        extension = str(self._config.get("video.output_extension"))
        timestamp_format = str(self._config.get("video.output_timestamp_format"))
        if not extension.startswith("."):
            extension = f".{extension}"
        stem = "webcam" if is_webcam else Path(video_path).stem
        timestamp = datetime.now().strftime(timestamp_format)
        return str(output_dir / f"{stem}{suffix}_{timestamp}{extension}")

    def _save_screenshot(
        self,
        frame: np.ndarray,
        screenshot_dir: str,
        frame_index: int,
    ) -> Path:
        target_dir = Path(screenshot_dir).expanduser()
        target_dir.mkdir(parents=True, exist_ok=True)
        timestamp_format = str(
            self._config.get("video.screenshot_timestamp_format")
        )
        timestamp = datetime.now().strftime(timestamp_format)
        target = target_dir / f"frame_{frame_index}_{timestamp}.jpg"
        if not cv2.imwrite(str(target), frame):
            raise RuntimeError(f"failed to write screenshot: {target}")
        return target

    def detect_video(self, video_path: str, **kwargs) -> dict[str, Any]:
        """Process one video or camera source and return a structured run report."""
        if not isinstance(video_path, str) or not video_path.strip():
            raise ValueError("video_path must be a non-empty string")
        frame_skip = int(
            kwargs.get(
                "frame_skip",
                self._config.get(
                    "video.frame_skip",
                    self._config.get("video.skip_frames", 0),
                ),
            )
        )
        if frame_skip < 0:
            raise ValueError("frame_skip must not be negative")
        max_reconnect_attempts = int(
            self._config.get("video.max_reconnect_attempts")
        )
        if max_reconnect_attempts < 0:
            raise ValueError("video.max_reconnect_attempts must not be negative")
        show_result = bool(kwargs.get("show_result", True))
        save_result = bool(
            kwargs.get("save_result", bool(kwargs.get("output_path")))
        )
        show_stats = bool(kwargs.get("show_stats", True))
        screenshot_dir = kwargs.get("screenshot_dir")

        stream = VideoStreamHandler(self._config, None)
        self.state.begin_video()
        frames_read = 0
        frames_inferred = 0
        detections = 0
        stopped_by_user = False
        resolved_output: str | None = None
        writer = None
        reconnect_attempts = 0
        started_at = time.perf_counter()
        try:
            cap, video_name, is_webcam = stream.open_source(video_path.strip())
            fps, _width, _height, total_frames = stream.get_video_info()
            if save_result:
                resolved_output = str(
                    kwargs.get("output_path")
                    or self._default_output_path(video_path, is_webcam)
                )
            logger.info(
                "Starting video detection: %s, fps=%s, frames=%s",
                video_name,
                fps,
                total_frames,
            )

            while True:
                ret, frame = cap.read()
                if not ret:
                    if is_webcam:
                        if self._stream_monitor.update(False):
                            reconnect_attempts += 1
                            if reconnect_attempts > max_reconnect_attempts:
                                raise ConnectionError(
                                    "video source reconnect limit exceeded"
                                )
                            cap.release()
                            cap, _, _ = stream.open_source(video_path.strip())
                        continue
                    break

                if is_webcam:
                    self._stream_monitor.update(True)
                    reconnect_attempts = 0
                frames_read += 1
                frame_started = time.perf_counter()
                should_infer = (frames_read - 1) % (frame_skip + 1) == 0
                if should_infer:
                    annotated_frame, results = self.process_frame(frame)
                    frame_detections = _detection_count(results)
                    detections += frame_detections
                    frames_inferred += 1
                    elapsed = time.perf_counter() - frame_started
                    self.state.update_frame_stats(
                        elapsed,
                        detection_count=frame_detections,
                    )
                    if self.dynamic_resolution:
                        self.img_size, _action = (
                            self._resolution_adapter.calculate_new_resolution(
                                self.img_size,
                                list(self.state.fps_history),
                            )
                        )
                else:
                    annotated_frame = frame

                if save_result and writer is None:
                    writer = stream.setup_writer(
                        resolved_output,
                        int(annotated_frame.shape[1]),
                        int(annotated_frame.shape[0]),
                        int(fps),
                    )
                if writer is not None:
                    writer.write(annotated_frame)

                if show_result:
                    cv2.imshow("Detection", annotated_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        stopped_by_user = True
                        break
                    if key == ord("s") and screenshot_dir:
                        self._save_screenshot(
                            annotated_frame,
                            str(screenshot_dir),
                            frames_read,
                        )

            if frames_read == 0:
                raise RuntimeError("video source produced no readable frames")
            self.state.finish_video(success=True)
            report = {
                "completed": True,
                "stopped_by_user": stopped_by_user,
                "source": video_path,
                "output_path": resolved_output if writer is not None else None,
                "frames_read": frames_read,
                "frames_inferred": frames_inferred,
                "detections": detections,
                "elapsed_seconds": time.perf_counter() - started_at,
                "statistics": self.state.get_statistics(),
            }
            if show_stats:
                logger.info("Video detection report: %s", report)
            return report
        except Exception as exc:
            self.state.finish_video(success=False)
            UnifiedErrorHandler.handle_error(
                exc,
                context="video stream detection failed",
            )
            raise
        finally:
            stream.release()

    def get_statistics(self) -> dict[str, Any]:
        return self.state.get_statistics()


class VideoDetector(BaseVideoDetector):
    """Historical public detector name."""


def detect_video(video_path, **kwargs):
    """Compatibility facade that separates constructor and run-time options."""
    options = dict(kwargs)
    model_path = options.pop("model_path", None) or DEFAULT_MODEL_PATH
    constructor_options: dict[str, Any] = {}
    aliases = {
        "conf": "conf_threshold",
        "iou": "iou_threshold",
        "imgsz": "img_size",
    }
    for source_name, target_name in aliases.items():
        value = options.pop(source_name, None)
        if value is not None:
            constructor_options[target_name] = value
    for name in (
        "conf_threshold",
        "iou_threshold",
        "img_size",
        "monitor",
        "device",
        "dynamic_resolution",
        "min_fps",
        "max_fps",
        "min_resolution",
        "max_resolution",
        "resolution_step",
    ):
        if name in options:
            value = options.pop(name)
            if value is not None:
                constructor_options[name] = value

    # The historical flag has no separate implementation; the state manager is light.
    options.pop("use_lightweight_monitor", None)
    detector = VideoDetector(model_path, **constructor_options)
    return detector.detect_video(video_path, **options)


def run_video_detection(*args, **kwargs):
    from yolov8.core.video_detector_api import run_video_detection as run

    return run(*args, **kwargs)


if __name__ == "__main__":
    from yolov8.core.video_detector_cli import main

    main()


__all__ = [
    "BaseVideoDetector",
    "VideoDetector",
    "detect_video",
    "run_video_detection",
]
