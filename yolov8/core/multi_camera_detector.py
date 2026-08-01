"""Validated multi-camera batch detection coordinator."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from datetime import datetime
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from yolov8.core.multi_camera_config import MultiCameraSettings
from yolov8.core.multi_camera_stream import CameraStream


def _probability(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    normalized = float(value)
    if not np.isfinite(normalized) or not 0.0 <= normalized <= 1.0:
        raise ValueError(f"{name} must be finite and between 0 and 1")
    return normalized


def _nonnegative_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    normalized = int(value)
    if normalized < 0:
        raise ValueError(f"{name} must be non-negative")
    return normalized


def _boolean(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be boolean")
    return value


class MultiCameraDetector:
    """Coordinate source lifecycles and one batch inference call per cycle."""

    def __init__(
        self,
        model_path: str | None,
        camera_sources: Sequence[str],
        conf_threshold: float | None = None,
        iou_threshold: float | None = None,
        frame_skip: int | None = None,
        sync_mode: bool | None = None,
        logger: logging.Logger | None = None,
        rtsp_manager: Any = None,
        config_manager: Any = None,
        inference_engine: Any = None,
        settings: MultiCameraSettings | None = None,
    ) -> None:
        from yolov8.utils.config import get_config_manager

        self.config = get_config_manager() if config_manager is None else config_manager
        self.settings = settings or MultiCameraSettings.from_config(self.config)

        normalized_model_path = (
            str(model_path).strip()
            if model_path is not None
            else None
        )
        if model_path is not None and not normalized_model_path:
            raise ValueError("model_path must not be empty")
        if isinstance(camera_sources, (str, bytes)) or not isinstance(
            camera_sources, Sequence
        ):
            raise TypeError("camera_sources must be a sequence")
        normalized_sources = [str(source).strip() for source in camera_sources]
        if not normalized_sources:
            raise ValueError("at least one camera source is required")
        if len(normalized_sources) > self.settings.max_sources:
            raise ValueError(
                f"camera source count exceeds configured limit "
                f"{self.settings.max_sources}"
            )
        if any(not source for source in normalized_sources):
            raise ValueError("camera sources must not be empty")
        if any(
            any(character in source for character in ("\x00", "\r", "\n"))
            for source in normalized_sources
        ):
            raise ValueError("camera source contains unsafe control characters")
        if len(set(normalized_sources)) != len(normalized_sources):
            raise ValueError("camera sources must be unique")

        self.model_path: str | None = normalized_model_path
        self.camera_sources = normalized_sources
        self.conf_threshold = _probability(
            self.settings.conf_threshold if conf_threshold is None else conf_threshold,
            "conf_threshold",
        )
        self.iou_threshold = _probability(
            self.settings.iou_threshold if iou_threshold is None else iou_threshold,
            "iou_threshold",
        )
        self.frame_skip = _nonnegative_integer(
            self.settings.frame_skip if frame_skip is None else frame_skip,
            "frame_skip",
        )
        self.sync_mode = _boolean(
            self.settings.sync_mode if sync_mode is None else sync_mode,
            "sync_mode",
        )
        self.rtsp_manager = rtsp_manager
        self.logger = logger if logger is not None else logging.getLogger(__name__)
        self._owns_engine = inference_engine is None
        self._owns_model = False
        self.engine: Any = None
        self.model: Any = None
        self._load_runtime(inference_engine)

        self.camera_streams = [
            CameraStream(
                source=source,
                camera_id=index,
                model=self.engine if self.engine is not None else self.model,
                conf_threshold=self.conf_threshold,
                iou_threshold=self.iou_threshold,
                logger=self.logger,
                rtsp_manager=rtsp_manager,
                config_manager=self.config,
                settings=self.settings,
            )
            for index, source in enumerate(self.camera_sources)
        ]
        self.is_running = False
        self.detection_callback: Callable[[dict[int, Any]], None] | None = None
        self._state_lock = threading.RLock()
        self._inference_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._starting = False
        self._closed = False
        self._runtime_released = False
        self._pending_frames: dict[int, tuple[CameraStream, np.ndarray, int]] = {}
        self.stats: dict[str, Any] = {
            "total_frames": 0,
            "total_detections": 0,
            "fps_history": deque(maxlen=100),
            "error_count": 0,
            "start_time": None,
            "elapsed_time": 0.0,
        }

    def _load_runtime(self, inference_engine: Any) -> None:
        if inference_engine is not None:
            if not callable(getattr(inference_engine, "predict_raw", None)):
                raise TypeError("inference_engine must provide predict_raw()")
            self.engine = inference_engine
            if getattr(self.engine, "model", None) is None:
                loader = getattr(self.engine, "load_model", None)
                if not callable(loader):
                    raise TypeError("inference_engine must provide load_model()")
                loader(self.model_path)
            self.model = getattr(self.engine, "model", None)
            self.model_path = (
                getattr(self.engine, "active_model_path", None)
                or self.model_path
            )
            return

        candidate = None
        try:
            from yolov8.core.inference.inference_engine import InferenceEngine

            candidate = InferenceEngine(self.config)
            if candidate.model is None:
                candidate.load_model(self.model_path)
            if not callable(getattr(candidate, "predict_raw", None)):
                raise TypeError("InferenceEngine must provide predict_raw()")
            self.engine = candidate
            self.model = candidate.model
            self.model_path = (
                getattr(candidate, "active_model_path", None)
                or self.model_path
            )
            return
        except Exception as engine_error:
            if candidate is not None:
                releaser = getattr(candidate, "release", None)
                if callable(releaser):
                    try:
                        releaser()
                    except Exception:
                        self.logger.warning(
                            "Failed to release partially initialized inference engine",
                            exc_info=True,
                        )
            self.logger.warning(
                "InferenceEngine initialization failed: %s",
                engine_error,
            )
            raise RuntimeError(
                "multi-camera inference engine initialization failed"
            ) from engine_error

    def set_detection_callback(
        self,
        callback: Callable[[dict[int, Any]], None] | None,
    ) -> None:
        if callback is not None and not callable(callback):
            raise TypeError("detection callback must be callable or null")
        self.detection_callback = callback

    @property
    def backend_status(self) -> dict[str, Any]:
        """Return a stable snapshot of the shared inference backend."""

        from yolov8.core.inference.backend_runtime_status import (
            build_backend_runtime_status,
        )

        runtime = self.engine if self.engine is not None else self.model
        return build_backend_runtime_status(runtime)

    def reload_backend_policy(self) -> dict[str, Any]:
        """Re-evaluate backend policy without racing an active batch inference."""

        with self._state_lock:
            if self._closed:
                raise RuntimeError("multi-camera detector is closed")
        loader = getattr(self.engine, "load_model", None)
        if not callable(loader):
            raise RuntimeError(
                "multi-camera inference engine does not support backend policy reload"
            )
        with self._inference_lock:
            loader()
            self.model = getattr(self.engine, "model", None)
            self.model_path = (
                getattr(self.engine, "active_model_path", None)
                or self.model_path
            )
        return self.backend_status

    def _finish_startup(self) -> None:
        with self._state_lock:
            self._starting = False

    def start(self) -> bool:
        with self._state_lock:
            if self._closed:
                raise RuntimeError("multi-camera detector is closed")
            if self.is_running:
                return True
            if self._starting:
                raise RuntimeError("multi-camera startup is already in progress")
            self._starting = True
            self._stop_event.clear()

        started_streams: list[CameraStream] = []
        try:
            for stream in self.camera_streams:
                if self._stop_event.is_set():
                    raise RuntimeError("multi-camera startup was cancelled")
                stream.start()
                started_streams.append(stream)
                if self._stop_event.is_set():
                    raise RuntimeError("multi-camera startup was cancelled")
            with self._state_lock:
                if self._stop_event.is_set():
                    raise RuntimeError("multi-camera startup was cancelled")
                self.is_running = True
                self._pending_frames.clear()
                self.stats["start_time"] = time.monotonic()
                self.stats["total_frames"] = 0
                self.stats["total_detections"] = 0
                self.stats["error_count"] = 0
                self.stats["fps_history"].clear()
                self.stats["elapsed_time"] = 0.0
        except Exception:
            for stream in reversed(started_streams):
                try:
                    stream.stop()
                except Exception:
                    self.logger.warning(
                        "Failed to roll back camera %s",
                        stream.camera_id,
                        exc_info=True,
                    )
            raise
        finally:
            self._finish_startup()
        self.logger.info(
            "Multi-camera detector started with %d sources",
            len(self.camera_streams),
        )
        return True

    def stop(self) -> bool:
        with self._state_lock:
            if self.is_running and self.stats["start_time"] is not None:
                self.stats["elapsed_time"] = max(
                    0.0,
                    time.monotonic() - self.stats["start_time"],
                )
            self.is_running = False
            self._stop_event.set()
            self._pending_frames.clear()
        clean = True
        for stream in self.camera_streams:
            try:
                clean = stream.stop() and clean
            except Exception:
                self.logger.warning(
                    "Failed to stop camera %s",
                    stream.camera_id,
                    exc_info=True,
                )
                clean = False
                with self._state_lock:
                    self.stats["error_count"] += 1
        self.logger.info("Multi-camera detector stopped (clean=%s)", clean)
        return clean

    def close(self) -> bool:
        with self._state_lock:
            already_closed = self._closed
        if already_closed:
            return True
        clean = self.stop()
        runtime = self.engine if self._owns_engine else self.model
        owns_runtime = self._owns_engine or self._owns_model
        if owns_runtime and runtime is not None and not self._runtime_released:
            closer = getattr(runtime, "release", None) or getattr(
                runtime, "close", None
            )
            if callable(closer):
                try:
                    closer()
                    self._runtime_released = True
                except Exception:
                    self.logger.warning(
                        "Failed to release owned inference runtime",
                        exc_info=True,
                    )
                    clean = False
            else:
                self._runtime_released = True
        with self._state_lock:
            self._closed = clean
        return clean

    def __enter__(self) -> "MultiCameraDetector":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> bool:
        self.close()
        return False

    def _collect_frames(
        self,
    ) -> list[tuple[CameraStream, np.ndarray, int]]:
        active_streams = [stream for stream in self.camera_streams if stream.is_running]
        active_ids = {stream.camera_id for stream in active_streams}
        for stale_id in set(self._pending_frames) - active_ids:
            self._pending_frames.pop(stale_id, None)

        collected: list[tuple[CameraStream, np.ndarray, int]] = []
        for stream in active_streams:
            try:
                success, frame = stream.read_frame()
            except Exception:
                self.logger.exception(
                    "Failed to read camera %s",
                    stream.camera_id,
                )
                with self._state_lock:
                    self.stats["error_count"] += 1
                continue
            if not success or frame is None:
                continue
            frame_count = stream.frame_count
            if self.frame_skip > 0 and frame_count % (self.frame_skip + 1) != 0:
                continue
            item = (stream, frame, frame_count)
            if self.sync_mode:
                self._pending_frames[stream.camera_id] = item
            else:
                collected.append(item)

        if not self.sync_mode:
            return collected
        if not active_streams or active_ids - set(self._pending_frames):
            return []
        synchronized = [
            self._pending_frames.pop(stream.camera_id) for stream in active_streams
        ]
        return synchronized

    def _predict_batch(self, frames: list[np.ndarray]) -> list[Any]:
        if self.engine is not None:
            raw_results = self.engine.predict_raw(
                frames,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                verbose=False,
            )
        else:
            predictor = getattr(self.model, "predict", None)
            if not callable(predictor):
                raise TypeError("model must provide predict()")
            raw_results = predictor(
                frames,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                verbose=False,
            )
        if raw_results is None or isinstance(raw_results, (str, bytes)):
            raise TypeError("batch inference must return one result per frame")
        try:
            results = list(raw_results)
        except TypeError as exc:
            raise TypeError("batch inference must return an iterable result") from exc
        if len(results) != len(frames):
            raise RuntimeError(
                f"batch inference returned {len(results)} results for "
                f"{len(frames)} frames"
            )
        return results

    def get_statistics(self) -> dict[str, Any]:
        with self._state_lock:
            start_time = self.stats["start_time"]
            if self.is_running and start_time is not None:
                elapsed = max(0.0, time.monotonic() - start_time)
            else:
                elapsed = float(self.stats["elapsed_time"])
            history = list(self.stats["fps_history"])
            total_frames = int(self.stats["total_frames"])
            return {
                "total_frames": total_frames,
                "total_detections": int(self.stats["total_detections"]),
                "error_count": int(self.stats["error_count"]),
                "elapsed_time": elapsed,
                "average_fps": total_frames / elapsed if elapsed > 0 else 0.0,
                "cameras_count": len(self.camera_streams),
                "is_running": self.is_running,
                "recent_fps": history,
                "average_recent_fps": (sum(history) / len(history) if history else 0.0),
            }

    def detect_all(self) -> dict[int, Any]:
        with self._state_lock:
            closed = self._closed
        if closed:
            raise RuntimeError("multi-camera detector is closed")

        started_at = time.perf_counter()
        with self._inference_lock:
            collected = self._collect_frames()
            if not collected:
                return {}
            frames = [item[1] for item in collected]
            try:
                batch_results = self._predict_batch(frames)
            except Exception:
                self.logger.exception("Multi-camera batch inference failed")
                with self._state_lock:
                    self.stats["error_count"] += len(frames)
                return {}

        results: dict[int, Any] = {}
        detections = 0
        for (stream, frame, frame_count), result in zip(
            collected,
            batch_results,
            strict=True,
        ):
            if result is None:
                with self._state_lock:
                    self.stats["error_count"] += 1
                continue
            boxes = getattr(result, "boxes", None)
            try:
                count = len(boxes) if boxes is not None else 0
            except Exception:
                self.logger.exception(
                    "Camera %s returned an invalid detection result",
                    stream.camera_id,
                )
                with self._state_lock:
                    self.stats["error_count"] += 1
                continue
            detections += count
            stream.last_results = result
            results[stream.camera_id] = {
                "frame": frame,
                "result": result,
                "timestamp": time.monotonic(),
                "frame_count": frame_count,
                "stream_session_id": stream.stream_session_id,
                "num_detections": count,
            }

        elapsed = time.perf_counter() - started_at
        fps = len(results) / elapsed if results and elapsed > 0 else None
        fps_samples = () if fps is None else (fps,)
        with self._state_lock:
            self.stats["total_frames"] += len(results)
            self.stats["total_detections"] += detections
            self.stats["fps_history"].extend(fps_samples)

        callback = self.detection_callback
        if callback is not None and results:
            try:
                callback(dict(results))
            except Exception:
                self.logger.exception("Multi-camera detection callback failed")
                with self._state_lock:
                    self.stats["error_count"] += 1
        return results

    def get_stats(self) -> dict[str, Any]:
        from yolov8.utils.format_utils import format_duration, format_fps

        stats = self.get_statistics()
        recent = stats["recent_fps"]
        current_fps = recent[-1] if recent else 0.0
        average_fps = stats["average_recent_fps"]
        return {
            "total_frames": stats["total_frames"],
            "total_detections": stats["total_detections"],
            "avg_fps": average_fps,
            "avg_fps_formatted": (
                format_fps(average_fps) if average_fps > 0 else "0.00 FPS"
            ),
            "current_fps": current_fps,
            "current_fps_formatted": (
                format_fps(current_fps) if current_fps > 0 else "0.00 FPS"
            ),
            "error_count": stats["error_count"],
            "runtime_seconds": stats["elapsed_time"],
            "runtime_formatted": format_duration(stats["elapsed_time"]),
            "num_cameras": len(self.camera_streams),
            "active_cameras": sum(
                1 for stream in self.camera_streams if stream.is_running
            ),
        }

    def run_continuous(
        self,
        show_result: bool = True,
        save_result: bool = False,
        output_dir: str | None = None,
    ) -> None:
        _boolean(show_result, "show_result")
        _boolean(save_result, "save_result")
        output_path: Path | None = None
        if save_result:
            if output_dir is None or not str(output_dir).strip():
                raise ValueError("output_dir is required when save_result is enabled")
            output_path = Path(output_dir).expanduser()
            output_path.mkdir(parents=True, exist_ok=True)

        self.start()
        try:
            while self.is_running and not self._stop_event.is_set():
                results = self.detect_all()
                for camera_id, data in results.items():
                    if not show_result and output_path is None:
                        continue
                    plotter = getattr(data["result"], "plot", None)
                    if not callable(plotter):
                        raise TypeError("detection result must provide plot()")
                    annotated = plotter()
                    if show_result:
                        cv2.imshow(f"Camera {camera_id}", annotated)
                    if output_path is not None:
                        timestamp = datetime.now().strftime(
                            self.settings.output_timestamp_format
                        )
                        filename = output_path / (
                            f"camera_{camera_id}_{data['frame_count']}_{timestamp}"
                            f"{self.settings.output_image_extension}"
                        )
                        if not cv2.imwrite(str(filename), annotated):
                            raise OSError(f"failed to save detection frame: {filename}")

                if show_result and (
                    cv2.waitKey(self.settings.preview_wait_ms) & 0xFF
                ) == ord("q"):
                    break
                self._stop_event.wait(self.settings.continuous_idle_wait_seconds)
        finally:
            self.stop()
            if show_result:
                try:
                    cv2.destroyAllWindows()
                except Exception:
                    self.logger.warning(
                        "Failed to destroy OpenCV windows",
                        exc_info=True,
                    )


def create_multi_camera_detector(
    model_path: str | None,
    camera_sources: Sequence[str],
    conf_threshold: float | None = None,
    iou_threshold: float | None = None,
    frame_skip: int | None = None,
    sync_mode: bool | None = None,
    logger: logging.Logger | None = None,
    rtsp_manager: Any = None,
    config_manager: Any = None,
    inference_engine: Any = None,
    settings: MultiCameraSettings | None = None,
) -> MultiCameraDetector:
    """Create one validated multi-camera detector."""
    return MultiCameraDetector(
        model_path=model_path,
        camera_sources=camera_sources,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        frame_skip=frame_skip,
        sync_mode=sync_mode,
        logger=logger,
        rtsp_manager=rtsp_manager,
        config_manager=config_manager,
        inference_engine=inference_engine,
        settings=settings,
    )


__all__ = [
    "CameraStream",
    "MultiCameraDetector",
    "MultiCameraSettings",
    "create_multi_camera_detector",
]
