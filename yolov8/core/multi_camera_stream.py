"""Capture lifecycle for one source in the multi-camera runtime."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from numbers import Integral, Real
from typing import Any

import cv2
import numpy as np

from yolov8.core.multi_camera_config import MultiCameraSettings


def _probability(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    normalized = float(value)
    if not np.isfinite(normalized) or not 0.0 <= normalized <= 1.0:
        raise ValueError(f"{name} must be finite and between 0 and 1")
    return normalized


class CameraStream:
    """Own one capture source and expose each source frame at most once."""

    def __init__(
        self,
        source: str,
        camera_id: int,
        model: Any,
        conf_threshold: float | None = None,
        iou_threshold: float | None = None,
        logger: logging.Logger | None = None,
        rtsp_manager: Any = None,
        config_manager: Any = None,
        settings: MultiCameraSettings | None = None,
        capture_factory: Callable[[Any], Any] | None = None,
    ) -> None:
        normalized_source = str(source).strip()
        if not normalized_source:
            raise ValueError("camera source must not be empty")
        if any(character in normalized_source for character in ("\x00", "\r", "\n")):
            raise ValueError("camera source contains unsafe control characters")
        if (
            isinstance(camera_id, bool)
            or not isinstance(camera_id, Integral)
            or int(camera_id) < 0
        ):
            raise ValueError("camera_id must be a non-negative integer")
        if model is None:
            raise TypeError("model must not be null")

        self.settings = settings or MultiCameraSettings.from_config(config_manager)
        self.source = normalized_source
        self.camera_id = int(camera_id)
        self.engine = model if callable(getattr(model, "predict_raw", None)) else None
        self.model = getattr(model, "model", None) if self.engine is not None else model
        self.conf_threshold = _probability(
            self.settings.conf_threshold if conf_threshold is None else conf_threshold,
            "conf_threshold",
        )
        self.iou_threshold = _probability(
            self.settings.iou_threshold if iou_threshold is None else iou_threshold,
            "iou_threshold",
        )
        self.logger = logger if logger is not None else logging.getLogger(__name__)
        self.rtsp_manager = rtsp_manager
        self.config = config_manager
        self._capture_factory = capture_factory or cv2.VideoCapture

        self.cap: Any = None
        self.is_running = False
        self.frame_count = 0
        self.last_frame: np.ndarray | None = None
        self.last_results: Any = None
        self.last_timestamp = 0.0
        self.stream_session_id = ""
        self._capture_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._rtsp_registered = False
        self._lifecycle_lock = threading.RLock()
        self._starting = False
        self._read_lock = threading.RLock()
        self._capture_lock = threading.RLock()
        self.lock = self._read_lock
        self._last_source_frame_token: tuple[str, int] | None = None
        self._last_read_frame_count = 0
        self.retry_count = 0
        self.last_error_time = 0.0

    @staticmethod
    def _valid_frame(frame: Any) -> bool:
        return (
            isinstance(frame, np.ndarray)
            and frame.size > 0
            and frame.ndim in {2, 3}
            and (
                np.issubdtype(frame.dtype, np.integer)
                or np.issubdtype(frame.dtype, np.floating)
            )
            and np.isfinite(frame).all()
        )

    @staticmethod
    def _release_capture(capture: Any) -> bool:
        if capture is None:
            return True
        release = getattr(capture, "release", None)
        if not callable(release):
            return False
        release()
        return True

    def _capture_snapshot(self) -> Any:
        with self._capture_lock:
            return self.cap

    def _detach_capture(self, expected: Any = None) -> Any:
        with self._capture_lock:
            if expected is not None and self.cap is not expected:
                return None
            capture = self.cap
            self.cap = None
            return capture

    def _replace_capture(self, capture: Any) -> None:
        with self._capture_lock:
            if self._stop_event.is_set():
                raise RuntimeError("camera opening was cancelled")
            old_capture = self.cap
            self.cap = capture
        if old_capture is not None and old_capture is not capture:
            try:
                self._release_capture(old_capture)
            except Exception:
                self.logger.warning(
                    "Failed to release replaced camera capture %s",
                    self.camera_id,
                    exc_info=True,
                )

    def _open_camera(self) -> bool:
        source: int | str = int(self.source) if self.source.isdigit() else self.source
        attempt = 0
        while True:
            attempt += 1
            capture = None
            try:
                capture = self._capture_factory(source)
                if not callable(getattr(capture, "isOpened", None)):
                    raise TypeError("capture object must provide isOpened()")
                if not capture.isOpened():
                    raise ConnectionError(
                        f"unable to open camera source: {self.source}"
                    )
                self._replace_capture(capture)
                self.retry_count = 0
                return True
            except Exception as exc:
                self.retry_count = attempt
                self.last_error_time = time.monotonic()
                if capture is not None:
                    try:
                        self._release_capture(capture)
                    except Exception:
                        self.logger.warning(
                            "Failed to release rejected camera capture %s",
                            self.camera_id,
                            exc_info=True,
                        )
                if attempt >= self.settings.open_retry_attempts:
                    self.logger.error(
                        "Unable to open camera %s after %d attempts: %s",
                        self.camera_id,
                        self.settings.open_retry_attempts,
                        exc,
                    )
                    raise
                delay = min(
                    self.settings.open_retry_initial_delay_seconds
                    * (2 ** (attempt - 1)),
                    self.settings.open_retry_max_delay_seconds,
                )
                self.logger.warning(
                    "Opening camera %s failed on attempt %d/%d: %s",
                    self.camera_id,
                    attempt,
                    self.settings.open_retry_attempts,
                    exc,
                )
                if self._stop_event.wait(delay):
                    raise RuntimeError("camera opening was cancelled") from exc

    def start(self) -> bool:
        with self._lifecycle_lock:
            if self._starting:
                raise RuntimeError("camera startup is already in progress")
            if self.is_running:
                return True
            if self._capture_thread is not None and self._capture_thread.is_alive():
                raise RuntimeError("previous camera capture thread is still running")
            self._stop_event.clear()
            self._starting = True

        try:
            started = self._start_runtime()
        finally:
            with self._lifecycle_lock:
                self._starting = False
        return started

    def _start_runtime(self) -> bool:
        self.frame_count = 0
        self._last_read_frame_count = 0
        self._last_source_frame_token = None
        self.stream_session_id = ""

        if self.rtsp_manager is not None:
            channel_id = str(self.camera_id)
            registered = False
            try:
                self.rtsp_manager.add_stream(
                    channel_id=channel_id,
                    source=self.source,
                    label=f"cam_{channel_id}",
                    fps_target=self.settings.fps_target,
                )
                registered = True
                self._rtsp_registered = True
                if self._stop_event.is_set():
                    raise RuntimeError("camera startup was cancelled")
                if not self.rtsp_manager.start_stream(channel_id):
                    raise RuntimeError(
                        f"RTSP manager failed to start camera {self.camera_id}"
                    )
                if self._stop_event.is_set():
                    raise RuntimeError("camera startup was cancelled")
            except Exception:
                if registered and self._rtsp_registered:
                    try:
                        removed = self.rtsp_manager.remove_stream(channel_id)
                        self._rtsp_registered = removed is False
                    except Exception:
                        self.logger.warning(
                            "Failed to roll back RTSP camera %s",
                            self.camera_id,
                            exc_info=True,
                        )
                self.is_running = False
                raise
            self.is_running = True
        else:
            self.is_running = True
            try:
                self._open_camera()
            except Exception as exc:
                self.logger.warning(
                    "Camera %s did not open during startup; background reconnect "
                    "will continue: %s",
                    self.camera_id,
                    exc,
                )
            if self._stop_event.is_set() or not self.is_running:
                capture = self._detach_capture()
                if capture is not None:
                    try:
                        self._release_capture(capture)
                    except Exception:
                        self.logger.warning(
                            "Failed to release cancelled camera %s",
                            self.camera_id,
                            exc_info=True,
                        )
                self.is_running = False
                raise RuntimeError("camera startup was cancelled")
            try:
                self._capture_thread = threading.Thread(
                    target=self._capture_loop,
                    name=f"CameraStream-{self.camera_id}-Capture",
                    daemon=True,
                )
                self._capture_thread.start()
            except Exception:
                self.is_running = False
                capture = self._detach_capture()
                if capture is not None:
                    self._release_capture(capture)
                self._capture_thread = None
                raise

        self.logger.info("Camera %s started: %s", self.camera_id, self.source)
        return True

    def stop(self) -> bool:
        self.is_running = False
        self._stop_event.set()
        clean = True

        if self.rtsp_manager is not None and self._rtsp_registered:
            try:
                result = self.rtsp_manager.remove_stream(str(self.camera_id))
                clean = result is not False
                if clean:
                    self._rtsp_registered = False
            except Exception:
                self.logger.warning(
                    "Failed to release RTSP camera %s",
                    self.camera_id,
                    exc_info=True,
                )
                clean = False
        else:
            capture = self._detach_capture()
            if capture is not None:
                try:
                    clean = self._release_capture(capture) and clean
                except Exception:
                    self.logger.warning(
                        "Failed to release camera %s",
                        self.camera_id,
                        exc_info=True,
                    )
                    clean = False

            thread = self._capture_thread
            if thread is not None and thread is not threading.current_thread():
                try:
                    thread.join(timeout=self.settings.capture_join_timeout_seconds)
                except Exception:
                    self.logger.warning(
                        "Failed while joining camera %s capture thread",
                        self.camera_id,
                        exc_info=True,
                    )
                    clean = False
                if thread.is_alive():
                    self.logger.warning(
                        "Camera %s capture thread did not stop within %.3f seconds",
                        self.camera_id,
                        self.settings.capture_join_timeout_seconds,
                    )
                    clean = False
                else:
                    self._capture_thread = None
            elif thread is threading.current_thread():
                clean = False

        with self._read_lock:
            self.last_frame = None
            self._last_read_frame_count = self.frame_count
        self.logger.info("Camera %s stopped (clean=%s)", self.camera_id, clean)
        return clean

    close = stop

    def _capture_loop(self) -> None:
        next_reconnect_at = 0.0
        try:
            while not self._stop_event.is_set() and self.is_running:
                capture = self._capture_snapshot()
                capture_open = False
                if capture is not None:
                    try:
                        opener = getattr(capture, "isOpened", None)
                        capture_open = callable(opener) and bool(opener())
                    except Exception as exc:
                        self.logger.warning(
                            "Camera %s status check failed: %s",
                            self.camera_id,
                            exc,
                        )
                if not capture_open:
                    now = time.monotonic()
                    if now >= next_reconnect_at:
                        next_reconnect_at = (
                            now + self.settings.reconnect_interval_seconds
                        )
                        try:
                            self._open_camera()
                        except Exception as exc:
                            self.logger.warning(
                                "Camera %s background reconnect failed: %s",
                                self.camera_id,
                                exc,
                            )
                    self._stop_event.wait(self.settings.reconnect_interval_seconds)
                    continue

                try:
                    success, frame = capture.read()
                except Exception as exc:
                    self.logger.warning(
                        "Camera %s read failed: %s",
                        self.camera_id,
                        exc,
                    )
                    success, frame = False, None

                if not success or not self._valid_frame(frame):
                    detached = self._detach_capture(capture)
                    if detached is not None:
                        try:
                            self._release_capture(detached)
                        except Exception:
                            self.logger.warning(
                                "Failed to release disconnected camera %s",
                                self.camera_id,
                                exc_info=True,
                            )
                    self.last_error_time = time.monotonic()
                    next_reconnect_at = (
                        self.last_error_time + self.settings.reconnect_interval_seconds
                    )
                    self._stop_event.wait(self.settings.reconnect_interval_seconds)
                    continue

                with self._read_lock:
                    self.last_frame = np.array(frame, copy=True)
                    self.last_timestamp = time.monotonic()
                    self.frame_count += 1
                self._stop_event.wait(self.settings.capture_success_sleep_seconds)
        finally:
            self.logger.debug("Camera %s capture thread exited", self.camera_id)

    def __enter__(self) -> "CameraStream":
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self.stop()
        return False

    def read_frame(self) -> tuple[bool, np.ndarray | None]:
        if not self.is_running:
            return False, None

        if self.rtsp_manager is not None:
            packet_reader = getattr(self.rtsp_manager, "get_frame_packet", None)
            if callable(packet_reader):
                packet = packet_reader(str(self.camera_id))
                if packet is None:
                    return False, None
                try:
                    frame, session_id, source_frame_id, timestamp = packet
                    source_frame_id = int(source_frame_id)
                    timestamp = float(timestamp)
                except (TypeError, ValueError, OverflowError) as exc:
                    self.logger.warning(
                        "Camera %s returned an invalid frame packet: %s",
                        self.camera_id,
                        exc,
                    )
                    return False, None
                if (
                    source_frame_id < 0
                    or not np.isfinite(timestamp)
                    or not self._valid_frame(frame)
                ):
                    return False, None
                token = (str(session_id), source_frame_id)
                if token == self._last_source_frame_token:
                    return False, None
                self._last_source_frame_token = token
                self.stream_session_id = token[0]
                self.frame_count = source_frame_id
                self.last_timestamp = timestamp
                return True, np.array(frame, copy=True)

            frame_reader = getattr(self.rtsp_manager, "get_frame", None)
            if not callable(frame_reader):
                raise TypeError("RTSP manager must provide a frame reader")
            frame = frame_reader(str(self.camera_id))
            if not self._valid_frame(frame):
                return False, None
            self.frame_count += 1
            self.last_timestamp = time.monotonic()
            return True, np.array(frame, copy=True)

        with self._read_lock:
            if (
                self.last_frame is None
                or self.frame_count == self._last_read_frame_count
            ):
                return False, None
            frame = np.array(self.last_frame, copy=True)
            self._last_read_frame_count = self.frame_count
            return True, frame

    def detect_frame(self, frame: np.ndarray) -> Any:
        if not self._valid_frame(frame):
            raise ValueError("frame must be a non-empty finite numeric image")
        try:
            if self.engine is not None:
                results = self.engine.predict_raw(
                    frame,
                    conf=self.conf_threshold,
                    iou=self.iou_threshold,
                    verbose=False,
                )
            else:
                predictor = getattr(self.model, "predict", None)
                if not callable(predictor):
                    raise TypeError("model must provide predict()")
                results = predictor(
                    frame,
                    conf=self.conf_threshold,
                    iou=self.iou_threshold,
                    verbose=False,
                )
            self.last_results = results[0] if results else None
            return self.last_results
        except Exception:
            self.logger.exception("Detection failed for camera %s", self.camera_id)
            return None


__all__ = ["CameraStream"]
