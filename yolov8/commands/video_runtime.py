"""Shared OpenCV runtime for the video and webcam CLI commands."""

from __future__ import annotations

import math
import os
import re
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterator

from yolov8.core.stream_source_validator import classify_stream_source
from yolov8.utils.inference_config import get_inference_model_path
from yolov8.utils.logger import get_logger

logger = get_logger(__name__)

_CAPTURE_ENV_LOCK = threading.Lock()


@dataclass(frozen=True)
class VideoRunOptions:
    """Runtime options selected by one CLI invocation."""

    source: object
    show: bool = False
    save_video: bool = False
    save_hit_frames: bool = False
    window_title: str = "Video Inference"


@dataclass(frozen=True)
class VideoRunReport:
    """Observable result of one completed video run."""

    source: str
    source_kind: str
    frames_read: int
    detections: int
    saved_hit_frames: int
    output_path: str | None
    stopped_by_user: bool


class VideoSourceError(RuntimeError):
    """Raised when a video source cannot produce usable frames."""


class VideoInferenceRunner:
    """Own capture, inference, rendering, persistence, and cleanup."""

    def __init__(
        self,
        config: Any,
        *,
        engine_factory: Callable[[Any], Any] | None = None,
        cv2_module: Any | None = None,
    ) -> None:
        self._config = config
        self._engine_factory = engine_factory
        self._cv2 = cv2_module

    def run(self, options: VideoRunOptions) -> VideoRunReport:
        source, source_kind = self._normalize_source(options.source)
        self._validate_local_source(source, source_kind)

        cv2 = self._get_cv2()
        capture = None
        writer = None
        engine = None
        output_path: Path | None = None
        frames_read = 0
        detection_count = 0
        saved_hit_frames = 0
        stopped_by_user = False

        try:
            capture = self._open_capture(cv2, source, source_kind)
            if capture is None or not capture.isOpened():
                raise VideoSourceError(f"unable to open video source: {source}")

            engine = self._create_engine()
            engine.load(get_inference_model_path(self._config))

            if options.save_video:
                output_path = self._build_output_path(source, source_kind)

            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if frame is None or not hasattr(frame, "shape") or len(frame.shape) < 2:
                    raise VideoSourceError("video source returned an invalid frame")

                frames_read += 1
                result = engine.predict(frame)
                annotated = self._draw_detections(cv2, frame, result)
                detections = list(getattr(result, "detections", []) or [])
                detection_count += len(detections)

                if options.save_video:
                    if writer is None:
                        writer = self._create_writer(
                            cv2,
                            capture,
                            annotated,
                            output_path,
                        )
                    writer.write(annotated)

                if options.save_hit_frames and detections:
                    self._save_hit_frame(cv2, annotated, frames_read)
                    saved_hit_frames += 1

                if options.show:
                    cv2.imshow(options.window_title, annotated)
                    wait_ms = self._positive_int("video.preview_wait_ms")
                    quit_key = self._required_text("video.preview_quit_key")
                    if len(quit_key) != 1:
                        raise ValueError(
                            "video.preview_quit_key must contain exactly one character"
                        )
                    if cv2.waitKey(wait_ms) & 0xFF == ord(quit_key):
                        stopped_by_user = True
                        break

            if frames_read == 0:
                raise VideoSourceError("video source produced no readable frames")

            return VideoRunReport(
                source=str(source),
                source_kind=source_kind,
                frames_read=frames_read,
                detections=detection_count,
                saved_hit_frames=saved_hit_frames,
                output_path=str(output_path) if writer is not None else None,
                stopped_by_user=stopped_by_user,
            )
        finally:
            self._release_resource(writer, "video writer")
            self._release_resource(capture, "video capture")
            self._release_resource(engine, "inference engine")
            if options.show:
                try:
                    cv2.destroyAllWindows()
                except Exception as exc:
                    logger.debug("OpenCV window cleanup failed: %s", exc)

    def _get_cv2(self):
        if self._cv2 is None:
            import cv2

            self._cv2 = cv2
        return self._cv2

    def _create_engine(self):
        if self._engine_factory is not None:
            return self._engine_factory(self._config)
        from yolov8.core.inference.inference_engine import InferenceEngine

        return InferenceEngine(self._config)

    @staticmethod
    def _normalize_source(source: object) -> tuple[str | int, str]:
        text = str(source if source is not None else "").strip()
        if not text:
            raise ValueError("video source must not be empty")
        source_kind = classify_stream_source(text)
        if source_kind == "camera":
            return int(text), source_kind
        return text, source_kind

    @staticmethod
    def _validate_local_source(source: str | int, source_kind: str) -> None:
        if source_kind in {"camera", "rtsp", "network"}:
            return
        path = Path(str(source)).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"video file does not exist: {path}")

    def _open_capture(self, cv2, source: str | int, source_kind: str):
        if source_kind not in {"rtsp", "network"}:
            return cv2.VideoCapture(source)

        params: list[int] = []
        open_timeout = self._positive_int("inference.rtsp_open_timeout_ms")
        read_timeout = self._positive_int("inference.rtsp_read_timeout_ms")
        if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
            params.extend([cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, open_timeout])
        if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
            params.extend([cv2.CAP_PROP_READ_TIMEOUT_MSEC, read_timeout])

        backend = getattr(cv2, "CAP_FFMPEG", None)
        capture_options = (
            self._required_text("inference.rtsp_capture_options")
            if source_kind == "rtsp"
            else ""
        )
        with self._temporary_ffmpeg_options(capture_options):
            try:
                if backend is None:
                    return cv2.VideoCapture(source)
                if params:
                    return cv2.VideoCapture(source, backend, params)
                return cv2.VideoCapture(source, backend)
            except self._capture_constructor_errors(cv2):
                return cv2.VideoCapture(source)

    @staticmethod
    def _capture_constructor_errors(cv2) -> tuple[type[BaseException], ...]:
        cv2_error = getattr(cv2, "error", TypeError)
        return (TypeError, ValueError, cv2_error)

    @staticmethod
    @contextmanager
    def _temporary_ffmpeg_options(options: str) -> Iterator[None]:
        if not options:
            yield
            return
        with _CAPTURE_ENV_LOCK:
            previous = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = options
            try:
                yield
            finally:
                if previous is None:
                    os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
                else:
                    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = previous

    def _draw_detections(self, cv2, frame, result):
        detections = list(getattr(result, "detections", []) or [])
        if not detections:
            return frame

        color_values = self._config.get("video.annotation_color_bgr")
        if not isinstance(color_values, (list, tuple)) or len(color_values) != 3:
            raise ValueError("video.annotation_color_bgr must contain three values")
        color = tuple(int(value) for value in color_values)
        if any(value < 0 or value > 255 for value in color):
            raise ValueError("video.annotation_color_bgr values must be within 0..255")
        box_thickness = self._positive_int("video.annotation_box_thickness")
        text_thickness = self._positive_int("video.annotation_text_thickness")
        font_scale = self._positive_float("video.annotation_font_scale")

        for detection in detections:
            x1, y1, x2, y2 = (
                int(getattr(detection, "x1")),
                int(getattr(detection, "y1")),
                int(getattr(detection, "x2")),
                int(getattr(detection, "y2")),
            )
            confidence = float(getattr(detection, "confidence"))
            class_name = str(getattr(detection, "class_name"))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, box_thickness)
            cv2.putText(
                frame,
                f"{class_name} {confidence:.2f}",
                (x1, max(y1 - box_thickness * 5, 0)),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                color,
                text_thickness,
            )
        return frame

    def _create_writer(self, cv2, capture, frame, output_path: Path | None):
        if output_path is None:
            raise RuntimeError("video output path was not initialized")
        codec = self._required_text("video.codec")
        if len(codec) != 4:
            raise ValueError("video.codec must contain exactly four characters")
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if not math.isfinite(fps) or fps <= 0:
            fps = self._positive_float("video.fps")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        height, width = int(frame.shape[0]), int(frame.shape[1])
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*codec),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            self._release_resource(writer, "video writer")
            raise RuntimeError(f"unable to create output video: {output_path}")
        return writer

    def _build_output_path(self, source: str | int, source_kind: str) -> Path:
        output_dir = Path(self._required_text("video.output_dir")).expanduser()
        suffix = self._required_text("video.output_suffix")
        extension = self._normalized_extension(
            self._required_text("video.output_extension")
        )
        timestamp = datetime.now().strftime(
            self._required_text("video.output_timestamp_format")
        )
        stem = self._source_stem(source, source_kind)
        return output_dir / f"{stem}{suffix}_{timestamp}{extension}"

    def _source_stem(self, source: str | int, source_kind: str) -> str:
        if source_kind == "camera":
            stem = self._required_text("video.camera_output_stem")
        elif source_kind in {"rtsp", "network"}:
            stem = self._required_text("video.stream_output_stem")
        else:
            stem = Path(str(source)).stem
        sanitized = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("._")
        if not sanitized:
            raise ValueError("video output stem resolved to an empty value")
        return sanitized

    def _save_hit_frame(self, cv2, frame, frame_index: int) -> Path:
        output_dir = Path(self._required_text("video.output_dir")).expanduser()
        target_dir = output_dir / self._required_text("video.hit_frames_dirname")
        target_dir.mkdir(parents=True, exist_ok=True)
        prefix = self._required_text("video.hit_frame_prefix")
        extension = self._normalized_extension(
            self._required_text("video.hit_frame_extension")
        )
        timestamp = datetime.now().strftime(
            self._required_text("video.screenshot_timestamp_format")
        )
        target = target_dir / f"{prefix}_{frame_index}_{timestamp}{extension}"
        if not cv2.imwrite(str(target), frame):
            raise OSError(f"unable to save detected frame: {target}")
        return target

    def _required_text(self, key: str) -> str:
        value = self._config.get(key, None)
        text = str(value if value is not None else "").strip()
        if not text:
            raise ValueError(f"missing required configuration: {key}")
        return text

    def _positive_int(self, key: str) -> int:
        value = int(self._config.get(key, 0))
        if value <= 0:
            raise ValueError(f"{key} must be positive")
        return value

    def _positive_float(self, key: str) -> float:
        value = float(self._config.get(key, 0.0))
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be a finite positive number")
        return value

    @staticmethod
    def _normalized_extension(extension: str) -> str:
        return extension if extension.startswith(".") else f".{extension}"

    @staticmethod
    def _release_resource(resource: Any, label: str) -> None:
        if resource is None:
            return
        release = getattr(resource, "release", None)
        if not callable(release):
            return
        try:
            release()
        except Exception as exc:
            logger.warning("Failed to release %s: %s", label, exc)


__all__ = [
    "VideoInferenceRunner",
    "VideoRunOptions",
    "VideoRunReport",
    "VideoSourceError",
]
