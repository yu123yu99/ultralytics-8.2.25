#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Realtime WebSocket inference with bounded payloads and lazy model loading."""

from __future__ import annotations

import asyncio
import base64
import binascii
import logging
import math
import threading
from typing import Any, Callable, Dict, Optional

try:
    from fastapi import WebSocket

    WEBSOCKET_AVAILABLE = True
except ImportError:
    WebSocket = Any  # type: ignore[misc,assignment]
    WEBSOCKET_AVAILABLE = False


ModelLoader = Callable[[str], Any]
ImageProcessor = Callable[[bytes, Any, float, float, int], Dict[str, Any]]
_NO_MODEL = object()


def _config_get(config: Any, key: str, default: Any = None) -> Any:
    try:
        return config.get(key, default=default)
    except TypeError:
        return config.get(key, default)


def _positive_config_int(config: Any, key: str) -> int:
    value = _config_get(config, key)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{key} must be a positive integer")
    return value


def _positive_config_number(config: Any, key: str) -> float:
    value = _config_get(config, key)
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a positive number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be a positive number") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{key} must be a positive number")
    return number


def _unit_interval(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number between 0 and 1")
    try:
        threshold = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number between 0 and 1") from exc
    if not math.isfinite(threshold) or threshold < 0.0 or threshold > 1.0:
        raise ValueError(f"{name} must be a number between 0 and 1")
    return threshold


def _decode_frame_data(frame_data: str, max_bytes: int) -> bytes:
    if not isinstance(frame_data, str) or not frame_data:
        raise ValueError("frame must be a non-empty base64 string")
    payload = frame_data.split(",", 1)[1] if "," in frame_data else frame_data
    max_encoded_bytes = ((max_bytes + 2) // 3) * 4
    if len(payload) > max_encoded_bytes:
        raise ValueError("frame exceeds the configured size limit")
    try:
        frame_bytes = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError, TypeError) as exc:
        raise ValueError("frame must contain valid base64 data") from exc
    if not frame_bytes:
        raise ValueError("frame must not be empty")
    if len(frame_bytes) > max_bytes:
        raise ValueError("frame exceeds the configured size limit")
    return frame_bytes


def _default_model_loader(model_path: str, config: Any) -> Any:
    from yolov8.core.inference.inference_engine import InferenceEngine

    engine = InferenceEngine(config)
    try:
        engine.load(model_path)
    except Exception:
        _release_model(engine)
        raise
    return engine


def _default_image_processor(
    image_bytes: bytes,
    model: Any,
    conf: float,
    iou: float,
    imgsz: int,
) -> Dict[str, Any]:
    import cv2
    import numpy as np

    from yolov8.utils.inference_config import build_inference_params

    frame = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("frame image could not be decoded")

    config = getattr(model, "config", None)
    params = build_inference_params(
        config,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
    )
    result = model.predict(
        image=frame,
        conf=params["conf"],
        iou=params["iou"],
        imgsz=params["imgsz"],
        device=params["device"],
        half=params["half"],
    )
    detections = []
    for detection in getattr(result, "detections", []):
        detections.append(
            {
                "class_id": int(detection.class_id),
                "class_name": detection.class_name,
                "confidence": float(detection.confidence),
                "bbox": [
                    float(detection.x1),
                    float(detection.y1),
                    float(detection.x2),
                    float(detection.y2),
                ],
            }
        )
    return {"success": True, "detections": detections}


def _release_model(model: Any) -> None:
    for method_name in ("close", "cleanup", "release"):
        method = getattr(model, method_name, None)
        if callable(method):
            method()
            return


class RealtimeStreamProcessor:
    """Process frames while keeping model ownership explicit."""

    def __init__(
        self,
        model_path: str,
        logger: Optional[logging.Logger] = None,
        *,
        config: Any = None,
        model_loader: Optional[ModelLoader] = None,
        image_processor: Optional[ImageProcessor] = None,
        release_model_on_close: Optional[bool] = None,
    ) -> None:
        if not WEBSOCKET_AVAILABLE:
            raise ImportError("WebSocket support requires fastapi")
        if not isinstance(model_path, str) or not model_path.strip():
            raise ValueError("model_path must be a non-empty string")
        if config is None:
            from yolov8.utils.common.env_config import get_config_manager

            config = get_config_manager()

        self.logger = logger or logging.getLogger(__name__)
        self.model_path = model_path.strip()
        self.config = config
        self._model_loader = model_loader
        self._image_processor = image_processor or _default_image_processor
        self._release_model_on_close = (
            model_loader is None
            if release_model_on_close is None
            else bool(release_model_on_close)
        )
        self._model: Any = None
        self._model_lock = threading.Lock()
        self._state_condition = threading.Condition(threading.RLock())
        self._closed = False
        self._inflight_frames = 0
        self._release_when_idle = False
        self._cleanup_complete = False
        self.active_connections: Dict[str, WebSocket] = {}
        self._total_frames_processed = 0

    async def connect(
        self,
        websocket: WebSocket,
        client_id: str,
        *,
        accept: bool = True,
    ) -> None:
        with self._state_condition:
            if self._closed:
                raise RuntimeError("stream processor is closed")
        if accept:
            await websocket.accept()
        with self._state_condition:
            if self._closed:
                raise RuntimeError("stream processor is closed")
            if client_id in self.active_connections:
                raise ValueError(f"stream client is already connected: {client_id}")
            self.active_connections[client_id] = websocket
        self.logger.info("stream client connected: %s", client_id)

    async def disconnect(self, client_id: str) -> None:
        with self._state_condition:
            disconnected = self.active_connections.pop(client_id, None) is not None
        if disconnected:
            self.logger.info("stream client disconnected: %s", client_id)

    async def process_frame(
        self,
        client_id: str,
        frame_data: str,
        conf: float = 0.25,
        iou: float = 0.45,
    ) -> Dict[str, Any]:
        try:
            conf = _unit_interval(conf, "conf")
            iou = _unit_interval(iou, "iou")
            max_bytes = _positive_config_int(
                self.config,
                "api.max_stream_frame_bytes",
            )
            imgsz = _positive_config_int(self.config, "api.stream_image_size")
        except ValueError as exc:
            return {"success": False, "error": str(exc)}

        with self._state_condition:
            if self._closed:
                return {"success": False, "error": "stream processor is closed"}
            if client_id not in self.active_connections:
                return {"success": False, "error": "stream client is not connected"}
            self._inflight_frames += 1

        try:
            result = await self._run_frame_in_thread(
                frame_data,
                max_bytes,
                conf,
                iou,
                imgsz,
            )
            success = result.get("success", True)
            detections = result.get("detections", [])
            if not isinstance(success, bool):
                raise TypeError("stream image processor success must be a boolean")
            if not isinstance(detections, (list, tuple)):
                raise TypeError("stream image processor detections must be a sequence")
            with self._state_condition:
                self._total_frames_processed += 1
                frame_count = self._total_frames_processed
            return {
                "success": success,
                "detections": list(detections),
                "frame_count": frame_count,
            }
        except ValueError as exc:
            return {"success": False, "error": str(exc)}
        except Exception:
            self.logger.exception("stream frame processing failed")
            return {"success": False, "error": "stream frame processing failed"}

    async def _run_frame_in_thread(
        self,
        frame_data: str,
        max_bytes: int,
        conf: float,
        iou: float,
        imgsz: int,
    ) -> Dict[str, Any]:
        worker = asyncio.create_task(
            asyncio.to_thread(
                self._process_frame_tracked,
                frame_data,
                max_bytes,
                conf,
                iou,
                imgsz,
            )
        )
        try:
            return await asyncio.shield(worker)
        except asyncio.CancelledError:
            await worker
            raise

    def _process_frame_tracked(
        self,
        frame_data: str,
        max_bytes: int,
        conf: float,
        iou: float,
        imgsz: int,
    ) -> Dict[str, Any]:
        try:
            return self._process_frame_sync(frame_data, max_bytes, conf, iou, imgsz)
        finally:
            model_to_release = self._finish_frame()
            if (
                model_to_release is not _NO_MODEL
                and model_to_release is not None
                and self._release_model_on_close
            ):
                try:
                    _release_model(model_to_release)
                except Exception:
                    self.logger.warning(
                        "deferred stream model cleanup failed",
                        exc_info=True,
                    )

    def _process_frame_sync(
        self,
        frame_data: str,
        max_bytes: int,
        conf: float,
        iou: float,
        imgsz: int,
    ) -> Dict[str, Any]:
        frame_bytes = _decode_frame_data(frame_data, max_bytes)
        model = self._get_model()
        result = self._image_processor(
            frame_bytes,
            model,
            conf,
            iou,
            imgsz,
        )
        if not isinstance(result, dict):
            raise TypeError("stream image processor must return a dictionary")
        return result

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._model_lock:
            if self._model is None:
                if self._model_loader is None:
                    self._model = _default_model_loader(
                        self.model_path,
                        self.config,
                    )
                else:
                    self._model = self._model_loader(self.model_path)
                if self._model is None:
                    raise RuntimeError("stream model loader returned None")
        return self._model

    async def close(self) -> None:
        timeout = _positive_config_number(
            self.config,
            "api.stream_shutdown_timeout_sec",
        )
        with self._state_condition:
            self._closed = True
            self.active_connections.clear()
            if self._cleanup_complete:
                return

        idle = await asyncio.to_thread(self._wait_until_idle, timeout)
        with self._state_condition:
            if idle or self._inflight_frames == 0:
                model = self._detach_model_locked()
            else:
                self._release_when_idle = True
                model = _NO_MODEL

        if model is _NO_MODEL:
            self.logger.warning(
                "stream processor cleanup deferred; %d frame(s) still running",
                self._inflight_count(),
            )
            return
        if model is not None and self._release_model_on_close:
            try:
                await asyncio.to_thread(_release_model, model)
            except Exception:
                self.logger.warning(
                    "stream model cleanup failed",
                    exc_info=True,
                )

    def _wait_until_idle(self, timeout: float) -> bool:
        with self._state_condition:
            return self._state_condition.wait_for(
                lambda: self._inflight_frames == 0,
                timeout=timeout,
            )

    def _finish_frame(self) -> Any:
        with self._state_condition:
            self._inflight_frames = max(0, self._inflight_frames - 1)
            if self._inflight_frames == 0:
                self._state_condition.notify_all()
                if self._closed and self._release_when_idle:
                    return self._detach_model_locked()
        return _NO_MODEL

    def _detach_model_locked(self) -> Any:
        if self._cleanup_complete:
            return _NO_MODEL
        model = self._model
        self._model = None
        self._release_when_idle = False
        self._cleanup_complete = True
        return model

    def _inflight_count(self) -> int:
        with self._state_condition:
            return self._inflight_frames

    async def send_result(self, client_id: str, result: Dict[str, Any]) -> None:
        with self._state_condition:
            websocket = self.active_connections.get(client_id)
        if websocket is None:
            return
        try:
            await websocket.send_json(result)
        except Exception as exc:
            self.logger.error("stream result delivery failed: %s", exc)
            await self.disconnect(client_id)

    def get_statistics(self) -> Dict[str, Any]:
        with self._state_condition:
            return {
                "active_connections": len(self.active_connections),
                "total_frames_processed": self._total_frames_processed,
                "inflight_frames": self._inflight_frames,
                "closed": self._closed,
            }


def create_realtime_stream_processor(
    model_path: str,
    logger: Optional[logging.Logger] = None,
    *,
    config: Any = None,
    model_loader: Optional[ModelLoader] = None,
    image_processor: Optional[ImageProcessor] = None,
    release_model_on_close: Optional[bool] = None,
) -> RealtimeStreamProcessor:
    return RealtimeStreamProcessor(
        model_path=model_path,
        logger=logger,
        config=config,
        model_loader=model_loader,
        image_processor=image_processor,
        release_model_on_close=release_model_on_close,
    )
