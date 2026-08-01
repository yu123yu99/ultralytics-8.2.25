#!/usr/bin/env python3
"""Thread adapter for the multi-camera page."""
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Mapping
from typing import Any, Callable, Sequence

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from yolov8.config.config_utils import GUIConfigManager
from yolov8.gui.core.multi_camera_runtime import MultiCameraRuntime

logger = logging.getLogger(__name__)


class _MultiCamThread(QThread):
    """Run the unified multi-camera runtime outside the GUI thread."""

    frame_ready = Signal(int, QImage)
    stats_updated = Signal(dict)
    started_ready = Signal(dict)
    alert_event = Signal(dict)
    reid_event = Signal(int, int, str, int)
    error_occurred = Signal(str)
    backend_status_changed = Signal(dict)

    def __init__(
        self,
        model_path: str | None,
        camera_sources: Sequence[str] | int,
        conf: float,
        enable_reid: bool = True,
        enable_nvr: bool = True,
        *,
        config: Any = None,
        runtime_factory: Callable[..., Any] = MultiCameraRuntime,
        parent=None,
    ) -> None:
        super().__init__(parent)
        if isinstance(camera_sources, int):
            camera_sources = [str(index) for index in range(camera_sources)]
        self.model_path = model_path
        self.camera_sources = [str(source).strip() for source in camera_sources]
        self.cam_count = len(self.camera_sources)
        self.conf = float(conf)
        self.enable_reid = bool(enable_reid)
        self.enable_nvr = bool(enable_nvr)
        self.config = config or GUIConfigManager()
        self._runtime_factory = runtime_factory
        self._stop_event = threading.Event()
        self._show_frames = True
        self._runtime = None
        self._backend_status: dict[str, Any] = {}

    @property
    def backend_status(self) -> dict[str, Any]:
        return dict(self._backend_status)

    def set_show_frames(self, visible: bool) -> None:
        self._show_frames = bool(visible)

    def stop(self) -> None:
        self._stop_event.set()
        self.requestInterruption()

    def _update_backend_status(self, runtime: Any) -> None:
        getter = getattr(runtime, "get_backend_status", None)
        if not callable(getter):
            return
        try:
            raw_status = getter()
        except Exception as exc:
            logger.debug("Failed to read multi-camera backend status: %s", exc)
            return
        if not isinstance(raw_status, Mapping):
            return
        status = dict(raw_status)
        previous_status = self._backend_status
        self._backend_status = status
        if self._backend_status_transition_key(status) == (
            self._backend_status_transition_key(previous_status)
        ):
            return
        self.backend_status_changed.emit(dict(status))

    @staticmethod
    def _backend_status_transition_key(status: Mapping[str, Any]) -> tuple:
        if not isinstance(status, Mapping):
            return ()
        recovery = status.get("recovery")
        recovery_state = (
            str(recovery.get("state") or "")
            if isinstance(recovery, Mapping)
            else ""
        )
        return (
            str(status.get("backend") or ""),
            str(status.get("device") or ""),
            str(status.get("model_path") or ""),
            str(status.get("admission") or ""),
            str(status.get("acceptance") or ""),
            bool(status.get("degraded", False)),
            bool(status.get("policy_managed", False)),
            recovery_state == "recovered",
        )

    def run(self) -> None:
        if self._stop_event.is_set() or self.isInterruptionRequested():
            return
        runtime = None
        try:
            runtime = self._runtime_factory(
                model_path=self.model_path,
                camera_sources=self.camera_sources,
                confidence=self.conf,
                config=self.config,
                enable_reid=self.enable_reid,
                enable_nvr=self.enable_nvr,
                alert_callback=self.alert_event.emit,
                reid_callback=self.reid_event.emit,
            )
            self._runtime = runtime
            if self._stop_event.is_set() or self.isInterruptionRequested():
                return
            runtime.start()
            self._update_backend_status(runtime)
            self._run_loop(runtime)
        except Exception as exc:
            logger.error("Multi-camera worker failed: %s", exc, exc_info=True)
            self.error_occurred.emit(str(exc))
        finally:
            self._stop_event.set()
            if runtime is not None:
                try:
                    runtime.close()
                except Exception as exc:
                    logger.warning("Failed to close multi-camera runtime: %s", exc)
            self._runtime = None

    def _run_loop(self, runtime: Any) -> None:
        startup_timeout = _resolve_startup_timeout(self.config, runtime)
        idle_wait = float(self.config.get("multi_camera.idle_wait_sec"))
        stats_interval = float(
            self.config.get("multi_camera.stats_interval_sec")
        )
        online_frame_age = float(
            self.config.get("multi_camera.online_frame_age_sec")
        )
        started_at = time.monotonic()
        stats_started_at = started_at
        ready_camera_ids: set[int] = set()
        ready_emitted = False
        processed_frames = 0
        detections = 0

        while not self._stop_event.is_set() and not self.isInterruptionRequested():
            batch = runtime.process_once()
            self._update_backend_status(runtime)
            now = time.monotonic()
            if batch:
                ready_camera_ids.update(batch)
                if not ready_emitted:
                    ready_emitted = True
                    self.started_ready.emit(
                        {
                            "ready_camera_ids": sorted(ready_camera_ids),
                            "configured_camera_count": self.cam_count,
                        }
                    )
                for camera_id, item in batch.items():
                    processed_frames += 1
                    detections += int(item.detection_count)
                    if self._show_frames:
                        self.frame_ready.emit(
                            camera_id,
                            _bgr_to_qimage(item.annotated_frame),
                        )
            elif not ready_emitted and now - started_at >= startup_timeout:
                raise TimeoutError(
                    f"No camera produced a frame within {startup_timeout:.1f} seconds"
                )

            if now - stats_started_at >= stats_interval:
                elapsed = max(now - stats_started_at, 1e-9)
                status = runtime.get_status()
                online = sum(
                    1
                    for item in status
                    if item.get("is_running")
                    and item.get("last_frame_age_sec") is not None
                    and float(item["last_frame_age_sec"]) <= online_frame_age
                )
                reconnecting = sum(
                    1 for item in status if item.get("is_reconnecting")
                )
                self.stats_updated.emit(
                    {
                        "fps": round(processed_frames / elapsed, 1),
                        "detections_per_sec": round(detections / elapsed, 1),
                        "total_dets": detections,
                        "cam_count": self.cam_count,
                        "online_cameras": online,
                        "offline_cameras": max(0, self.cam_count - online),
                        "reconnecting_cameras": reconnecting,
                        "reconnect_count": sum(
                            int(item.get("reconnect_count", 0)) for item in status
                        ),
                        "cross_groups": runtime.get_cross_camera_group_count(),
                        "error_count": runtime.get_detection_error_count(),
                        "nvr_active": self.enable_nvr,
                        "stream_status": status,
                    }
                )
                stats_started_at = now
                processed_frames = 0
                detections = 0

            if not batch:
                self._stop_event.wait(idle_wait)


def _resolve_startup_timeout(config: Any, runtime: Any) -> float:
    configured_timeout = float(config.get("multi_camera.startup_timeout_sec"))
    manager = getattr(runtime, "manager", None)
    manager_timeout = float(
        getattr(manager, "rtsp_startup_timeout_sec", 0.0) or 0.0
    )
    manager_grace = float(
        config.get("multi_camera.startup_manager_grace_sec", 0.0) or 0.0
    )
    return max(configured_timeout, manager_timeout + manager_grace)


def _bgr_to_qimage(frame: np.ndarray) -> QImage:
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("annotated camera frame must be a BGR image")
    rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    height, width, channels = rgb.shape
    return QImage(
        rgb.data,
        width,
        height,
        channels * width,
        QImage.Format.Format_RGB888,
    ).copy()


__all__ = ["_MultiCamThread"]
