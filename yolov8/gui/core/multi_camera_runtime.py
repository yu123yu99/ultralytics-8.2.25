#!/usr/bin/env python3
"""Runtime adapter used by the PySide6 multi-camera page."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProcessedCameraFrame:
    camera_id: int
    frame: np.ndarray
    annotated_frame: np.ndarray
    detection_count: int


def _default_manager_factory(config):
    from yolov8.core.rtsp_stream_manager import RTSPStreamManager

    return RTSPStreamManager(cfg=config)


def _default_detector_factory(**kwargs):
    from yolov8.core.multi_camera_detector import MultiCameraDetector

    return MultiCameraDetector(**kwargs)


def _default_alert_factory(config):
    from yolov8.core.alert_rule_engine import AlertRuleEngine

    return AlertRuleEngine(cfg=config)


def _default_reid_factory(config):
    from yolov8.core.reid_tracker import CrossCameraReID

    return CrossCameraReID(cfg=config)


def _default_tracker_factory(**kwargs):
    from yolov8.utils.simple_tracker import SimpleTracker

    return SimpleTracker(**kwargs)


def _default_nvr_factory(**kwargs):
    from yolov8.core.nvr_clipper import NVRClipper

    return NVRClipper(**kwargs)


class MultiCameraRuntime:
    """Owns the non-Qt resources behind one multi-camera page run."""

    def __init__(
        self,
        *,
        model_path: str | None,
        camera_sources: Sequence[str],
        confidence: float,
        config: Any,
        enable_reid: bool = True,
        enable_nvr: bool = True,
        alert_callback: Optional[Callable[[dict], None]] = None,
        reid_callback: Optional[Callable[[int, int, str, int], None]] = None,
        manager_factory: Callable[[Any], Any] = _default_manager_factory,
        detector_factory: Callable[..., Any] = _default_detector_factory,
        alert_factory: Callable[[Any], Any] = _default_alert_factory,
        reid_factory: Callable[[Any], Any] = _default_reid_factory,
        tracker_factory: Callable[..., Any] = _default_tracker_factory,
        nvr_factory: Callable[..., Any] = _default_nvr_factory,
    ) -> None:
        sources = [str(source).strip() for source in camera_sources]
        if not sources or any(not source for source in sources):
            raise ValueError("camera_sources must contain at least one non-empty source")
        if len(set(sources)) != len(sources):
            raise ValueError("camera_sources must not contain duplicates")

        self.model_path = model_path
        self.camera_sources = sources
        self.confidence = float(confidence)
        self.config = config
        self.enable_reid = bool(enable_reid)
        self.enable_nvr = bool(enable_nvr)
        self._alert_callback = alert_callback
        self._reid_callback = reid_callback
        self._manager_factory = manager_factory
        self._detector_factory = detector_factory
        self._alert_factory = alert_factory
        self._reid_factory = reid_factory
        self._tracker_factory = tracker_factory
        self._nvr_factory = nvr_factory

        self.manager = None
        self.detector = None
        self.alert_engine = None
        self.reid_engine = None
        self.trackers: dict[int, Any] = {}
        self.nvr_clippers: dict[int, Any] = {}
        self._engine_manages_evidence = False
        self._started = False
        self._closed = False

    def start(self) -> None:
        if self._started:
            return
        if self._closed:
            raise RuntimeError("multi-camera runtime cannot be restarted after close")

        try:
            self.manager = self._manager_factory(self.config)
            self.alert_engine = self._alert_factory(self.config)
            self.alert_engine.load_rules()
            if self.enable_reid:
                self.reid_engine = self._reid_factory(self.config)
                if self._reid_callback is not None:
                    self.reid_engine.register_callback(self._reid_callback)

            tracker_options = {
                "iou_threshold": float(
                    self.config.get("tracking.simple_tracker.iou_threshold")
                ),
                "max_age": int(self.config.get("tracking.simple_tracker.max_age")),
                "frame_rate": float(
                    self.config.get("tracking.simple_tracker.frame_rate")
                ),
            }
            self.trackers = {
                camera_id: self._tracker_factory(**tracker_options)
                for camera_id in range(len(self.camera_sources))
            }
            if self.enable_nvr:
                self._start_nvr_clippers()
            configure_evidence = getattr(
                self.alert_engine,
                "configure_evidence",
                None,
            )
            if callable(configure_evidence):
                configure_evidence(
                    nvr_enabled=self.enable_nvr,
                    clipper_resolver=lambda camera_id: self.nvr_clippers.get(camera_id),
                )
                self._engine_manages_evidence = True

            self.detector = self._detector_factory(
                model_path=self.model_path,
                camera_sources=self.camera_sources,
                conf_threshold=self.confidence,
                iou_threshold=float(
                    self.config.get("multi_camera.iou_threshold")
                ),
                frame_skip=int(self.config.get("multi_camera.frame_skip")),
                sync_mode=False,
                rtsp_manager=self.manager,
                config_manager=self.config,
            )
            self.detector.start()
            self._started = True
        except Exception:
            self.close()
            raise

    def _start_nvr_clippers(self) -> None:
        clips_root = Path(str(self.config.get("nvr.clip_dir")))
        options = {
            "pre_sec": float(self.config.get("nvr.pre_sec")),
            "post_sec": float(self.config.get("nvr.post_sec")),
            "fps": int(self.config.get("nvr.fps")),
            "max_buffer_frames": int(self.config.get("nvr.max_buffer_frames")),
            "worker_join_timeout_sec": float(
                self.config.get("nvr.worker_join_timeout_sec")
            ),
            "sample_interval_sec": float(
                self.config.get("nvr.sample_interval_sec")
            ),
            "task_queue_maxsize": int(
                self.config.get("nvr.task_queue_maxsize")
            ),
            "task_submit_timeout_sec": float(
                self.config.get("nvr.task_submit_timeout_sec")
            ),
            "staging_dirname": str(
                self.config.get("nvr.staging_dirname")
            ),
            "staging_max_age_sec": float(
                self.config.get("nvr.staging_max_age_sec")
            ),
            "concurrent_clip_tasks": int(
                self.config.get("nvr.concurrent_clip_tasks")
            ),
        }
        for camera_id in range(len(self.camera_sources)):
            clipper = self._nvr_factory(
                clips_dir=str(clips_root / f"camera_{camera_id}"),
                **options,
            )
            clipper.start()
            self.nvr_clippers[camera_id] = clipper

    def process_once(self) -> dict[int, ProcessedCameraFrame]:
        if not self._started or self.detector is None:
            raise RuntimeError("multi-camera runtime has not been started")

        raw_results = self.detector.detect_all()
        processed: dict[int, ProcessedCameraFrame] = {}
        for camera_id, data in raw_results.items():
            try:
                item = self._process_camera_result(int(camera_id), data)
            except Exception as exc:
                logger.warning(
                    "Failed to process camera %s result: %s",
                    camera_id,
                    exc,
                    exc_info=True,
                )
                continue
            if item is not None:
                processed[item.camera_id] = item
        return processed

    def _process_camera_result(
        self,
        camera_id: int,
        data: Mapping[str, Any],
    ) -> Optional[ProcessedCameraFrame]:
        frame = data.get("frame")
        result = data.get("result")
        if frame is None or result is None:
            return None

        detections = _extract_detections(result)
        tracker = self.trackers[camera_id]
        tracked = tracker.update([dict(item["tracking"]) for item in detections])
        if len(tracked) != len(detections):
            raise RuntimeError(
                f"tracker returned {len(tracked)} results for {len(detections)} detections"
            )

        clipper = self.nvr_clippers.get(camera_id)
        if clipper is not None:
            clipper.push_frame(frame)

        alerts = []
        for detection, tracked_detection in zip(detections, tracked, strict=True):
            detection["alert"]["track_id"] = tracked_detection["track_id"]
            if self.reid_engine is not None:
                try:
                    self.reid_engine.update(
                        cam_id=camera_id,
                        local_track_id=int(tracked_detection["track_id"]),
                        class_name=str(tracked_detection["label"]),
                        bbox=tuple(int(value) for value in tracked_detection["bbox"]),
                        frame=frame,
                    )
                except Exception as exc:
                    logger.debug("ReID update failed for camera %s: %s", camera_id, exc)
            alerts.append(detection["alert"])

        events = self.alert_engine.evaluate(alerts, cam_id=camera_id)
        for event in events:
            payload = {
                "rule_id": event.rule_id,
                "rule_name": event.rule_name,
                "cam_id": event.cam_id,
                "timestamp": event.triggered_at,
                "matched_classes": event.matched_classes,
            }
            if self._alert_callback is not None:
                self._alert_callback(payload)
            if clipper is not None and not self._engine_manages_evidence:
                clipper.trigger_clip(
                    alert_db_id=None,
                    rule_id=event.rule_id,
                    rule_name=event.rule_name,
                    triggered_at=event.triggered_at,
                )

        annotated = result.plot()
        if self.reid_engine is not None:
            group_count = len(self.reid_engine.get_cross_camera_groups())
            if group_count:
                cv2.putText(
                    annotated,
                    f"Cross-camera groups: {group_count}",
                    (8, max(16, annotated.shape[0] - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 180),
                    1,
                    cv2.LINE_AA,
                )
        return ProcessedCameraFrame(
            camera_id=camera_id,
            frame=frame,
            annotated_frame=annotated,
            detection_count=len(detections),
        )

    def get_status(self) -> list[dict]:
        if self.manager is None:
            return []
        return list(self.manager.get_status())

    def get_cross_camera_group_count(self) -> int:
        if self.reid_engine is None:
            return 0
        return len(self.reid_engine.get_cross_camera_groups())

    def get_detection_error_count(self) -> int:
        if self.detector is None:
            return 0
        stats = getattr(self.detector, "stats", {})
        return int(stats.get("error_count", 0))

    def get_backend_status(self) -> dict[str, Any]:
        """Return the shared inference backend state for all camera channels."""

        if self.detector is None:
            return {}
        status = getattr(self.detector, "backend_status", {})
        if callable(status):
            status = status()
        return dict(status) if isinstance(status, Mapping) else {}

    def reload_backend_policy(self) -> dict[str, Any]:
        """Re-evaluate the shared backend policy through the detector."""

        if self.detector is None:
            raise RuntimeError("multi-camera runtime has not been started")
        reload_policy = getattr(self.detector, "reload_backend_policy", None)
        if not callable(reload_policy):
            raise RuntimeError(
                "multi-camera detector does not support backend policy reload"
            )
        status = reload_policy()
        return dict(status) if isinstance(status, Mapping) else self.get_backend_status()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._started = False

        if self.detector is not None:
            try:
                self.detector.close()
            except Exception as exc:
                logger.warning("Failed to close multi-camera detector: %s", exc)
            self.detector = None
        if self.manager is not None:
            try:
                self.manager.stop_all()
            except Exception as exc:
                logger.warning("Failed to stop RTSP manager: %s", exc)
            self.manager = None
        for clipper in self.nvr_clippers.values():
            try:
                clipper.stop()
            except Exception as exc:
                logger.warning("Failed to stop NVR clipper: %s", exc)
        self.nvr_clippers.clear()
        self._engine_manages_evidence = False
        self.trackers.clear()
        self.reid_engine = None
        self.alert_engine = None


def _extract_detections(result: Any) -> list[dict[str, dict]]:
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []
    names = getattr(result, "names", {}) or {}
    detections = []
    for box in boxes:
        class_id = int(_first_scalar(box.cls))
        confidence = float(_first_scalar(box.conf))
        class_name = _class_name(names, class_id)
        xyxy = _coordinates(box.xyxy)
        xyxyn = _coordinates(box.xyxyn)
        detections.append(
            {
                "tracking": {
                    "bbox": xyxy,
                    "confidence": confidence,
                    "class_id": class_id,
                    "label": class_name,
                },
                "alert": {
                    "class_name": class_name,
                    "conf": confidence,
                    "bbox": xyxyn,
                },
            }
        )
    return detections


def _first_scalar(value: Any) -> Any:
    try:
        value = value[0]
    except (IndexError, TypeError):
        pass
    if hasattr(value, "item"):
        value = value.item()
    return value


def _coordinates(value: Any) -> tuple[float, float, float, float]:
    try:
        value = value[0]
    except (IndexError, TypeError):
        pass
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    coordinates = tuple(float(item) for item in value)
    if len(coordinates) != 4:
        raise ValueError("detection bounding box must contain four coordinates")
    return coordinates


def _class_name(names: Any, class_id: int) -> str:
    if isinstance(names, Mapping):
        return str(names.get(class_id, f"class_{class_id}"))
    try:
        return str(names[class_id])
    except (IndexError, KeyError, TypeError):
        return f"class_{class_id}"


__all__ = ["MultiCameraRuntime", "ProcessedCameraFrame"]
