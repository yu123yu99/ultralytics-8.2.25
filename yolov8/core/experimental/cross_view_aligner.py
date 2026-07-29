"""Cross-camera target projection and decision consistency checks."""

from __future__ import annotations

import itertools
import math
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from typing import Any

import numpy as np

from yolov8.core.experimental.coordination_config import load_coordination_settings
from yolov8.core.experimental.coordination_types import CrossViewConflict
from yolov8.utils.common.event_bus import event_bus


class CrossViewAligner:
    """Maintain per-camera observations and report contradictory decisions."""

    def __init__(
        self,
        *,
        cfg: Any = None,
        bus: Any = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._settings = load_coordination_settings(cfg).cross_view
        self._bus = bus if bus is not None else event_bus
        self._clock = clock if clock is not None else time.monotonic
        self._lock = threading.RLock()
        self.camera_nodes: dict[str, dict[str, Any]] = {}
        self.global_target_map: dict[str, dict[str, Any]] = {}
        self.conflict_history: list[dict[str, Any]] = []
        self._active_conflicts: set[tuple[Any, ...]] = set()

    def register_view(self, cam_id: str, homography: np.ndarray) -> None:
        """Register a finite, invertible 3x3 image-to-global homography."""
        if not isinstance(cam_id, str) or not cam_id.strip():
            raise ValueError("cam_id must be a non-empty string")
        matrix = np.asarray(homography, dtype=np.float64)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            raise ValueError("homography must be a finite 3x3 matrix")
        if math.isclose(float(np.linalg.det(matrix)), 0.0, abs_tol=np.finfo(np.float64).eps):
            raise ValueError("homography must be invertible")
        with self._lock:
            self.camera_nodes[cam_id.strip()] = {
                "H": matrix.copy(),
                "last_sync": None,
            }

    @staticmethod
    def _target_id(detection: Mapping[str, Any]) -> str | None:
        value = detection.get("track_id", detection.get("target_id"))
        if value is None:
            return None
        target_id = str(value).strip()
        return target_id or None

    @staticmethod
    def _project_detection(detection: Mapping[str, Any], homography: np.ndarray) -> tuple[float, float] | None:
        bbox = detection.get("bbox", detection.get("xyxy"))
        if bbox is None:
            return None
        if isinstance(bbox, (str, bytes)) or not isinstance(bbox, Sequence) or len(bbox) != 4:
            raise ValueError("detection bbox must contain four numeric xyxy values")
        try:
            x1, y1, x2, y2 = (float(value) for value in bbox)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("detection bbox must contain four numeric xyxy values") from exc
        if not all(math.isfinite(value) for value in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
            raise ValueError("detection bbox must have finite positive area")
        point = homography @ np.asarray([(x1 + x2) / 2, (y1 + y2) / 2, 1.0])
        if math.isclose(float(point[2]), 0.0, abs_tol=np.finfo(np.float64).eps):
            raise ValueError("homography projects the detection to infinity")
        return float(point[0] / point[2]), float(point[1] / point[2])

    def _prune_stale_locked(self, now: float) -> None:
        cutoff = now - self._settings.target_ttl_seconds
        stale_targets: list[str] = []
        for target_id, record in self.global_target_map.items():
            observations = record["observations"]
            stale_cameras = [
                camera_id
                for camera_id, observation in observations.items()
                if float(observation["timestamp"]) < cutoff
            ]
            for camera_id in stale_cameras:
                del observations[camera_id]
            if not observations:
                stale_targets.append(target_id)
        for target_id in stale_targets:
            del self.global_target_map[target_id]
        self._active_conflicts = {
            fingerprint
            for fingerprint in self._active_conflicts
            if fingerprint[0] in self.global_target_map
            and all(
                camera_id in self.global_target_map[fingerprint[0]]["observations"]
                for camera_id in fingerprint[1]
            )
        }

    def sync_targets(
        self,
        cam_id: str,
        detections: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        """Project tracked detections and return newly observed conflicts."""
        if not isinstance(cam_id, str) or not cam_id.strip():
            raise ValueError("cam_id must be a non-empty string")
        normalized_cam_id = cam_id.strip()
        if isinstance(detections, (str, bytes)) or not isinstance(detections, Sequence):
            raise TypeError("detections must be a sequence of mappings")
        now = self._clock()
        with self._lock:
            camera = self.camera_nodes.get(normalized_cam_id)
            if camera is None:
                raise KeyError(f"camera view is not registered: {normalized_cam_id}")
            self._prune_stale_locked(now)
            for detection in detections:
                if not isinstance(detection, Mapping):
                    raise TypeError("every detection must be a mapping")
                target_id = self._target_id(detection)
                if target_id is None:
                    continue
                snapshot = deepcopy(dict(detection))
                observation = {
                    "camera_id": normalized_cam_id,
                    "detection": snapshot,
                    "global_position": self._project_detection(snapshot, camera["H"]),
                    "timestamp": now,
                }
                target_record = self.global_target_map.setdefault(
                    target_id,
                    {"observations": {}},
                )
                target_record["observations"][normalized_cam_id] = observation
                target_record.update(
                    {
                        "last_cam": normalized_cam_id,
                        "det": snapshot,
                        "ts": now,
                    }
                )
            camera["last_sync"] = now
        return self._check_logic_conflicts()

    @staticmethod
    def _conflict_fingerprint(conflict: CrossViewConflict) -> tuple[Any, ...]:
        return (
            conflict.target_id,
            conflict.camera_ids,
            conflict.field,
            tuple(repr(value) for value in conflict.values),
        )

    def _check_logic_conflicts(self) -> list[dict[str, Any]]:
        """Publish each newly active cross-camera decision contradiction once."""
        now = self._clock()
        all_conflicts: list[CrossViewConflict] = []
        with self._lock:
            self._prune_stale_locked(now)
            for target_id, target in self.global_target_map.items():
                observations = target["observations"]
                for camera_a, camera_b in itertools.combinations(sorted(observations), 2):
                    observation_a = observations[camera_a]
                    observation_b = observations[camera_b]
                    if (
                        abs(float(observation_a["timestamp"]) - float(observation_b["timestamp"]))
                        > self._settings.conflict_window_seconds
                    ):
                        continue
                    detection_a = observation_a["detection"]
                    detection_b = observation_b["detection"]
                    for field in self._settings.decision_fields:
                        value_a = detection_a.get(field)
                        value_b = detection_b.get(field)
                        if value_a is None or value_b is None or value_a == value_b:
                            continue
                        all_conflicts.append(
                            CrossViewConflict(
                                target_id=target_id,
                                camera_ids=(camera_a, camera_b),
                                field=field,
                                values=(deepcopy(value_a), deepcopy(value_b)),
                                detected_at=now,
                            )
                        )

            active = {self._conflict_fingerprint(conflict) for conflict in all_conflicts}
            new_conflicts = [
                conflict
                for conflict in all_conflicts
                if self._conflict_fingerprint(conflict) not in self._active_conflicts
            ]
            self._active_conflicts = active
            snapshots = [conflict.snapshot() for conflict in new_conflicts]
            self.conflict_history.extend(deepcopy(snapshots))
            overflow = len(self.conflict_history) - self._settings.max_conflict_history
            if overflow > 0:
                del self.conflict_history[:overflow]

        for conflict in snapshots:
            self._bus.publish(
                "CROSS_VIEW_CONFLICT",
                deepcopy(conflict),
                sender="CrossViewAligner",
            )
        return snapshots

    def get_global_scene_state(self) -> dict[str, Any]:
        with self._lock:
            self._prune_stale_locked(self._clock())
            target_count = len(self.global_target_map)
            continuous_targets = sum(
                len(target["observations"]) > 1
                for target in self.global_target_map.values()
            )
            continuity = continuous_targets / target_count if target_count else 0.0
            return {
                "active_cameras": len(self.camera_nodes),
                "global_targets_count": target_count,
                "cross_view_continuity": continuity,
                "active_conflicts": len(self._active_conflicts),
            }


cross_view_aligner = CrossViewAligner()


__all__ = ["CrossViewAligner", "cross_view_aligner"]
