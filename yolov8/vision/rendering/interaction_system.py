"""Validated, thread-safe object picking, labels, and measurement tools."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from yolov8.vision.rendering.interaction_config import (
    InteractionSettings,
)
from yolov8.vision.rendering.interaction_geometry import (
    matrix4,
    positive_radius,
    ray_plane_intersection,
    ray_sphere_intersection,
    vector3,
    viewport4,
)


@dataclass(slots=True)
class SelectableObject:
    object_id: str
    position: np.ndarray
    size: float
    label: str
    metadata: dict[str, Any] = field(default_factory=dict)
    selected: bool = False

    def __post_init__(self) -> None:
        self.object_id = _name(self.object_id, "object_id")
        self.position = vector3(self.position, "position")
        self.size = positive_radius(self.size)
        if not isinstance(self.label, str):
            raise TypeError("label must be a string")
        if self.metadata is None:
            self.metadata = {}
        elif not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        if not isinstance(self.selected, bool):
            raise TypeError("selected must be a boolean")
        self.metadata = dict(self.metadata)


class ObjectPicker:
    def __init__(
        self,
        settings: Optional[InteractionSettings] = None,
        *,
        cfg: Any = None,
    ) -> None:
        self.settings = (
            settings if settings is not None else InteractionSettings.from_config(cfg)
        )
        self._lock = threading.RLock()
        self.objects: dict[str, SelectableObject] = {}
        self.selected_objects: list[str] = []

    def add_object(self, obj: SelectableObject) -> None:
        if not isinstance(obj, SelectableObject):
            raise TypeError("obj must be a SelectableObject")
        with self._lock:
            existing = self.objects.get(obj.object_id)
            if existing is not None and existing.selected:
                obj.selected = True
            self.objects[obj.object_id] = obj
            self._track_selected_locked(obj)

    def remove_object(self, object_id: str) -> bool:
        normalized = _name(object_id, "object_id")
        with self._lock:
            removed = self.objects.pop(normalized, None)
            if normalized in self.selected_objects:
                self.selected_objects.remove(normalized)
            return removed is not None

    def pick_object(
        self,
        ray_origin: np.ndarray,
        ray_direction: np.ndarray,
    ) -> Optional[str]:
        with self._lock:
            objects = tuple(self.objects.items())
        nearest_distance = float("inf")
        picked_id: Optional[str] = None
        for object_id, obj in objects:
            distance = ray_sphere_intersection(
                ray_origin,
                ray_direction,
                obj.position,
                obj.size,
                epsilon=self.settings.ray_epsilon,
            )
            if distance is not None and distance < nearest_distance:
                nearest_distance = distance
                picked_id = object_id
        return picked_id

    def _ray_sphere_intersection(
        self,
        ray_origin: np.ndarray,
        ray_direction: np.ndarray,
        sphere_center: np.ndarray,
        sphere_radius: float,
    ) -> Optional[float]:
        return ray_sphere_intersection(
            ray_origin,
            ray_direction,
            sphere_center,
            sphere_radius,
            epsilon=self.settings.ray_epsilon,
        )

    def select_object(self, object_id: str, multi_select: bool = False) -> bool:
        normalized = _name(object_id, "object_id")
        if not isinstance(multi_select, bool):
            raise TypeError("multi_select must be a boolean")
        with self._lock:
            obj = self.objects.get(normalized)
            if obj is None:
                return False
            if not multi_select:
                for selected_id in self.selected_objects:
                    selected = self.objects.get(selected_id)
                    if selected is not None:
                        selected.selected = False
                self.selected_objects.clear()
            obj.selected = True
            if normalized not in self.selected_objects:
                self.selected_objects.append(normalized)
            return True

    def deselect_object(self, object_id: str) -> bool:
        normalized = _name(object_id, "object_id")
        with self._lock:
            obj = self.objects.get(normalized)
            if obj is not None:
                obj.selected = False
            if normalized in self.selected_objects:
                self.selected_objects.remove(normalized)
                return True
            return False

    def clear_selection(self) -> None:
        with self._lock:
            for selected_id in self.selected_objects:
                obj = self.objects.get(selected_id)
                if obj is not None:
                    obj.selected = False
            self.selected_objects.clear()

    def get_selected_objects(self) -> list[SelectableObject]:
        with self._lock:
            objects = self.objects.copy()
            selected_ids = tuple(self.selected_objects)
        return [
            objects[object_id]
            for object_id in selected_ids
            if object_id in objects
        ]

    def _track_selected_locked(self, obj: SelectableObject) -> None:
        if not obj.selected or obj.object_id in self.selected_objects:
            return
        self.selected_objects.append(obj.object_id)


class InfoLabel:
    def __init__(
        self,
        object_id: str,
        position: np.ndarray,
        text: str,
        *,
        offset: Optional[np.ndarray] = None,
        visible: bool = True,
        settings: Optional[InteractionSettings] = None,
        cfg: Any = None,
    ) -> None:
        self.object_id = _name(object_id, "object_id")
        self.position = vector3(position, "position")
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not isinstance(visible, bool):
            raise TypeError("visible must be a boolean")
        resolved_settings = (
            settings if settings is not None else InteractionSettings.from_config(cfg)
        )
        self.text = text
        self.visible = visible
        self.offset = vector3(
            np.asarray(resolved_settings.label_offset if offset is None else offset),
            "offset",
        )
        self._clip_epsilon = resolved_settings.ray_epsilon

    def get_screen_position(
        self,
        view_matrix: np.ndarray,
        projection_matrix: np.ndarray,
        viewport: tuple[int, int, int, int],
    ) -> Optional[tuple[int, int]]:
        if not self.visible:
            return None
        view = matrix4(view_matrix, "view_matrix")
        projection = matrix4(projection_matrix, "projection_matrix")
        x_offset, y_offset, width, height = viewport4(viewport)
        position = np.append(self.position + self.offset, 1.0)
        clip_position = projection @ view @ position
        w_value = float(clip_position[3])
        if not np.isfinite(clip_position).all() or w_value <= self._clip_epsilon:
            return None
        normalized = clip_position[:3] / w_value
        if not np.all(np.abs(normalized) <= 1):
            return None
        screen_x = x_offset + (normalized[0] + 1) * width / 2
        screen_y = y_offset + (1 - normalized[1]) * height / 2
        return int(screen_x), int(screen_y)


class MeasurementTool:
    def __init__(
        self,
        settings: Optional[InteractionSettings] = None,
        *,
        cfg: Any = None,
    ) -> None:
        self.settings = (
            settings if settings is not None else InteractionSettings.from_config(cfg)
        )
        self._lock = threading.RLock()
        self.measurements: list[dict[str, Any]] = []
        self.current_measurement: Optional[dict[str, Any]] = None

    def start_measurement(self, point: np.ndarray) -> None:
        start = vector3(point, "point")
        with self._lock:
            self.current_measurement = {
                "start": start,
                "end": None,
                "distance": 0.0,
            }

    def update_measurement(self, point: np.ndarray) -> Optional[float]:
        end = vector3(point, "point")
        with self._lock:
            if self.current_measurement is None:
                return None
            distance = float(
                np.linalg.norm(end - self.current_measurement["start"])
            )
            self.current_measurement["end"] = end
            self.current_measurement["distance"] = distance
            return distance

    def finish_measurement(self) -> Optional[dict[str, Any]]:
        with self._lock:
            current = self.current_measurement
            self.current_measurement = None
            if current is None or current["end"] is None:
                return None
            stored = _measurement_copy(current)
            self.measurements.append(stored)
            overflow = len(self.measurements) - self.settings.max_measurements
            if overflow > 0:
                del self.measurements[:overflow]
            return _measurement_copy(stored)

    def cancel_measurement(self) -> None:
        with self._lock:
            self.current_measurement = None

    def clear_measurements(self) -> None:
        with self._lock:
            self.measurements.clear()
            self.current_measurement = None

    def get_all_measurements(self) -> list[dict[str, Any]]:
        with self._lock:
            result = [_measurement_copy(item) for item in self.measurements]
            if self.current_measurement is not None:
                result.append(_measurement_copy(self.current_measurement))
            return result


class InteractionManager:
    SUPPORTED_MODES = frozenset({"select", "measure", "none"})

    def __init__(self, cfg: Any = None) -> None:
        self.settings = InteractionSettings.from_config(cfg)
        self.picker = ObjectPicker(self.settings)
        self.labels: dict[str, InfoLabel] = {}
        self.measurement_tool = MeasurementTool(self.settings)
        self._lock = threading.RLock()
        self.mode = "select"
        self._closed = False
        self._interaction_count = 0
        self._selection_count = 0
        self._measurement_count = 0
        self._miss_count = 0

    def set_mode(self, mode: str) -> None:
        if not isinstance(mode, str) or mode not in self.SUPPORTED_MODES:
            raise ValueError(f"mode must be one of {sorted(self.SUPPORTED_MODES)}")
        with self._lock:
            self._ensure_open_locked()
            if self.mode == "measure" and mode != "measure":
                self.measurement_tool.cancel_measurement()
            self.mode = mode

    def add_object(self, obj: SelectableObject) -> None:
        self._ensure_open()
        self.picker.add_object(obj)

    def remove_object(self, object_id: str) -> bool:
        self._ensure_open()
        normalized = _name(object_id, "object_id")
        self.remove_label(normalized)
        return self.picker.remove_object(normalized)

    def add_label(self, label: InfoLabel) -> None:
        self._ensure_open()
        if not isinstance(label, InfoLabel):
            raise TypeError("label must be an InfoLabel")
        with self._lock:
            self.labels[label.object_id] = label

    def remove_label(self, object_id: str) -> bool:
        normalized = _name(object_id, "object_id")
        with self._lock:
            self._ensure_open_locked()
            return self.labels.pop(normalized, None) is not None

    def handle_click(
        self,
        ray_origin: np.ndarray,
        ray_direction: np.ndarray,
        multi_select: bool = False,
    ) -> Optional[str]:
        if not isinstance(multi_select, bool):
            raise TypeError("multi_select must be a boolean")
        with self._lock:
            self._ensure_open_locked()
            mode = self.mode
            self._interaction_count += 1
        if mode == "select":
            picked_id = self.picker.pick_object(ray_origin, ray_direction)
            if picked_id is not None:
                self.picker.select_object(picked_id, multi_select)
                with self._lock:
                    self._selection_count += 1
            elif not multi_select:
                self.picker.clear_selection()
                with self._lock:
                    self._miss_count += 1
            return picked_id
        if mode == "measure":
            point = self._ray_ground_intersection(ray_origin, ray_direction)
            if point is None:
                with self._lock:
                    self._miss_count += 1
                return None
            if self.measurement_tool.current_measurement is None:
                self.measurement_tool.start_measurement(point)
            else:
                self.measurement_tool.update_measurement(point)
                completed = self.measurement_tool.finish_measurement()
                if completed is not None:
                    with self._lock:
                        self._measurement_count += 1
            return None
        return None

    def _ray_ground_intersection(
        self,
        ray_origin: np.ndarray,
        ray_direction: np.ndarray,
    ) -> Optional[np.ndarray]:
        return ray_plane_intersection(
            ray_origin,
            ray_direction,
            plane_z=self.settings.ground_plane_z,
            direction_epsilon=self.settings.ray_epsilon,
            parallel_epsilon=self.settings.ground_parallel_epsilon,
        )

    def get_selected_objects(self) -> list[SelectableObject]:
        self._ensure_open()
        return self.picker.get_selected_objects()

    def clear_selection(self) -> None:
        self._ensure_open()
        self.picker.clear_selection()

    def get_statistics(self) -> dict[str, int | str | bool]:
        with self._lock:
            return {
                "interaction_count": self._interaction_count,
                "selection_count": self._selection_count,
                "measurement_count": self._measurement_count,
                "miss_count": self._miss_count,
                "mode": self.mode,
                "closed": self._closed,
            }

    def reset_statistics(self) -> None:
        with self._lock:
            self._ensure_open_locked()
            self._interaction_count = 0
            self._selection_count = 0
            self._measurement_count = 0
            self._miss_count = 0

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self.labels.clear()
        self.picker.clear_selection()
        self.measurement_tool.clear_measurements()

    def __enter__(self) -> "InteractionManager":
        self._ensure_open()
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def _ensure_open(self) -> None:
        with self._lock:
            self._ensure_open_locked()

    def _ensure_open_locked(self) -> None:
        if self._closed:
            raise RuntimeError("InteractionManager is closed")


def _measurement_copy(value: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "start": value["start"].copy(),
        "end": None if value["end"] is None else value["end"].copy(),
        "distance": float(value["distance"]),
    }


def _name(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value.strip()


__all__ = [
    "InfoLabel",
    "InteractionManager",
    "MeasurementTool",
    "ObjectPicker",
    "SelectableObject",
]
