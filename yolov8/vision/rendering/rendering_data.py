"""Validated mesh and level-of-detail data contracts."""

from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np


@dataclass(frozen=True, slots=True)
class MeshData:
    vertices: np.ndarray
    normals: Optional[np.ndarray] = None
    colors: Optional[np.ndarray] = None
    indices: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        vertices = _matrix(self.vertices, "vertices", columns=(3,))
        normals = (
            None
            if self.normals is None
            else _matrix(self.normals, "normals", columns=(3,), rows=len(vertices))
        )
        colors = (
            None
            if self.colors is None
            else _matrix(self.colors, "colors", columns=(3, 4), rows=len(vertices))
        )
        indices = None if self.indices is None else _indices(self.indices, len(vertices))
        object.__setattr__(self, "vertices", vertices)
        object.__setattr__(self, "normals", normals)
        object.__setattr__(self, "colors", colors)
        object.__setattr__(self, "indices", indices)


@dataclass(frozen=True, slots=True)
class LODLevel:
    distance: float
    mesh_data: MeshData
    vertex_count: int

    def __post_init__(self) -> None:
        distance = _non_negative_finite(self.distance, "distance")
        if not isinstance(self.mesh_data, MeshData):
            raise TypeError("mesh_data must be a MeshData instance")
        if isinstance(self.vertex_count, bool) or not isinstance(
            self.vertex_count,
            (int, np.integer),
        ):
            raise TypeError("vertex_count must be a positive integer")
        vertex_count = int(self.vertex_count)
        if vertex_count <= 0:
            raise ValueError("vertex_count must be a positive integer")
        if vertex_count != len(self.mesh_data.vertices):
            raise ValueError("vertex_count must match mesh_data.vertices")
        object.__setattr__(self, "distance", distance)
        object.__setattr__(self, "vertex_count", vertex_count)


class LODSystem:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.lod_objects: dict[str, tuple[LODLevel, ...]] = {}

    def add_lod_object(
        self,
        object_name: str,
        lod_levels: Sequence[LODLevel],
    ) -> None:
        name = _name(object_name, "object_name")
        if isinstance(lod_levels, (str, bytes)) or not isinstance(
            lod_levels,
            Sequence,
        ):
            raise TypeError("lod_levels must be a sequence of LODLevel objects")
        levels = tuple(lod_levels)
        if not levels:
            raise ValueError("lod_levels must not be empty")
        if any(not isinstance(level, LODLevel) for level in levels):
            raise TypeError("lod_levels must contain only LODLevel objects")
        ordered = tuple(sorted(levels, key=lambda level: level.distance))
        distances = tuple(level.distance for level in ordered)
        if len(set(distances)) != len(distances):
            raise ValueError("LOD distances must be unique")
        with self._lock:
            self.lod_objects[name] = ordered

    def get_lod_level(
        self,
        object_name: str,
        distance: float,
    ) -> Optional[LODLevel]:
        name = _name(object_name, "object_name")
        normalized_distance = _non_negative_finite(distance, "distance")
        with self._lock:
            levels = self.lod_objects.get(name)
            if levels is None:
                return None
            for level in levels:
                if normalized_distance <= level.distance:
                    return level
            return levels[-1]

    def calculate_distance(
        self,
        object_pos: np.ndarray,
        camera_pos: np.ndarray,
    ) -> float:
        object_position = _position(object_pos, "object_pos")
        camera_position = _position(camera_pos, "camera_pos")
        if object_position.shape != camera_position.shape:
            raise ValueError("object_pos and camera_pos must have matching shapes")
        return float(np.linalg.norm(object_position - camera_position))

    def clear(self, object_name: Optional[str] = None) -> None:
        with self._lock:
            if object_name is None:
                self.lod_objects.clear()
                return
            self.lod_objects.pop(_name(object_name, "object_name"), None)


def _matrix(
    value: Any,
    name: str,
    *,
    columns: tuple[int, ...],
    rows: Optional[int] = None,
) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise TypeError(f"{name} must be a numpy array")
    if value.ndim != 2 or value.shape[1] not in columns or value.shape[0] == 0:
        expected = " or ".join(str(column) for column in columns)
        raise ValueError(f"{name} must have shape (N, {expected}) with N > 0")
    if rows is not None and value.shape[0] != rows:
        raise ValueError(f"{name} row count must match vertices")
    if value.dtype == np.bool_ or not np.issubdtype(value.dtype, np.number):
        raise TypeError(f"{name} must contain numeric values")
    if not np.isfinite(value).all():
        raise ValueError(f"{name} must contain only finite values")
    result = np.ascontiguousarray(value).copy()
    result.setflags(write=False)
    return result


def _indices(value: Any, vertex_count: int) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise TypeError("indices must be a numpy array")
    if value.size == 0 or value.ndim not in (1, 2):
        raise ValueError("indices must be a non-empty one- or two-dimensional array")
    if value.dtype == np.bool_ or not np.issubdtype(value.dtype, np.integer):
        raise TypeError("indices must contain integers")
    result = np.ascontiguousarray(value.reshape(-1), dtype=np.int64)
    if int(result.min()) < 0 or int(result.max()) >= vertex_count:
        raise ValueError("indices must reference existing vertices")
    result = result.copy()
    result.setflags(write=False)
    return result


def _position(value: Any, name: str) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise TypeError(f"{name} must be a numpy array")
    if value.ndim != 1 or value.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array")
    if value.dtype == np.bool_ or not np.issubdtype(value.dtype, np.number):
        raise TypeError(f"{name} must contain numeric values")
    if not np.isfinite(value).all():
        raise ValueError(f"{name} must contain only finite values")
    return value.astype(np.float64, copy=False)


def _name(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _non_negative_finite(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a finite non-negative number")
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError(f"{name} must be a finite non-negative number") from exc
    if not math.isfinite(normalized) or normalized < 0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return normalized


__all__ = ["LODLevel", "LODSystem", "MeshData"]
