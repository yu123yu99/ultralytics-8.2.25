"""Thread-safe instancing and indexed mesh batch merging."""

from __future__ import annotations

import threading
from typing import Any, Optional

import numpy as np

from yolov8.vision.rendering.rendering_data import MeshData


class InstancedRenderer:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.instance_data: dict[str, list[np.ndarray]] = {}

    def add_instance(self, mesh_name: str, transform: np.ndarray) -> None:
        name = _name(mesh_name, "mesh_name")
        normalized = _transform(transform)
        with self._lock:
            self.instance_data.setdefault(name, []).append(normalized)

    def clear_instances(self, mesh_name: Optional[str] = None) -> None:
        with self._lock:
            if mesh_name is None:
                self.instance_data.clear()
                return
            self.instance_data.pop(_name(mesh_name, "mesh_name"), None)

    def get_instance_count(self, mesh_name: str) -> int:
        name = _name(mesh_name, "mesh_name")
        with self._lock:
            return len(self.instance_data.get(name, ()))

    def get_instance_transforms(self, mesh_name: str) -> np.ndarray:
        name = _name(mesh_name, "mesh_name")
        with self._lock:
            transforms = self.instance_data.get(name)
            if not transforms:
                return np.empty((0, 4, 4), dtype=np.float32)
            return np.stack(transforms).copy()


class BatchRenderer:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.batches: dict[str, list[MeshData]] = {}

    def add_to_batch(self, material_name: str, mesh: MeshData) -> None:
        name = _name(material_name, "material_name")
        if not isinstance(mesh, MeshData):
            raise TypeError("mesh must be a MeshData instance")
        with self._lock:
            self.batches.setdefault(name, []).append(mesh)

    def merge_batch(self, material_name: str) -> Optional[MeshData]:
        name = _name(material_name, "material_name")
        with self._lock:
            meshes = tuple(self.batches.get(name, ()))
        if not meshes:
            return None
        normals = _merge_optional_attribute(meshes, "normals")
        colors = _merge_optional_attribute(meshes, "colors")
        indices = _merge_indices(meshes)
        return MeshData(
            vertices=np.concatenate([mesh.vertices for mesh in meshes], axis=0),
            normals=normals,
            colors=colors,
            indices=indices,
        )

    def clear_batch(self, material_name: Optional[str] = None) -> None:
        with self._lock:
            if material_name is None:
                self.batches.clear()
                return
            self.batches.pop(_name(material_name, "material_name"), None)

    def get_batch_size(self, material_name: str) -> int:
        name = _name(material_name, "material_name")
        with self._lock:
            return len(self.batches.get(name, ()))


def _merge_optional_attribute(
    meshes: tuple[MeshData, ...],
    attribute: str,
) -> Optional[np.ndarray]:
    values = tuple(getattr(mesh, attribute) for mesh in meshes)
    present = tuple(value is not None for value in values)
    if not any(present):
        return None
    if not all(present):
        raise ValueError(f"All meshes in a batch must consistently provide {attribute}")
    return np.concatenate(values, axis=0)


def _merge_indices(meshes: tuple[MeshData, ...]) -> Optional[np.ndarray]:
    present = tuple(mesh.indices is not None for mesh in meshes)
    if not any(present):
        return None
    if not all(present):
        raise ValueError("All meshes in a batch must consistently provide indices")
    merged: list[np.ndarray] = []
    vertex_offset = 0
    for mesh in meshes:
        merged.append(mesh.indices + vertex_offset)
        vertex_offset += len(mesh.vertices)
    return np.concatenate(merged).astype(np.int64, copy=False)


def _transform(value: Any) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise TypeError("transform must be a numpy array")
    if value.shape != (4, 4):
        raise ValueError("transform must have shape (4, 4)")
    if value.dtype == np.bool_ or not np.issubdtype(value.dtype, np.number):
        raise TypeError("transform must contain numeric values")
    if not np.isfinite(value).all():
        raise ValueError("transform must contain only finite values")
    return np.ascontiguousarray(value, dtype=np.float32).copy()


def _name(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


__all__ = ["BatchRenderer", "InstancedRenderer"]
