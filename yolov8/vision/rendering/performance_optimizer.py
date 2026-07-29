"""Validated, thread-safe primitives for efficient OpenGL rendering."""

from __future__ import annotations

import threading
from typing import Any, Optional

import numpy as np

from yolov8.vision.rendering.rendering_batches import BatchRenderer, InstancedRenderer
from yolov8.vision.rendering.rendering_buffers import (
    GL_ARRAY_BUFFER,
    GL_STATIC_DRAW,
    OPENGL_AVAILABLE,
    OpenGLBackend,
    VBOManager,
)
from yolov8.vision.rendering.rendering_data import LODLevel, LODSystem, MeshData


OpenGL_available = OPENGL_AVAILABLE


class PerformanceOptimizer:
    """Coordinate rendering resources and maintain explicit draw statistics."""

    def __init__(self, backend: Optional[OpenGLBackend] = None) -> None:
        self.vbo_manager = VBOManager(backend)
        self.instanced_renderer = InstancedRenderer()
        self.lod_system = LODSystem()
        self.batch_renderer = BatchRenderer()
        self._lock = threading.RLock()
        self._closed = False
        self.stats = self._empty_stats()

    def record_draw(
        self,
        vertex_count: int,
        *,
        instance_count: int = 1,
        draw_calls: int = 1,
    ) -> None:
        vertices = _non_negative_integer(vertex_count, "vertex_count")
        instances = _non_negative_integer(instance_count, "instance_count")
        calls = _non_negative_integer(draw_calls, "draw_calls")
        with self._lock:
            self._ensure_open_locked()
            self.stats["draw_calls"] += calls
            self.stats["vertices_rendered"] += vertices * instances
            self.stats["instances_rendered"] += instances

    def record_batch(
        self,
        mesh: MeshData,
        *,
        instance_count: int = 1,
        draw_calls: int = 1,
    ) -> None:
        if not isinstance(mesh, MeshData):
            raise TypeError("mesh must be a MeshData instance")
        self.record_draw(
            len(mesh.vertices),
            instance_count=instance_count,
            draw_calls=draw_calls,
        )

    def reset_stats(self) -> None:
        with self._lock:
            self._ensure_open_locked()
            self.stats = self._empty_stats()

    def get_stats(self) -> dict[str, int | bool]:
        with self._lock:
            snapshot: dict[str, int | bool] = self.stats.copy()
            snapshot["closed"] = self._closed
            return snapshot

    def cleanup(self) -> None:
        errors: list[Exception] = []
        try:
            self.vbo_manager.cleanup()
        except Exception as exc:
            errors.append(exc)
        self.instanced_renderer.clear_instances()
        self.lod_system.clear()
        self.batch_renderer.clear_batch()
        if errors:
            raise RuntimeError("Rendering resource cleanup failed") from errors[0]

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self.cleanup()

    def __enter__(self) -> "PerformanceOptimizer":
        with self._lock:
            self._ensure_open_locked()
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def _ensure_open_locked(self) -> None:
        if self._closed:
            raise RuntimeError("PerformanceOptimizer is closed")

    @staticmethod
    def _empty_stats() -> dict[str, int]:
        return {
            "draw_calls": 0,
            "vertices_rendered": 0,
            "instances_rendered": 0,
        }


def _non_negative_integer(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value,
        (int, np.integer),
    ):
        raise TypeError(f"{name} must be a non-negative integer")
    normalized = int(value)
    if normalized < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return normalized


__all__ = [
    "BatchRenderer",
    "GL_ARRAY_BUFFER",
    "GL_STATIC_DRAW",
    "InstancedRenderer",
    "LODLevel",
    "LODSystem",
    "MeshData",
    "OpenGLBackend",
    "OpenGL_available",
    "PerformanceOptimizer",
    "VBOManager",
]
