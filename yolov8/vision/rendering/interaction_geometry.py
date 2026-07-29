"""Pure geometry and validation helpers for 3D interaction."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Optional

import numpy as np


def vector3(value: Any, name: str) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise TypeError(f"{name} must be a numpy array")
    if value.shape != (3,):
        raise ValueError(f"{name} must have shape (3,)")
    if value.dtype == np.bool_ or not np.issubdtype(value.dtype, np.number):
        raise TypeError(f"{name} must contain numeric values")
    if not np.isfinite(value).all():
        raise ValueError(f"{name} must contain only finite values")
    return value.astype(np.float64, copy=True)


def positive_radius(value: Any) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("sphere_radius must be a positive finite number")
    try:
        radius = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TypeError("sphere_radius must be a positive finite number") from exc
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("sphere_radius must be a positive finite number")
    return radius


def normalized_ray(
    ray_origin: Any,
    ray_direction: Any,
    *,
    epsilon: float,
) -> tuple[np.ndarray, np.ndarray]:
    origin = vector3(ray_origin, "ray_origin")
    direction = vector3(ray_direction, "ray_direction")
    magnitude = float(np.linalg.norm(direction))
    if magnitude <= epsilon:
        raise ValueError("ray_direction magnitude is too small")
    return origin, direction / magnitude


def ray_sphere_intersection(
    ray_origin: Any,
    ray_direction: Any,
    sphere_center: Any,
    sphere_radius: Any,
    *,
    epsilon: float,
) -> Optional[float]:
    origin, direction = normalized_ray(
        ray_origin,
        ray_direction,
        epsilon=epsilon,
    )
    center = vector3(sphere_center, "sphere_center")
    radius = positive_radius(sphere_radius)
    offset = origin - center
    half_b = float(np.dot(offset, direction))
    c = float(np.dot(offset, offset) - radius * radius)
    discriminant = half_b * half_b - c
    if discriminant < -epsilon:
        return None
    root = math.sqrt(max(discriminant, 0.0))
    candidates = (-half_b - root, -half_b + root)
    forward = tuple(distance for distance in candidates if distance >= -epsilon)
    if not forward:
        return None
    return max(0.0, min(forward))


def ray_plane_intersection(
    ray_origin: Any,
    ray_direction: Any,
    *,
    plane_z: float,
    direction_epsilon: float,
    parallel_epsilon: float,
) -> Optional[np.ndarray]:
    origin, direction = normalized_ray(
        ray_origin,
        ray_direction,
        epsilon=direction_epsilon,
    )
    denominator = float(direction[2])
    if abs(denominator) <= parallel_epsilon:
        return None
    distance = (plane_z - origin[2]) / denominator
    if distance < -direction_epsilon:
        return None
    point = origin + direction * max(0.0, distance)
    point[2] = plane_z
    return point


def matrix4(value: Any, name: str) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise TypeError(f"{name} must be a numpy array")
    if value.shape != (4, 4):
        raise ValueError(f"{name} must have shape (4, 4)")
    if value.dtype == np.bool_ or not np.issubdtype(value.dtype, np.number):
        raise TypeError(f"{name} must contain numeric values")
    if not np.isfinite(value).all():
        raise ValueError(f"{name} must contain only finite values")
    return value.astype(np.float64, copy=False)


def viewport4(value: Any) -> tuple[float, float, float, float]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 4:
        raise ValueError("viewport must contain x, y, width, and height")
    normalized: list[float] = []
    for item in value:
        if isinstance(item, bool):
            raise TypeError("viewport values must be finite numbers")
        try:
            number = float(item)
        except (TypeError, ValueError, OverflowError) as exc:
            raise TypeError("viewport values must be finite numbers") from exc
        if not math.isfinite(number):
            raise ValueError("viewport values must be finite")
        normalized.append(number)
    if normalized[2] <= 0 or normalized[3] <= 0:
        raise ValueError("viewport width and height must be positive")
    return tuple(normalized)


__all__ = [
    "matrix4",
    "normalized_ray",
    "positive_radius",
    "ray_plane_intersection",
    "ray_sphere_intersection",
    "vector3",
    "viewport4",
]
