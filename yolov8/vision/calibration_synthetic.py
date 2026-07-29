"""Deterministic synthetic stereo chessboard generation."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from yolov8.vision.calibration_quality_config import SyntheticCalibrationSettings


def _positive_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive finite number")
    try:
        normalized = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a positive finite number") from exc
    if not math.isfinite(normalized) or normalized <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return normalized


def _integer(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    try:
        normalized = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be an integer of at least {minimum}") from exc
    if isinstance(value, float) and value != normalized:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    if normalized < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return normalized


def _size(value: Any, name: str, minimum: int) -> tuple[int, int]:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f"{name} must contain exactly two integers")
    return (
        _integer(value[0], f"{name}[0]", minimum),
        _integer(value[1], f"{name}[1]", minimum),
    )


class SyntheticChessboardGenerator:
    """Generate repeatable stereo chessboards without camera hardware."""

    def __init__(
        self,
        pattern_size: tuple[int, int] | None = None,
        square_size_m: float | None = None,
        image_size: tuple[int, int] | None = None,
        num_images: int | None = None,
        seed: int | None = None,
        *,
        config: Any = None,
        settings: SyntheticCalibrationSettings | None = None,
    ) -> None:
        if config is not None and settings is not None:
            raise ValueError("Provide config or settings, not both")
        self.settings = settings or SyntheticCalibrationSettings.from_config(config)
        self.pattern_size = _size(
            pattern_size
            if pattern_size is not None
            else (self.settings.pattern_cols, self.settings.pattern_rows),
            "pattern_size",
            2,
        )
        self.square_size_m = _positive_float(
            self.settings.square_size_m if square_size_m is None else square_size_m,
            "square_size_m",
        )
        self.image_size = _size(
            image_size
            if image_size is not None
            else (self.settings.image_width, self.settings.image_height),
            "image_size",
            1,
        )
        self.num_images = _integer(
            self.settings.num_images if num_images is None else num_images,
            "num_images",
            1,
        )
        self.seed = _integer(
            self.settings.seed if seed is None else seed,
            "seed",
            0,
        )
        self.rng = np.random.default_rng(self.seed)

        width, height = self.image_size
        focal_length = self.settings.focal_length_px
        self.K_left = np.array(
            [
                [focal_length, 0.0, width / 2],
                [0.0, focal_length, height / 2],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self.K_right = self.K_left.copy()
        self.baseline_m = self.settings.baseline_m
        self.dist_left = np.zeros(5, dtype=np.float64)
        self.dist_right = np.zeros(5, dtype=np.float64)

        cols, rows = self.pattern_size
        border = self.settings.grid_border_squares
        self.grid_cols = cols + border
        self.grid_rows = rows + border
        self._draw_objp = np.zeros(
            (self.grid_cols * self.grid_rows, 3),
            dtype=np.float32,
        )
        for row in range(self.grid_rows):
            for column in range(self.grid_cols):
                self._draw_objp[row * self.grid_cols + column] = (
                    column * self.square_size_m,
                    row * self.square_size_m,
                    0.0,
                )

    def generate_pairs(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Return aligned left/right grayscale image lists."""
        left_images: list[np.ndarray] = []
        right_images: list[np.ndarray] = []
        settings = self.settings

        for _ in range(self.num_images):
            rvec = np.array(
                [
                    self.rng.uniform(
                        -settings.rotation_xy_max_rad,
                        settings.rotation_xy_max_rad,
                    ),
                    self.rng.uniform(
                        -settings.rotation_xy_max_rad,
                        settings.rotation_xy_max_rad,
                    ),
                    self.rng.uniform(
                        -settings.rotation_z_max_rad,
                        settings.rotation_z_max_rad,
                    ),
                ],
                dtype=np.float64,
            )
            translation_x = self.rng.uniform(
                -settings.translation_xy_max_m,
                settings.translation_xy_max_m,
            )
            translation_y = self.rng.uniform(
                -settings.translation_xy_max_m,
                settings.translation_xy_max_m,
            )
            translation_z = self.rng.uniform(
                settings.depth_min_m,
                settings.depth_max_m,
            )

            center_x = (self.grid_cols - 1) * self.square_size_m / 2.0
            center_y = (self.grid_rows - 1) * self.square_size_m / 2.0
            tvec_left = np.array(
                [
                    translation_x - center_x,
                    translation_y - center_y,
                    translation_z,
                ],
                dtype=np.float64,
            )
            tvec_right = tvec_left + np.array(
                [-self.baseline_m, 0.0, 0.0],
                dtype=np.float64,
            )
            left_images.append(
                self._project_board(
                    rvec,
                    tvec_left,
                    self.K_left,
                    self.dist_left,
                )
            )
            right_images.append(
                self._project_board(
                    rvec,
                    tvec_right,
                    self.K_right,
                    self.dist_right,
                )
            )
        return left_images, right_images

    def _project_board(
        self,
        rvec: np.ndarray,
        tvec: np.ndarray,
        camera_matrix: np.ndarray,
        distortion: np.ndarray,
    ) -> np.ndarray:
        scale = self.settings.supersample_scale
        width, height = self.image_size
        canvas = np.full(
            (height * scale, width * scale),
            255,
            dtype=np.uint8,
        )
        scaled_camera_matrix = camera_matrix.copy()
        scaled_camera_matrix[0, :] *= scale
        scaled_camera_matrix[1, :] *= scale
        projected, _ = cv2.projectPoints(
            self._draw_objp,
            rvec,
            tvec,
            scaled_camera_matrix,
            distortion,
        )
        points = projected.reshape(self.grid_rows, self.grid_cols, 2)
        for row in range(self.grid_rows - 1):
            for column in range(self.grid_cols - 1):
                if (row + column) % 2:
                    continue
                polygon = np.array(
                    [
                        points[row, column],
                        points[row, column + 1],
                        points[row + 1, column + 1],
                        points[row + 1, column],
                    ],
                    dtype=np.float32,
                )
                cv2.fillConvexPoly(canvas, polygon.astype(np.int32), 0)
        if scale == 1:
            return canvas
        return cv2.resize(
            canvas,
            (width, height),
            interpolation=cv2.INTER_AREA,
        )


__all__ = ["SyntheticChessboardGenerator"]
