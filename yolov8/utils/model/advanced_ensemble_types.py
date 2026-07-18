"""Public data contracts for advanced model ensembles."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ModelPrediction:
    """Validated detections produced by one model for one source image."""

    model_id: str
    boxes: np.ndarray
    scores: np.ndarray
    classes: np.ndarray
    confidence: float
    image_shape: tuple[int, int] = (0, 0)


@dataclass
class EnsembleWeights:
    """Global and optional class-specific model weights."""

    model_weights: dict[str, float]
    class_weights: dict[int, dict[str, float]] | None = None
    adaptive: bool = True


__all__ = ["EnsembleWeights", "ModelPrediction"]
