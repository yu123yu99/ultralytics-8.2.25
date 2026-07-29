"""GUI-facing adapter for the validated advanced ensemble runtime."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, Callable

import numpy as np

from yolov8.utils.model.advanced_ensemble import AdvancedEnsemble, EnsembleWeights
from yolov8.utils.model.advanced_ensemble_fusion import class_aware_nms
from yolov8.utils.config import get_config_manager
from yolov8.utils.inference_config import build_inference_params


logger = logging.getLogger(__name__)


def simple_box_fusion(
    boxes1: Sequence[Sequence[float]],
    boxes2: Sequence[Sequence[float]],
    iou_threshold: float | None = None,
) -> list[list[float]]:
    """Legacy class-aware NMS adapter for ``[xyxy, score, class, ...]`` rows."""
    rows = [list(row) for row in (*boxes1, *boxes2)]
    if not rows:
        return []
    if any(len(row) < 6 for row in rows):
        raise ValueError("Detection rows must contain xyxy, score, and class")

    boxes = np.asarray([row[:4] for row in rows], dtype=np.float32)
    scores = np.asarray([row[4] for row in rows], dtype=np.float32)
    classes = np.asarray([row[5] for row in rows])
    resolved_iou = (
        float(build_inference_params(get_config_manager())["iou"])
        if iou_threshold is None
        else iou_threshold
    )
    kept_boxes, kept_scores, kept_classes = class_aware_nms(
        boxes,
        scores,
        classes,
        iou_threshold=resolved_iou,
        max_detections=len(rows),
    )

    selected: list[list[float]] = []
    used: set[int] = set()
    for box, score, class_id in zip(
        kept_boxes,
        kept_scores,
        kept_classes,
        strict=True,
    ):
        for index, row in enumerate(rows):
            if index in used:
                continue
            if (
                np.array_equal(np.asarray(row[:4], dtype=np.float32), box)
                and np.float32(row[4]) == score
                and int(row[5]) == int(class_id)
            ):
                selected.append(row)
                used.add(index)
                break
    return selected


class EnsembleHybridPredictor:
    """Compatibility facade used by the PySide6 ensemble dialog."""

    def __init__(
        self,
        model_paths: Sequence[str],
        device: Any | None = None,
        *,
        fusion_method: str | None = None,
        config_manager: Any | None = None,
        model_loader: Callable[[str], Any] | None = None,
        weights: EnsembleWeights | None = None,
        runtime_factory: Callable[..., AdvancedEnsemble] = AdvancedEnsemble,
    ) -> None:
        normalized_device = None
        if device is not None and str(device).strip().lower() != "auto":
            normalized_device = device
        self.device = normalized_device
        self._runtime = runtime_factory(
            model_paths,
            fusion_method=fusion_method,
            logger=logger,
            config_manager=config_manager,
            model_loader=model_loader,
            weights=weights,
        )

    @property
    def models(self) -> list[Any]:
        return list(self._runtime.models)

    def predict_hybrid(
        self,
        frame_bgr: np.ndarray,
        conf: float | None = None,
        iou_threshold: float | None = None,
        *,
        fusion_method: str | None = None,
    ) -> list[dict[str, Any]]:
        frame = np.asarray(frame_bgr)
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
            raise ValueError("frame_bgr must be a non-empty HxWx3 image")
        if frame.dtype != np.uint8:
            raise ValueError("frame_bgr must use uint8 pixels")

        result = self._runtime.predict(
            frame,
            conf=conf,
            iou=iou_threshold,
            device=self.device,
            fusion_method=fusion_method,
            stream=False,
        )
        if isinstance(result, list):
            raise RuntimeError("A single frame unexpectedly produced batched results")

        source_models = tuple(result["source_models"])
        method = str(result["fusion_method"])
        return [
            {
                "bbox": [float(value) for value in box],
                "conf": float(score),
                "cls": int(class_id),
                "model_origin": -1,
                "source_models": source_models,
                "fusion_method": method,
            }
            for box, score, class_id in zip(
                result["boxes"],
                result["scores"],
                result["classes"],
                strict=True,
            )
        ]

    def get_statistics(self) -> dict[str, Any]:
        return self._runtime.get_statistics()

    def shutdown(self) -> None:
        self._runtime.shutdown()

    close = shutdown

    def __enter__(self) -> "EnsembleHybridPredictor":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.shutdown()


__all__ = ["EnsembleHybridPredictor", "simple_box_fusion"]
