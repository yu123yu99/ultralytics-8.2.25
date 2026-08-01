"""Adapter exposing the unified inference engine to the gRPC service."""

from __future__ import annotations

import time
from typing import Any, Iterable

from yolov8.core.inference.backend_runtime_status import (
    build_backend_runtime_status,
)
from yolov8.core.inference.inference_engine import InferenceEngine


class GrpcInferenceModel:
    """Translate unified detection results into the gRPC mapping contract."""

    def __init__(
        self,
        config_manager: Any,
        *,
        model_path: str | None = None,
        device: str | None = None,
    ) -> None:
        explicit_model_path = (
            str(model_path).strip() if model_path is not None else ""
        ) or None
        self._engine = InferenceEngine(config_manager)
        self._explicit_device = (
            device if explicit_model_path is not None else None
        )
        try:
            self._engine.load_model(
                explicit_model_path,
                runtime_device=self._explicit_device,
            )
        except Exception:
            self._engine.release()
            raise

    @property
    def model_path(self) -> str | None:
        return self._engine.active_model_path

    @property
    def backend(self) -> str | None:
        return self._engine.active_backend

    @property
    def device(self) -> str | None:
        return self._engine.active_backend_device or self._explicit_device

    @property
    def backend_status(self) -> dict[str, Any]:
        return build_backend_runtime_status(self._engine)

    def predict(self, image: Any) -> dict[str, Any]:
        prediction_kwargs = self._prediction_kwargs()
        result = self._engine.predict(image, **prediction_kwargs)
        return self._to_mapping(result)

    def predict_batch(
        self,
        images: Iterable[Any],
        *,
        batch_size: int | None = None,
    ) -> list[dict[str, Any]]:
        image_batch = list(images)
        if not image_batch:
            return []

        prediction_kwargs = self._prediction_kwargs()
        if batch_size is not None:
            prediction_kwargs["batch"] = batch_size
        started_at = time.perf_counter()
        raw_results = list(
            self._engine.predict_raw(image_batch, **prediction_kwargs)
        )
        elapsed_ms = (time.perf_counter() - started_at) * 1000.0
        if len(raw_results) != len(image_batch):
            raise RuntimeError("batch inference returned an unexpected result count")
        fallback_time_ms = elapsed_ms / len(raw_results)
        return [
            self._raw_result_to_mapping(result, fallback_time_ms)
            for result in raw_results
        ]

    def close(self) -> None:
        self._engine.release()

    def _prediction_kwargs(self) -> dict[str, Any]:
        if self._explicit_device is None:
            return {}
        return {"device": self._explicit_device}

    @staticmethod
    def _to_mapping(result: Any) -> dict[str, Any]:
        raw_detections = getattr(result, "detections", None)
        detections = (
            list(raw_detections) if raw_detections is not None else []
        )
        return {
            "boxes": [
                [
                    float(detection.x1),
                    float(detection.y1),
                    float(detection.x2),
                    float(detection.y2),
                ]
                for detection in detections
            ],
            "scores": [
                float(detection.confidence)
                for detection in detections
            ],
            "class_ids": [
                int(detection.class_id)
                for detection in detections
            ],
            "class_names": [
                str(detection.class_name)
                for detection in detections
            ],
            "inference_time": float(
                getattr(result, "inference_time_ms", 0.0)
            ),
        }

    @classmethod
    def _raw_result_to_mapping(
        cls,
        result: Any,
        fallback_time_ms: float,
    ) -> dict[str, Any]:
        boxes_value = getattr(result, "boxes", None)
        raw_boxes = list(boxes_value) if boxes_value is not None else []
        names = getattr(result, "names", {})
        boxes: list[list[float]] = []
        scores: list[float] = []
        class_ids: list[int] = []
        class_names: list[str] = []

        for raw_box in raw_boxes:
            class_id = int(raw_box.cls[0])
            coordinates = raw_box.xyxy[0]
            boxes.append([float(value) for value in coordinates[:4]])
            scores.append(float(raw_box.conf[0]))
            class_ids.append(class_id)
            class_names.append(cls._class_name(names, class_id))

        speed = getattr(result, "speed", None)
        inference_time = (
            speed.get("inference", fallback_time_ms)
            if isinstance(speed, dict)
            else fallback_time_ms
        )
        return {
            "boxes": boxes,
            "scores": scores,
            "class_ids": class_ids,
            "class_names": class_names,
            "inference_time": float(inference_time),
        }

    @staticmethod
    def _class_name(names: Any, class_id: int) -> str:
        if isinstance(names, dict):
            return str(names.get(class_id, class_id))
        try:
            return str(names[class_id])
        except (IndexError, KeyError, TypeError):
            return str(class_id)


__all__ = ["GrpcInferenceModel"]
