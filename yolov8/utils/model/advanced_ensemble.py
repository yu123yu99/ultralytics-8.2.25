"""Validated, thread-safe multi-model detection ensembles."""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Callable

import numpy as np

from yolov8.core.raw_inference_runtime import (
    RawInferenceRuntime,
    load_raw_inference_runtime,
)
from yolov8.utils.config import get_config_manager
from yolov8.utils.inference_config import build_inference_params
from yolov8.utils.model.advanced_ensemble_config import (
    AdvancedEnsembleSettings,
    SUPPORTED_FUSION_METHODS,
)
from yolov8.utils.model.advanced_ensemble_fusion import (
    class_aware_nms,
    consensus_filter,
    detection_f1,
    normalize_model_weights,
    validate_prediction,
    weighted_box_fusion,
)
from yolov8.utils.model.advanced_ensemble_types import (
    EnsembleWeights,
    ModelPrediction,
)


def _default_model_loader(
    model_path: str,
    config: Any = None,
    runtime_factory: Callable[..., RawInferenceRuntime] = RawInferenceRuntime,
) -> RawInferenceRuntime:
    return load_raw_inference_runtime(
        model_path,
        config,
        runtime_factory=runtime_factory,
    )


def _to_numpy(value: Any) -> np.ndarray:
    for operation_name in ("detach", "cpu"):
        operation = getattr(value, operation_name, None)
        if callable(operation):
            value = operation()
    conversion = getattr(value, "numpy", None)
    if callable(conversion):
        value = conversion()
    return np.asarray(value)


def _positive_integer(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a positive integer")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a positive integer") from exc
    if not math.isfinite(numeric) or not numeric.is_integer() or numeric <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return int(numeric)


def _threshold(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be in [0, 1]")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be in [0, 1]") from exc
    if not math.isfinite(parsed) or not 0.0 <= parsed <= 1.0:
        raise ValueError(f"{label} must be in [0, 1]")
    return parsed


class AdvancedEnsemble:
    """Fuse detections from independently loaded YOLO-compatible models."""

    def __init__(
        self,
        model_paths: Sequence[str],
        fusion_method: str | None = None,
        logger: logging.Logger | None = None,
        *,
        config_manager: Any | None = None,
        model_loader: Callable[[str], Any] | None = None,
        runtime_factory: Callable[..., RawInferenceRuntime] = RawInferenceRuntime,
        weights: EnsembleWeights | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        timer: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.logger = logger or logging.getLogger(__name__)
        self._config_manager = (
            config_manager if config_manager is not None else get_config_manager()
        )
        self.settings = AdvancedEnsembleSettings.from_config(self._config_manager)
        selected_method = fusion_method or self.settings.default_fusion_method
        if selected_method not in SUPPORTED_FUSION_METHODS:
            raise ValueError(f"Unsupported advanced ensemble method: {selected_method}")
        self.fusion_method = selected_method
        self._model_loader = model_loader or (
            lambda path: _default_model_loader(
                path,
                self._config_manager,
                runtime_factory,
            )
        )
        self._monotonic = monotonic
        self._timer = timer

        self.model_paths = self._validate_model_paths(model_paths)
        self._model_ids = tuple(
            f"model_{index}" for index in range(len(self.model_paths))
        )
        default_weight = 1.0 / len(self._model_ids)
        initial_weights = weights or EnsembleWeights(
            model_weights={model_id: default_weight for model_id in self._model_ids},
            adaptive=self.settings.adaptive_enabled,
        )
        self._weight_lock = threading.RLock()
        self.weights = self._validated_weights(initial_weights)
        self.performance_history: dict[str, deque[float]] = {
            model_id: deque(maxlen=self.settings.performance_history_size)
            for model_id in self._model_ids
        }

        self._models = self._load_models()
        self.models = [self._models[model_id] for model_id in self._model_ids]
        self._model_locks = {
            model_id: threading.Lock() for model_id in self._model_ids
        }

        self._lifecycle = threading.Condition(threading.RLock())
        self._active_operations = 0
        self._closing = False
        self._closed = False
        self._stats_lock = threading.Lock()
        self._total_predictions = 0
        self._total_images = 0
        self._failed_predictions = 0
        self._model_failures = 0
        self._close_failures = 0
        self._total_fusion_time = 0.0

    def _validate_model_paths(self, model_paths: Sequence[str]) -> list[str]:
        if isinstance(model_paths, (str, bytes)):
            raise TypeError("model_paths must be a sequence of model files")
        paths = list(model_paths)
        if len(paths) < self.settings.min_models:
            raise ValueError(
                f"Advanced ensemble requires at least {self.settings.min_models} models"
            )
        resolved: list[str] = []
        identities: set[str] = set()
        for value in paths:
            path = Path(str(value)).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Model file does not exist: {path}")
            identity = os.path.normcase(str(path))
            if identity in identities:
                raise ValueError("Advanced ensemble model paths must be unique")
            identities.add(identity)
            resolved.append(str(path))
        return resolved

    @staticmethod
    def _close_model(model: Any) -> None:
        close = getattr(model, "close", None)
        if callable(close):
            close()

    def _load_models(self) -> dict[str, Any]:
        loaded: dict[str, Any] = {}
        try:
            for model_id, model_path in zip(
                self._model_ids,
                self.model_paths,
                strict=True,
            ):
                model = self._model_loader(model_path)
                if model is None:
                    raise ValueError(f"Model loader returned None for {model_path}")
                loaded[model_id] = model
                self.logger.info("Loaded ensemble model %s: %s", model_id, model_path)
        except Exception:
            for model in loaded.values():
                try:
                    self._close_model(model)
                except Exception:
                    self.logger.debug(
                        "Failed to release a partially loaded ensemble model",
                        exc_info=True,
                    )
            raise
        return loaded

    def _validated_weights(self, weights: EnsembleWeights) -> EnsembleWeights:
        if not isinstance(weights, EnsembleWeights):
            raise TypeError("weights must be an EnsembleWeights instance")
        model_weights = normalize_model_weights(
            self._model_ids, dict(weights.model_weights)
        )
        if not isinstance(weights.adaptive, bool):
            raise ValueError("Ensemble adaptive weight flag must be boolean")
        class_weights: dict[int, dict[str, float]] | None = None
        if weights.class_weights is not None:
            if not isinstance(weights.class_weights, Mapping):
                raise ValueError("Ensemble class weights must be a mapping")
            class_weights = {}
            for raw_class_id, overrides in weights.class_weights.items():
                if isinstance(raw_class_id, bool):
                    raise ValueError("Class weight IDs must be non-negative integers")
                try:
                    numeric_class_id = float(raw_class_id)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        "Class weight IDs must be non-negative integers"
                    ) from exc
                if (
                    not math.isfinite(numeric_class_id)
                    or not numeric_class_id.is_integer()
                    or numeric_class_id < 0
                ):
                    raise ValueError("Class weight IDs must be non-negative integers")
                class_id = int(numeric_class_id)
                if not isinstance(overrides, Mapping):
                    raise ValueError("Each class weight entry must be a mapping")
                unknown = set(overrides) - set(self._model_ids)
                if unknown:
                    raise ValueError(f"Unknown class-weight model IDs: {sorted(unknown)}")
                parsed: dict[str, float] = {}
                for model_id, value in overrides.items():
                    if isinstance(value, bool):
                        raise ValueError("Class weights must be finite non-negative numbers")
                    numeric = float(value)
                    if not math.isfinite(numeric) or numeric < 0:
                        raise ValueError("Class weights must be finite non-negative numbers")
                    parsed[str(model_id)] = numeric
                effective = {
                    model_id: parsed.get(model_id, model_weights[model_id])
                    for model_id in self._model_ids
                }
                normalize_model_weights(self._model_ids, effective)
                class_weights[class_id] = parsed
        return EnsembleWeights(
            model_weights=model_weights,
            class_weights=class_weights,
            adaptive=weights.adaptive,
        )

    def set_weights(self, weights: EnsembleWeights) -> dict[str, float]:
        validated = self._validated_weights(weights)
        with self._weight_lock:
            self.weights = validated
            return dict(self.weights.model_weights)

    def _weight_snapshot(self) -> EnsembleWeights:
        with self._weight_lock:
            validated = self._validated_weights(self.weights)
            return EnsembleWeights(
                model_weights=dict(validated.model_weights),
                class_weights=(
                    None
                    if validated.class_weights is None
                    else {
                        class_id: dict(overrides)
                        for class_id, overrides in validated.class_weights.items()
                    }
                ),
                adaptive=validated.adaptive,
            )

    def _enter_operation(self) -> None:
        with self._lifecycle:
            if self._closed or self._closing:
                raise RuntimeError("Advanced ensemble is closed or closing")
            self._active_operations += 1

    def _exit_operation(self) -> None:
        with self._lifecycle:
            self._active_operations -= 1
            self._lifecycle.notify_all()

    def _prediction_params(
        self,
        *,
        conf: float | None,
        iou: float | None,
        device: Any | None,
        imgsz: int | None,
        half: bool | None,
        extra: Mapping[str, Any],
    ) -> dict[str, Any]:
        params = build_inference_params(
            self._config_manager,
            conf=conf,
            iou=iou,
            device=device,
            imgsz=imgsz,
            half=half,
        )
        params["conf"] = _threshold(params["conf"], "Ensemble conf")
        params["iou"] = _threshold(params["iou"], "Ensemble iou")
        params["imgsz"] = _positive_integer(params["imgsz"], "Ensemble imgsz")
        if not isinstance(params["half"], bool):
            raise ValueError("Ensemble half must be boolean")
        if str(params.get("device", "")).strip().lower() == "auto":
            params.pop("device", None)
        params.update(dict(extra))
        params["conf"] = _threshold(params.get("conf"), "Ensemble conf")
        params["iou"] = _threshold(params.get("iou"), "Ensemble iou")
        params["imgsz"] = _positive_integer(params.get("imgsz"), "Ensemble imgsz")
        if not isinstance(params.get("half"), bool):
            raise ValueError("Ensemble half must be boolean")
        params["max_det"] = self.settings.max_detections
        params["verbose"] = False
        return params

    def _extract_prediction(self, result: Any, model_id: str) -> ModelPrediction:
        if result is None:
            raise ValueError(f"{model_id} returned a null result")
        raw_shape = getattr(result, "orig_shape", None)
        if raw_shape is None:
            original = getattr(result, "orig_img", None)
            raw_shape = getattr(original, "shape", None)
        if raw_shape is None or len(raw_shape) < 2:
            raise ValueError(f"{model_id} result does not expose its image shape")
        image_shape = (raw_shape[0], raw_shape[1])

        result_boxes = getattr(result, "boxes", None)
        if result_boxes is None or len(result_boxes) == 0:
            boxes = np.empty((0, 4), dtype=np.float32)
            scores = np.empty((0,), dtype=np.float32)
            classes = np.empty((0,), dtype=np.int64)
        else:
            boxes = _to_numpy(result_boxes.xyxy)
            scores = _to_numpy(result_boxes.conf)
            classes = _to_numpy(result_boxes.cls)
        confidence = float(np.mean(scores)) if len(scores) else 0.0
        return validate_prediction(
            ModelPrediction(
                model_id=model_id,
                boxes=boxes,
                scores=scores,
                classes=classes,
                confidence=confidence,
                image_shape=image_shape,
            )
        )

    def _run_models(
        self, source: Any, expected_results: int, params: Mapping[str, Any]
    ) -> list[list[ModelPrediction]]:
        by_image: list[list[ModelPrediction]] = [
            [] for _ in range(expected_results)
        ]
        failures = 0
        for model_id in self._model_ids:
            try:
                with self._model_locks[model_id]:
                    raw_results = self._models[model_id].predict(source, **dict(params))
                results = list(raw_results) if raw_results is not None else []
                if len(results) != expected_results:
                    raise ValueError(
                        f"{model_id} returned {len(results)} results; expected {expected_results}"
                    )
                extracted = [
                    self._extract_prediction(result, model_id) for result in results
                ]
                for index, prediction in enumerate(extracted):
                    by_image[index].append(prediction)
            except Exception as exc:
                failures += 1
                self.logger.warning("Ensemble model %s failed: %s", model_id, exc)
        if failures:
            with self._stats_lock:
                self._model_failures += failures
        for image_predictions in by_image:
            if len(image_predictions) < self.settings.min_models:
                raise RuntimeError(
                    "Too few ensemble models produced a valid result "
                    f"({len(image_predictions)}/{self.settings.min_models})"
                )
        return by_image

    def _fusion_weights(
        self, predictions: Sequence[ModelPrediction], method: str
    ) -> tuple[dict[str, float], dict[int, dict[str, float]] | None]:
        snapshot = self._weight_snapshot()
        if method == "blending":
            uniform = 1.0 / len(predictions)
            return {prediction.model_id: uniform for prediction in predictions}, None

        weights = {
            prediction.model_id: snapshot.model_weights[prediction.model_id]
            for prediction in predictions
        }
        if method == "dynamic":
            weights = {
                prediction.model_id: weights[prediction.model_id]
                * (1.0 + prediction.confidence)
                for prediction in predictions
            }
            weights = normalize_model_weights(
                [prediction.model_id for prediction in predictions], weights
            )
        class_weights = None
        if snapshot.class_weights is not None:
            class_weights = {
                class_id: {
                    model_id: value
                    for model_id, value in overrides.items()
                    if model_id in weights
                }
                for class_id, overrides in snapshot.class_weights.items()
            }
        return weights, class_weights

    def _fuse(
        self,
        predictions: Sequence[ModelPrediction],
        *,
        conf: float,
        iou: float,
        method: str,
    ) -> dict[str, Any]:
        weights, class_weights = self._fusion_weights(predictions, method)
        started = self._timer()
        boxes, scores, classes = weighted_box_fusion(
            predictions,
            weights,
            iou_threshold=iou,
            confidence_threshold=conf,
            max_detections=self.settings.max_detections,
            class_weights=class_weights,
        )
        if method == "stacking" and len(boxes):
            boxes, scores, classes = consensus_filter(
                boxes,
                scores,
                classes,
                predictions,
                iou_threshold=iou,
                confidence_threshold=conf,
                min_votes=self.settings.stacking_min_votes,
            )
        elapsed = self._timer() - started
        with self._stats_lock:
            self._total_fusion_time += max(0.0, elapsed)
        return self._create_result_format(
            boxes,
            scores,
            classes,
            source_models=tuple(prediction.model_id for prediction in predictions),
            image_shape=predictions[0].image_shape,
            fusion_method=method,
        )

    def predict(
        self,
        source: Any,
        conf: float | None = None,
        iou: float | None = None,
        *,
        device: Any | None = None,
        imgsz: int | None = None,
        half: bool | None = None,
        fusion_method: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any] | list[dict[str, Any]]:
        method = fusion_method or self.fusion_method
        if method not in SUPPORTED_FUSION_METHODS:
            raise ValueError(f"Unsupported advanced ensemble method: {method}")
        is_batch = isinstance(source, (list, tuple))
        expected_results = len(source) if is_batch else 1
        if expected_results <= 0:
            raise ValueError("Ensemble source batch cannot be empty")
        params = self._prediction_params(
            conf=conf,
            iou=iou,
            device=device,
            imgsz=imgsz,
            half=half,
            extra=kwargs,
        )

        self._enter_operation()
        with self._stats_lock:
            self._total_predictions += 1
        try:
            predictions = self._run_models(source, expected_results, params)
            results = [
                self._fuse(
                    image_predictions,
                    conf=float(params["conf"]),
                    iou=float(params["iou"]),
                    method=method,
                )
                for image_predictions in predictions
            ]
            with self._stats_lock:
                self._total_images += len(results)
            return results if is_batch else results[0]
        except Exception:
            with self._stats_lock:
                self._failed_predictions += 1
            raise
        finally:
            self._exit_operation()

    @staticmethod
    def _create_result_format(
        boxes: np.ndarray,
        scores: np.ndarray,
        classes: np.ndarray,
        *,
        source_models: Sequence[str],
        image_shape: tuple[int, int],
        fusion_method: str,
    ) -> dict[str, Any]:
        return {
            "boxes": np.asarray(boxes, dtype=np.float32),
            "scores": np.asarray(scores, dtype=np.float32),
            "classes": np.asarray(classes, dtype=np.int64),
            "model_id": "ensemble",
            "source_models": tuple(source_models),
            "fusion_method": fusion_method,
            "num_detections": int(len(boxes)),
            "image_shape": tuple(image_shape),
        }

    def _apply_nms(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        classes: np.ndarray,
        iou_threshold: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return class_aware_nms(
            boxes,
            scores,
            classes,
            iou_threshold=_threshold(iou_threshold, "Ensemble NMS iou"),
            max_detections=self.settings.max_detections,
        )

    def _compatibility_fusion(
        self,
        predictions: Sequence[ModelPrediction],
        conf: float,
        iou: float,
        method: str,
    ) -> dict[str, Any]:
        validated = [validate_prediction(prediction) for prediction in predictions]
        return self._fuse(
            validated,
            conf=_threshold(conf, "Ensemble conf"),
            iou=_threshold(iou, "Ensemble iou"),
            method=method,
        )

    def _stacking_fusion(self, predictions: Sequence[ModelPrediction], conf: float, iou: float) -> dict[str, Any]:
        return self._compatibility_fusion(predictions, conf, iou, "stacking")

    def _blending_fusion(self, predictions: Sequence[ModelPrediction], conf: float, iou: float) -> dict[str, Any]:
        return self._compatibility_fusion(predictions, conf, iou, "blending")

    def _weighted_learning_fusion(self, predictions: Sequence[ModelPrediction], conf: float, iou: float) -> dict[str, Any]:
        return self._compatibility_fusion(predictions, conf, iou, "weighted_learning")

    def _dynamic_fusion(self, predictions: Sequence[ModelPrediction], conf: float, iou: float) -> dict[str, Any]:
        return self._compatibility_fusion(predictions, conf, iou, "dynamic")

    def _weighted_average_fusion(self, predictions: Sequence[ModelPrediction], conf: float, iou: float) -> dict[str, Any]:
        return self._weighted_learning_fusion(predictions, conf, iou)

    def _weighted_average_fusion_with_weights(
        self,
        predictions: Sequence[ModelPrediction],
        weights: Mapping[str, float],
        conf: float,
        iou: float,
    ) -> dict[str, Any]:
        validated = [validate_prediction(prediction) for prediction in predictions]
        model_ids = [prediction.model_id for prediction in validated]
        selected_weights = {
            model_id: weights[model_id]
            for model_id in model_ids
            if model_id in weights
        }
        normalized = normalize_model_weights(model_ids, selected_weights)
        snapshot = self._weight_snapshot()
        class_weights = None
        if snapshot.class_weights is not None:
            class_weights = {
                class_id: {
                    model_id: value
                    for model_id, value in overrides.items()
                    if model_id in normalized
                }
                for class_id, overrides in snapshot.class_weights.items()
            }
        started = self._timer()
        boxes, scores, classes = weighted_box_fusion(
            validated,
            normalized,
            iou_threshold=_threshold(iou, "Ensemble iou"),
            confidence_threshold=_threshold(conf, "Ensemble conf"),
            max_detections=self.settings.max_detections,
            class_weights=class_weights,
        )
        elapsed = self._timer() - started
        with self._stats_lock:
            self._total_fusion_time += max(0.0, elapsed)
        return self._create_result_format(
            boxes,
            scores,
            classes,
            source_models=model_ids,
            image_shape=validated[0].image_shape,
            fusion_method="weighted_learning",
        )

    def _weighted_voting_fusion(self, predictions: Sequence[ModelPrediction], conf: float, iou: float) -> dict[str, Any]:
        return self._stacking_fusion(predictions, conf, iou)

    def record_feedback(self, model_scores: Mapping[str, float]) -> dict[str, float]:
        if set(model_scores) != set(self._model_ids):
            raise ValueError("Feedback must score every ensemble model exactly once")
        scores: dict[str, float] = {}
        for model_id in self._model_ids:
            scores[model_id] = _threshold(
                model_scores[model_id], f"Feedback score for {model_id}"
            )
        total = sum(scores.values())
        target = (
            {model_id: 1.0 / len(scores) for model_id in self._model_ids}
            if total <= 0
            else {model_id: scores[model_id] / total for model_id in self._model_ids}
        )
        with self._weight_lock:
            for model_id, score in scores.items():
                self.performance_history[model_id].append(score)
            snapshot = self._validated_weights(self.weights)
            if snapshot.adaptive:
                alpha = self.settings.adaptive_ema_alpha
                updated = {
                    model_id: (1.0 - alpha) * snapshot.model_weights[model_id]
                    + alpha * target[model_id]
                    for model_id in self._model_ids
                }
                snapshot.model_weights = normalize_model_weights(
                    self._model_ids, updated
                )
                self.weights = snapshot
            return dict(self.weights.model_weights)

    @staticmethod
    def _load_yolo_labels(
        label_path: Path, image_shape: tuple[int, int]
    ) -> tuple[np.ndarray, np.ndarray]:
        if not label_path.is_file():
            raise FileNotFoundError(f"Validation label file does not exist: {label_path}")
        height, width = image_shape
        boxes: list[list[float]] = []
        classes: list[int] = []
        for line_number, raw_line in enumerate(
            label_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            line = raw_line.strip()
            if not line:
                continue
            fields = line.split()
            if len(fields) != 5:
                raise ValueError(
                    f"Invalid YOLO label at {label_path}:{line_number}"
                )
            try:
                class_value, center_x, center_y, box_width, box_height = map(
                    float, fields
                )
            except ValueError as exc:
                raise ValueError(
                    f"Invalid YOLO label at {label_path}:{line_number}"
                ) from exc
            values = (class_value, center_x, center_y, box_width, box_height)
            if not all(math.isfinite(value) for value in values):
                raise ValueError(
                    f"Invalid YOLO label at {label_path}:{line_number}"
                )
            class_id = int(class_value)
            if class_id < 0 or class_value != class_id:
                raise ValueError(
                    f"Invalid YOLO class at {label_path}:{line_number}"
                )
            if (
                not 0.0 <= center_x <= 1.0
                or not 0.0 <= center_y <= 1.0
                or not 0.0 < box_width <= 1.0
                or not 0.0 < box_height <= 1.0
            ):
                raise ValueError(
                    f"Invalid normalized box at {label_path}:{line_number}"
                )
            x1 = (center_x - box_width / 2.0) * width
            y1 = (center_y - box_height / 2.0) * height
            x2 = (center_x + box_width / 2.0) * width
            y2 = (center_y + box_height / 2.0) * height
            if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
                raise ValueError(
                    f"YOLO box exceeds the image at {label_path}:{line_number}"
                )
            boxes.append([x1, y1, x2, y2])
            classes.append(class_id)
        return (
            np.asarray(boxes, dtype=np.float32).reshape((-1, 4)),
            np.asarray(classes, dtype=np.int64),
        )

    def learn_weights(
        self,
        validation_images: Sequence[str],
        validation_labels: Sequence[str] | None = None,
        epochs: int = 10,
    ) -> dict[str, float]:
        if validation_labels is None:
            raise ValueError("validation_labels are required for weight learning")
        image_paths = [Path(str(path)).expanduser().resolve() for path in validation_images]
        label_paths = [Path(str(path)).expanduser().resolve() for path in validation_labels]
        if not image_paths:
            raise ValueError("Weight learning requires at least one validation image")
        if len(image_paths) != len(label_paths):
            raise ValueError("Validation image and label counts must match")
        epochs = _positive_integer(epochs, "Weight learning epochs")
        for image_path in image_paths:
            if not image_path.is_file():
                raise FileNotFoundError(
                    f"Validation image file does not exist: {image_path}"
                )
        for label_path in label_paths:
            if not label_path.is_file():
                raise FileNotFoundError(
                    f"Validation label file does not exist: {label_path}"
                )
        pairs = list(zip(image_paths, label_paths, strict=True))[
            : self.settings.learning_max_images
        ]
        params = self._prediction_params(
            conf=self.settings.learning_confidence_threshold,
            iou=None,
            device=None,
            imgsz=None,
            half=None,
            extra={},
        )

        self._enter_operation()
        try:
            scores = {model_id: [] for model_id in self._model_ids}
            for image_path, label_path in pairs:
                predictions = self._run_models(str(image_path), 1, params)[0]
                image_shape = predictions[0].image_shape
                gt_boxes, gt_classes = self._load_yolo_labels(
                    label_path, image_shape
                )
                for prediction in predictions:
                    scores[prediction.model_id].append(
                        detection_f1(
                            prediction,
                            gt_boxes,
                            gt_classes,
                            iou_threshold=self.settings.learning_match_iou_threshold,
                            confidence_threshold=self.settings.learning_confidence_threshold,
                        )
                    )

            mean_scores = {
                model_id: float(np.mean(values)) if values else 0.0
                for model_id, values in scores.items()
            }
            total_score = sum(mean_scores.values())
            target = (
                {
                    model_id: 1.0 / len(self._model_ids)
                    for model_id in self._model_ids
                }
                if total_score <= 0
                else {
                    model_id: mean_scores[model_id] / total_score
                    for model_id in self._model_ids
                }
            )
            with self._weight_lock:
                snapshot = self._validated_weights(self.weights)
                current = dict(snapshot.model_weights)
                for _ in range(epochs):
                    current = {
                        model_id: current[model_id]
                        + self.settings.learning_rate
                        * (target[model_id] - current[model_id])
                        for model_id in self._model_ids
                    }
                    current = normalize_model_weights(self._model_ids, current)
                snapshot.model_weights = current
                self.weights = snapshot
                for model_id, score in mean_scores.items():
                    self.performance_history[model_id].append(score)
                learned = dict(current)
            self.logger.info("Learned ensemble weights: %s", learned)
            return learned
        finally:
            self._exit_operation()

    def get_statistics(self) -> dict[str, Any]:
        with self._stats_lock:
            total_predictions = self._total_predictions
            total_images = self._total_images
            failed_predictions = self._failed_predictions
            model_failures = self._model_failures
            close_failures = self._close_failures
            total_fusion_time = self._total_fusion_time
        with self._weight_lock:
            snapshot = self._weight_snapshot()
            performance_history = {
                model_id: list(history)
                for model_id, history in self.performance_history.items()
            }
        return {
            "total_predictions": total_predictions,
            "total_images": total_images,
            "failed_predictions": failed_predictions,
            "model_failures": model_failures,
            "close_failures": close_failures,
            "average_fusion_time": (
                total_fusion_time / total_images if total_images else 0.0
            ),
            "model_weights": dict(snapshot.model_weights),
            "performance_history": performance_history,
            "model_count": len(self._model_ids),
            "fusion_method": self.fusion_method,
            "closed": self._closed,
        }

    @property
    def model_instances(self) -> dict[str, Any]:
        with self._lifecycle:
            return dict(self._models)

    def shutdown(self) -> None:
        with self._lifecycle:
            if self._closed:
                return
            if self._closing:
                raise RuntimeError("Advanced ensemble shutdown is already in progress")
            self._closing = True
            deadline = self._monotonic() + self.settings.shutdown_timeout_seconds
            while self._active_operations:
                remaining = deadline - self._monotonic()
                if remaining <= 0:
                    self._closing = False
                    self._lifecycle.notify_all()
                    raise TimeoutError("Timed out waiting for ensemble inference to finish")
                self._lifecycle.wait(remaining)

        try:
            for model_id, model in list(self._models.items()):
                try:
                    self._close_model(model)
                except Exception:
                    with self._stats_lock:
                        self._close_failures += 1
                    self.logger.exception("Failed to close ensemble model %s", model_id)
        finally:
            with self._lifecycle:
                self._models.clear()
                self._model_locks.clear()
                self.models.clear()
                self._closed = True
                self._closing = False
                self._lifecycle.notify_all()

    close = shutdown

    def __enter__(self) -> "AdvancedEnsemble":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.shutdown()


def create_advanced_ensemble(
    model_paths: Sequence[str],
    fusion_method: str | None = None,
    logger: logging.Logger | None = None,
    **kwargs: Any,
) -> AdvancedEnsemble:
    return AdvancedEnsemble(
        model_paths,
        fusion_method,
        logger,
        **kwargs,
    )


__all__ = [
    "AdvancedEnsemble",
    "EnsembleWeights",
    "ModelPrediction",
    "create_advanced_ensemble",
]
