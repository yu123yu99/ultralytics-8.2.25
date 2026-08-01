"""Validated model explanations and visual saliency generation."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

from yolov8.core.raw_inference_runtime import (
    RawInferenceRuntime,
    load_raw_inference_runtime,
)
from yolov8.utils.ai.model_explainer_config import ModelExplainerSettings
from yolov8.utils.ai.model_explainer_runtime import (
    atomic_write_image,
    detection_attention_map,
    detection_heatmap,
    feature_importance,
    generate_gradcam,
    load_image,
    normalize_detections,
    overlay_map,
    prediction_summary,
    resolve_output_path,
    uncertainty_analysis,
    validate_blur_kernel,
    validate_image_array,
    validate_target_class,
)

ModelFactory = Callable[[str | None], Any]


@dataclass(frozen=True, slots=True)
class ExplanationResult:
    """Structured in-memory explanation result."""

    heatmap: Optional[np.ndarray] = None
    attention_map: Optional[np.ndarray] = None
    prediction_summary: Optional[dict[str, Any]] = None
    uncertainty_analysis: Optional[dict[str, Any]] = None
    feature_importance: Optional[dict[str, float]] = None


class ModelExplainer:
    """Explain YOLO predictions with validated statistics and visual maps."""

    def __init__(
        self,
        model_path: str | None = None,
        logger: Optional[logging.Logger] = None,
        target_layer: Optional[str] = None,
        *,
        cfg: Any = None,
        model_factory: Optional[ModelFactory] = None,
        runtime_factory: Callable[..., RawInferenceRuntime] = RawInferenceRuntime,
    ) -> None:
        if model_path is not None and (
            not isinstance(model_path, (str, Path)) or not str(model_path).strip()
        ):
            raise ValueError("model_path must be a non-empty path or model identifier")
        if target_layer is not None and (not isinstance(target_layer, str) or not target_layer.strip()):
            raise ValueError("target_layer must be a non-empty string or None")
        self.logger = logger if logger is not None else logging.getLogger(__name__)
        self.model_path = str(model_path) if model_path is not None else None
        self._policy_managed_runtime = model_factory is None and model_path is None
        self.target_layer = target_layer.strip() if target_layer is not None else None
        self.settings = ModelExplainerSettings.from_config(cfg)
        self._state_lock = threading.RLock()
        self._inference_lock = threading.RLock()
        self._closed = False
        self._total_explanations = 0
        self._successful_explanations = 0
        self._failed_operations = 0
        self._gradcam_attempts = 0
        self._gradcam_generated = 0
        self._gradcam_fallbacks = 0
        self._attention_map_attempts = 0
        self._attention_maps_generated = 0
        factory = model_factory if model_factory is not None else (
            lambda path: self._default_model_factory(
                path,
                cfg=cfg,
                runtime_factory=runtime_factory,
            )
        )
        try:
            self.model = factory(self.model_path)
        except Exception:
            self.logger.exception("Failed to load model: %s", self.model_path)
            raise
        active_model_path = getattr(self.model, "active_model_path", None)
        if active_model_path:
            self.model_path = str(active_model_path)
        self.logger.info("Model loaded for explanation: %s", self.model_path)

    def explain_model_decision(
        self,
        image: np.ndarray,
        detections: list[dict[str, Any]],
        model: Optional[Any] = None,
    ) -> dict[str, Any]:
        """Return deterministic confidence, uncertainty, and spatial evidence."""
        self._ensure_open()
        validated_image = validate_image_array(image)
        with self._state_lock:
            self._total_explanations += 1
        try:
            normalized = normalize_detections(detections, validated_image.shape)
            summary = prediction_summary(normalized)
            uncertainty = uncertainty_analysis(
                normalized,
                medium_threshold=self.settings.medium_confidence_threshold,
                low_threshold=self.settings.low_uncertainty_threshold,
            )
            importance = feature_importance(normalized, validated_image.shape)
            active_model = model if model is not None else self.model
            result = {
                "total_predictions": len(normalized),
                "prediction_summary": summary,
                "uncertainty_analysis": uncertainty,
                "feature_importance": importance,
                "model_backend": type(active_model).__name__,
                "image_size": {
                    "width": int(validated_image.shape[1]),
                    "height": int(validated_image.shape[0]),
                },
            }
        except Exception:
            self._record_failure()
            raise
        with self._state_lock:
            self._successful_explanations += 1
        return result

    def generate_gradcam(
        self,
        image_path: str,
        output_path: Optional[str] = None,
        target_class: Optional[int] = None,
    ) -> Optional[str]:
        """Generate and atomically save a true Grad-CAM visualization."""
        self._ensure_open()
        source_path, image = load_image(image_path)
        class_id = validate_target_class(target_class)
        destination = resolve_output_path(
            source_path,
            output_path,
            self.settings.output_dir,
            "gradcam",
        )
        with self._state_lock:
            self._gradcam_attempts += 1
        try:
            with self._inference_lock:
                try:
                    heatmap = generate_gradcam(
                        self.model,
                        image,
                        image_size=self.settings.image_size,
                        device=self.settings.device,
                        target_layer=self.target_layer,
                        target_class=class_id,
                    )
                except Exception as gradcam_error:
                    if not self.settings.fallback_to_detection_heatmap:
                        raise
                    self.logger.warning(
                        "True Grad-CAM failed; using detection heatmap fallback: %s",
                        gradcam_error,
                    )
                    result = self._predict_first(image)
                    heatmap = detection_heatmap(
                        image.shape,
                        result,
                        target_class=class_id,
                    )
                    with self._state_lock:
                        self._gradcam_fallbacks += 1
            overlay = overlay_map(
                image,
                heatmap,
                alpha=self.settings.gradcam_alpha,
                colormap=cv2.COLORMAP_JET,
            )
            atomic_write_image(destination, overlay)
        except Exception:
            self._record_failure()
            self.logger.exception("Failed to generate Grad-CAM for %s", source_path)
            return None
        with self._state_lock:
            self._gradcam_generated += 1
        self.logger.info("Grad-CAM generated: %s", destination)
        return str(destination)

    def generate_attention_map(
        self,
        image_path: str,
        output_path: Optional[str] = None,
        blur_kernel: Optional[int] = None,
    ) -> Optional[str]:
        """Generate a confidence-weighted detection attention visualization."""
        self._ensure_open()
        source_path, image = load_image(image_path)
        kernel = validate_blur_kernel(
            self.settings.attention_blur_kernel if blur_kernel is None else blur_kernel
        )
        destination = resolve_output_path(
            source_path,
            output_path,
            self.settings.output_dir,
            "attention",
        )
        with self._state_lock:
            self._attention_map_attempts += 1
        try:
            with self._inference_lock:
                result = self._predict_first(image)
            attention = detection_attention_map(
                image.shape,
                result,
                sigma_scale=self.settings.attention_sigma_scale,
            )
            if kernel > 0:
                attention = cv2.GaussianBlur(attention, (kernel, kernel), 0)
            overlay = overlay_map(
                image,
                attention,
                alpha=self.settings.attention_alpha,
                colormap=cv2.COLORMAP_HOT,
            )
            atomic_write_image(destination, overlay)
        except Exception:
            self._record_failure()
            self.logger.exception("Failed to generate attention map for %s", source_path)
            return None
        with self._state_lock:
            self._attention_maps_generated += 1
        self.logger.info("Attention map generated: %s", destination)
        return str(destination)

    def get_statistics(self) -> dict[str, Any]:
        """Return an isolated, thread-safe statistics snapshot."""
        with self._state_lock:
            total_operations = (
                self._total_explanations
                + self._gradcam_attempts
                + self._attention_map_attempts
            )
            successful_operations = (
                self._successful_explanations
                + self._gradcam_generated
                + self._attention_maps_generated
            )
            return {
                "total_explanations": self._total_explanations,
                "successful_explanations": self._successful_explanations,
                "gradcam_attempts": self._gradcam_attempts,
                "gradcam_generated": self._gradcam_generated,
                "gradcam_fallbacks": self._gradcam_fallbacks,
                "attention_map_attempts": self._attention_map_attempts,
                "attention_maps_generated": self._attention_maps_generated,
                "failed_operations": self._failed_operations,
                "success_rate": (
                    successful_operations / total_operations
                    if total_operations
                    else 0.0
                ),
                "closed": self._closed,
            }

    def reset_statistics(self) -> None:
        with self._state_lock:
            self._ensure_open_locked()
            self._total_explanations = 0
            self._successful_explanations = 0
            self._failed_operations = 0
            self._gradcam_attempts = 0
            self._gradcam_generated = 0
            self._gradcam_fallbacks = 0
            self._attention_map_attempts = 0
            self._attention_maps_generated = 0

    def close(self) -> None:
        with self._inference_lock:
            with self._state_lock:
                if self._closed:
                    return
                self._closed = True
                model = self.model
                self.model = None
            closer = getattr(model, "close", None)
            if not callable(closer):
                closer = getattr(model, "release", None)
            if not callable(closer):
                return
            try:
                closer()
            except Exception:
                self.logger.exception("Failed to close model explainer backend")

    release = close

    def __enter__(self) -> "ModelExplainer":
        self._ensure_open()
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def _predict_first(self, image: np.ndarray) -> Any:
        prediction_kwargs = {
            "conf": self.settings.confidence,
            "iou": self.settings.iou,
            "imgsz": self.settings.image_size,
            "verbose": False,
        }
        if not self._policy_managed_runtime:
            prediction_kwargs["device"] = self.settings.device
        results = self.model.predict(image, **prediction_kwargs)
        if isinstance(results, (str, bytes)) or not hasattr(results, "__len__") or len(results) == 0:
            raise RuntimeError("Model prediction returned no result objects")
        return results[0]

    def _record_failure(self) -> None:
        with self._state_lock:
            self._failed_operations += 1

    def _ensure_open(self) -> None:
        with self._state_lock:
            self._ensure_open_locked()

    def _ensure_open_locked(self) -> None:
        if self._closed:
            raise RuntimeError("ModelExplainer is closed")

    @staticmethod
    def _default_model_factory(
        model_path: str | None,
        *,
        cfg: Any = None,
        runtime_factory: Callable[..., RawInferenceRuntime] = RawInferenceRuntime,
    ) -> RawInferenceRuntime:
        return load_raw_inference_runtime(
            model_path,
            cfg,
            runtime_factory=runtime_factory,
        )


def create_model_explainer(
    model_path: str | None = None,
    logger: Optional[logging.Logger] = None,
    target_layer: Optional[str] = None,
    *,
    cfg: Any = None,
    model_factory: Optional[ModelFactory] = None,
    runtime_factory: Callable[..., RawInferenceRuntime] = RawInferenceRuntime,
) -> ModelExplainer:
    """Create a configured model explainer."""
    return ModelExplainer(
        model_path,
        logger,
        target_layer,
        cfg=cfg,
        model_factory=model_factory,
        runtime_factory=runtime_factory,
    )


__all__ = [
    "ExplanationResult",
    "ModelExplainer",
    "create_model_explainer",
]
