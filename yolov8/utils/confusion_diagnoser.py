"""Model agreement and ground-truth confusion diagnostics."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

from yolov8.core.raw_inference_runtime import (
    RawInferenceRuntime,
    load_raw_inference_runtime,
)
from yolov8.utils.confusion_diagnoser_config import load_confusion_diagnoser_settings
from yolov8.utils.confusion_diagnoser_metrics import (
    DetectionSet,
    coerce_detection_set,
    match_detection_sets,
    precision_recall_f1,
)


ModelLoader = Callable[[str | None], Any]


class ConfusionDiagnoser:
    """Compare precision variants and accumulate class-aware TP/FP/FN metrics."""

    def __init__(
        self,
        model_fp32_path: str | None = None,
        model_int8_path: str | None = None,
        *,
        cfg: Any = None,
        model_loader: ModelLoader | None = None,
        runtime_factory: Callable[..., RawInferenceRuntime] = RawInferenceRuntime,
    ) -> None:
        self._settings = load_confusion_diagnoser_settings(cfg)
        self._model_loader = model_loader if model_loader is not None else (
            lambda path: self._load_yolo_model(
                path,
                cfg=cfg,
                runtime_factory=runtime_factory,
            )
        )
        fp32_path = (
            self._validate_model_path(model_fp32_path, "model_fp32_path")
            if model_fp32_path is not None
            else None
        )
        int8_path = (
            self._validate_model_path(model_int8_path, "model_int8_path")
            if model_int8_path is not None
            else None
        )
        self._policy_managed_base = model_loader is None and fp32_path is None
        self._lock = threading.RLock()
        self._inference_lock = threading.Lock()
        self._closed = False
        self._comparison_history: deque[dict[str, Any]] = deque(
            maxlen=self._settings.max_history_records
        )
        self._comparison_count = 0
        self._comparison_failures = 0
        self._comparison_seconds = 0.0
        self.confusion_data: dict[str, Any] = {
            "updates": 0,
            "totals": {"tp": 0, "fp": 0, "fn": 0},
            "per_class": {},
        }

        self.model_fp32 = None
        self.model_int8 = None
        try:
            self.model_fp32 = self._model_loader(fp32_path)
            if self.model_fp32 is None:
                raise RuntimeError("FP32 model loader returned None")
            if int8_path is not None:
                self.model_int8 = self._model_loader(int8_path)
                if self.model_int8 is None:
                    raise RuntimeError("comparison model loader returned None")
        except Exception:
            self._close_model(self.model_int8)
            self._close_model(self.model_fp32)
            self.model_fp32 = None
            self.model_int8 = None
            raise

    @staticmethod
    def _load_yolo_model(
        path: str | None,
        *,
        cfg: Any = None,
        runtime_factory: Callable[..., RawInferenceRuntime] = RawInferenceRuntime,
    ) -> RawInferenceRuntime:
        return load_raw_inference_runtime(
            path,
            cfg,
            runtime_factory=runtime_factory,
        )

    @staticmethod
    def _validate_model_path(value: Any, name: str) -> str:
        if isinstance(value, Path):
            value = str(value)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty path or model identifier")
        return value.strip()

    @staticmethod
    def _close_model(model: Any) -> None:
        close = getattr(model, "close", None) or getattr(model, "release", None)
        if callable(close):
            close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("confusion diagnoser is closed")

    @staticmethod
    def _validate_source(source: Any) -> None:
        if source is None:
            raise ValueError("inference source must not be None")
        if isinstance(source, np.ndarray):
            if source.ndim not in {2, 3} or source.size == 0:
                raise ValueError("image arrays must be non-empty HxW or HxWxC data")
        elif isinstance(source, (str, Path)) and not str(source).strip():
            raise ValueError("inference source path must not be empty")

    def _predict(self, model: Any, source: Any) -> Any:
        prediction_kwargs = {
            "verbose": False,
            "conf": self._settings.confidence_threshold,
            "imgsz": self._settings.imgsz,
        }
        if not (self._policy_managed_base and model is self.model_fp32):
            prediction_kwargs["device"] = self._settings.device
        results = model(source, **prediction_kwargs)
        if isinstance(results, (str, bytes)) or not hasattr(results, "__len__"):
            raise TypeError("model inference must return a result sequence")
        if len(results) != 1:
            raise ValueError(f"model inference returned {len(results)} results; expected 1")
        return results[0]

    def _detections(self, result: Any) -> DetectionSet:
        return coerce_detection_set(
            result,
            min_score=self._settings.confidence_threshold,
        )

    def _compare_detection_sets(
        self,
        fp32: DetectionSet,
        comparison: DetectionSet,
    ) -> dict[str, Any]:
        matches = match_detection_sets(
            comparison,
            fp32,
            iou_threshold=self._settings.match_iou_threshold,
            class_aware=True,
        )
        matched_count = len(matches.pairs)
        precision, recall, f1 = precision_recall_f1(
            matched_count,
            len(matches.unmatched_predictions),
            len(matches.unmatched_targets),
        )
        confidence_shift = (
            float(
                np.mean(
                    [
                        abs(comparison.scores[pred_index] - fp32.scores[target_index])
                        for pred_index, target_index, _iou in matches.pairs
                    ]
                )
            )
            if matches.pairs
            else 0.0
        )
        geometry_matches = match_detection_sets(
            comparison,
            fp32,
            iou_threshold=self._settings.match_iou_threshold,
            class_aware=False,
        )
        class_mismatch_count = sum(
            comparison.classes[pred_index] != fp32.classes[target_index]
            for pred_index, target_index, _iou in geometry_matches.pairs
        )
        count_difference = abs(len(fp32) - len(comparison))
        count_difference_ratio = count_difference / max(len(fp32), 1)
        diff_score = min(1.0, max(1.0 - f1, confidence_shift, count_difference_ratio))
        degraded = (
            f1 < self._settings.agreement_f1_threshold
            or confidence_shift > self._settings.confidence_shift_threshold
            or count_difference > 0
            or class_mismatch_count > 0
        )
        return {
            "fp32_count": len(fp32),
            "int8_count": len(comparison),
            "status": "degraded" if degraded else "normal",
            "diff_score": diff_score,
            "agreement_precision": precision,
            "agreement_recall": recall,
            "agreement_f1": f1,
            "matched_count": matched_count,
            "fp32_only_count": len(matches.unmatched_targets),
            "int8_only_count": len(matches.unmatched_predictions),
            "class_mismatch_count": int(class_mismatch_count),
            "confidence_shift": confidence_shift,
            "feature_shift": confidence_shift,
        }

    def compare_inference(self, frame: Any) -> tuple[dict[str, Any], Any]:
        """Run both models once and return agreement metrics plus the FP32 result."""
        self._validate_source(frame)
        started_at = time.perf_counter()
        try:
            with self._inference_lock:
                self._ensure_open()
                result_fp32 = self._predict(self.model_fp32, frame)
                detections_fp32 = self._detections(result_fp32)
                if self.model_int8 is None:
                    comparison = {
                        "fp32_count": len(detections_fp32),
                        "status": "baseline_only",
                        "diff_score": 0.0,
                    }
                else:
                    result_int8 = self._predict(self.model_int8, frame)
                    comparison = self._compare_detection_sets(
                        detections_fp32,
                        self._detections(result_int8),
                    )
        except Exception:
            with self._lock:
                self._comparison_failures += 1
            raise
        elapsed = time.perf_counter() - started_at
        record = {**comparison, "elapsed_seconds": elapsed}
        with self._lock:
            self._comparison_count += 1
            self._comparison_seconds += elapsed
            self._comparison_history.append(deepcopy(record))
        return deepcopy(comparison), result_fp32

    @staticmethod
    def _class_counts_template() -> dict[str, int]:
        return {"tp": 0, "fp": 0, "fn": 0}

    def update_confusion_matrix(self, pred: Any, target: Any) -> dict[str, Any]:
        """Accumulate class-aware one-to-one detection metrics."""
        predictions = coerce_detection_set(
            pred,
            min_score=self._settings.confidence_threshold,
        )
        targets = coerce_detection_set(target, default_score=1.0)
        matches = match_detection_sets(
            predictions,
            targets,
            iou_threshold=self._settings.match_iou_threshold,
            class_aware=True,
        )

        increments: dict[int, dict[str, int]] = {}
        for pred_index, _target_index, _iou in matches.pairs:
            class_id = int(predictions.classes[pred_index])
            increments.setdefault(class_id, self._class_counts_template())["tp"] += 1
        for pred_index in matches.unmatched_predictions:
            class_id = int(predictions.classes[pred_index])
            increments.setdefault(class_id, self._class_counts_template())["fp"] += 1
        for target_index in matches.unmatched_targets:
            class_id = int(targets.classes[target_index])
            increments.setdefault(class_id, self._class_counts_template())["fn"] += 1

        with self._lock:
            self._ensure_open()
            self.confusion_data["updates"] += 1
            for class_id, counts in increments.items():
                stored = self.confusion_data["per_class"].setdefault(
                    class_id,
                    self._class_counts_template(),
                )
                for metric, value in counts.items():
                    stored[metric] += value
                    self.confusion_data["totals"][metric] += value
            return self.get_confusion_summary()

    def get_confusion_summary(self) -> dict[str, Any]:
        with self._lock:
            totals = deepcopy(self.confusion_data["totals"])
            total_metrics = precision_recall_f1(
                totals["tp"],
                totals["fp"],
                totals["fn"],
            )
            per_class: dict[int, dict[str, Any]] = {}
            for class_id, counts in self.confusion_data["per_class"].items():
                precision, recall, f1 = precision_recall_f1(
                    counts["tp"],
                    counts["fp"],
                    counts["fn"],
                )
                per_class[class_id] = {
                    **deepcopy(counts),
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                }
            return {
                "updates": self.confusion_data["updates"],
                "totals": {
                    **totals,
                    "precision": total_metrics[0],
                    "recall": total_metrics[1],
                    "f1": total_metrics[2],
                },
                "per_class": per_class,
            }

    def reset_confusion_matrix(self) -> None:
        with self._lock:
            self.confusion_data = {
                "updates": 0,
                "totals": {"tp": 0, "fp": 0, "fn": 0},
                "per_class": {},
            }

    def get_statistics(self) -> dict[str, Any]:
        with self._lock:
            average_seconds = (
                self._comparison_seconds / self._comparison_count
                if self._comparison_count
                else 0.0
            )
            return {
                "comparison_count": self._comparison_count,
                "comparison_failures": self._comparison_failures,
                "average_comparison_seconds": average_seconds,
                "history": deepcopy(list(self._comparison_history)),
                "closed": self._closed,
            }

    def close(self) -> None:
        with self._inference_lock:
            with self._lock:
                if self._closed:
                    return
                self._closed = True
                model_int8 = self.model_int8
                model_fp32 = self.model_fp32
                self.model_int8 = None
                self.model_fp32 = None
            errors: list[Exception] = []
            for model in (model_int8, model_fp32):
                try:
                    self._close_model(model)
                except Exception as exc:
                    errors.append(exc)
            if errors:
                raise RuntimeError(f"failed to close {len(errors)} confusion diagnoser model(s)") from errors[0]

    def __enter__(self) -> "ConfusionDiagnoser":
        self._ensure_open()
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()


__all__ = ["ConfusionDiagnoser", "ModelLoader"]
