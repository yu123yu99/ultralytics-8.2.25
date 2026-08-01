"""Evidence-backed active-learning sampler for object-detection datasets."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from yolov8.utils.ai.active_learning_config import ActiveLearningSettings
from yolov8.utils.ai.active_learning_evidence import (
    confidences_from_detection_results,
    detection_evidence,
    extract_visual_feature,
    farthest_first_selection,
)
from yolov8.utils.data.image_extensions import iter_image_files
from yolov8.core.raw_inference_runtime import (
    RawInferenceRuntime,
    load_raw_inference_runtime,
)


class ActiveSampler:
    """Select uncertain, diverse, or jointly valuable images with audit evidence."""

    def __init__(
        self,
        images_dir: str,
        cfg: Any = None,
        model: Any = None,
        *,
        model_path: str | None = None,
        runtime_factory: Callable[..., RawInferenceRuntime] = RawInferenceRuntime,
    ):
        from yolov8.utils.config_manager import ConfigManager

        self.images_dir = Path(images_dir)
        self.cfg = cfg or ConfigManager()
        self.settings = ActiveLearningSettings.from_config(self.cfg)
        self.model = model
        self.model_path = (
            str(model_path).strip() if model_path is not None else None
        )
        self._requested_model_path = model_path
        self._runtime_factory = runtime_factory
        self._runtime: RawInferenceRuntime | None = None
        self.logger = logging.getLogger(self.__class__.__name__)

    @staticmethod
    def _normalize_budget(budget: int) -> int:
        try:
            value = float(budget)
        except (OverflowError, TypeError, ValueError):
            return 0
        if not math.isfinite(value):
            return 0
        return max(0, int(value))

    @staticmethod
    def _finite_conf(value: Any, default: float) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return default
        return number if math.isfinite(number) else default

    def _candidate_image_paths(self) -> list[Path]:
        return iter_image_files(
            self.images_dir,
            recursive=self.settings.recursive_scan,
            config=self.cfg,
        )

    @staticmethod
    def _empty_result(strategy: str, score_key: str = "scores") -> dict[str, Any]:
        return {"sampled_paths": [], score_key: [], "strategy": strategy}

    def _failure_result(
        self,
        strategy: str,
        *,
        candidates: list[Path],
        stage: str,
        error: Exception | str,
        score_key: str = "scores",
    ) -> dict[str, Any]:
        message = str(error)
        self.logger.error("主动学习采样失败 [%s]: %s", stage, message)
        result = self._empty_result(strategy, score_key=score_key)
        result.update(
            {
                "status": "failed",
                "total_candidates": len(candidates),
                "evaluated_count": 0,
                "failed_count": len(candidates),
                "coverage": 0.0,
                "failures": [{"stage": stage, "error": message}],
            }
        )
        if strategy in {"uncertainty", "hybrid"}:
            result["model_path"] = self.model_path
        return result

    def _load_model(self) -> Any:
        if self.model is not None:
            return self.model

        try:
            runtime = load_raw_inference_runtime(
                self._requested_model_path,
                self.cfg,
                runtime_factory=self._runtime_factory,
            )
        except FileNotFoundError as exc:
            missing_path = getattr(exc, "filename", None) or self.model_path
            raise FileNotFoundError(
                f"模型文件不存在: {missing_path}"
            ) from exc
        self._runtime = runtime
        self.model = runtime
        self.model_path = runtime.active_model_path
        return self.model

    def _prediction_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "verbose": False,
            "conf": self.settings.inference_conf,
        }
        if self._runtime is None or self._requested_model_path is not None:
            kwargs["device"] = self.settings.inference_device
        return kwargs

    def close(self) -> None:
        """Release an internally owned inference runtime."""

        if self._runtime is not None:
            self._runtime.release()
            self._runtime = None
            self.model = None

    release = close

    def __enter__(self) -> "ActiveSampler":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def _score_uncertainty(
        self,
        candidate_paths: list[Path],
        model: Any,
        *,
        conf_low: float,
        conf_high: float,
        should_cancel: Callable[[], bool] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
        records: list[dict[str, Any]] = []
        failures: list[dict[str, str]] = []
        for path in candidate_paths:
            if should_cancel is not None and should_cancel():
                break
            try:
                results = model.predict(
                    str(path),
                    **self._prediction_kwargs(),
                )
                evidence = detection_evidence(
                    confidences_from_detection_results(results),
                    no_detection_uncertainty=self.settings.no_detection_uncertainty,
                    epsilon=self.settings.entropy_epsilon,
                )
                no_detection = evidence.detection_count == 0
                records.append(
                    {
                        "path": str(path),
                        "confidence": evidence.confidence,
                        "uncertainty": evidence.uncertainty,
                        "entropy": evidence.entropy,
                        "detection_count": evidence.detection_count,
                        "in_conf_range": (
                            not no_detection
                            and conf_low <= evidence.confidence <= conf_high
                        ),
                        "eligible": (
                            self.settings.include_no_detections or not no_detection
                        ),
                    }
                )
            except Exception as exc:
                failures.append(
                    {
                        "path": str(path),
                        "stage": "prediction",
                        "error": str(exc),
                    }
                )
                self.logger.warning("候选图像推理失败 %s: %s", path, exc)
        return records, failures

    def _result_status(self, evaluated_count: int, failed_count: int) -> str:
        if evaluated_count <= 0:
            return "failed"
        return "partial" if failed_count else "ok"

    def _reported_failures(
        self,
        failures: list[dict[str, str]],
    ) -> list[dict[str, str]]:
        return failures[: self.settings.max_reported_failures]

    def _confidence_range(
        self,
        conf_low: Optional[float],
        conf_high: Optional[float],
    ) -> tuple[float, float]:
        low = self._finite_conf(conf_low, self.settings.conf_low)
        high = self._finite_conf(conf_high, self.settings.conf_high)
        low = max(0.0, min(low, 1.0))
        high = max(0.0, min(high, 1.0))
        return (low, high) if low <= high else (high, low)

    def uncertainty_sampling(
        self,
        budget: int = 50,
        conf_low: Optional[float] = None,
        conf_high: Optional[float] = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Select detector predictions with the greatest measured uncertainty."""
        normalized_budget = self._normalize_budget(budget)
        if normalized_budget <= 0:
            return self._empty_result("uncertainty")

        candidates = self._candidate_image_paths()
        if not candidates:
            return self._empty_result("uncertainty")

        low, high = self._confidence_range(conf_low, conf_high)
        try:
            model = self._load_model()
        except Exception as exc:
            return self._failure_result(
                "uncertainty",
                candidates=candidates,
                stage="model_load",
                error=exc,
            )

        records, failures = self._score_uncertainty(
            candidates,
            model,
            conf_low=low,
            conf_high=high,
            should_cancel=should_cancel,
        )
        eligible = [record for record in records if record["eligible"]]
        eligible.sort(
            key=lambda record: (
                0 if record["in_conf_range"] else 1,
                -record["uncertainty"],
                record["path"],
            )
        )
        selected = eligible[:normalized_budget]
        evaluated_count = len(records)
        failed_count = len(failures)
        return {
            "sampled_paths": [record["path"] for record in selected],
            "scores": [record["uncertainty"] for record in selected],
            "confidences": [record["confidence"] for record in selected],
            "strategy": "uncertainty",
            "status": self._result_status(evaluated_count, failed_count),
            "conf_range": (low, high),
            "model_path": self.model_path,
            "policy": {
                "inference_conf": self.settings.inference_conf,
                "device": self.settings.inference_device,
                "no_detection_uncertainty": (
                    self.settings.no_detection_uncertainty
                ),
                "include_no_detections": self.settings.include_no_detections,
            },
            "total_candidates": len(candidates),
            "evaluated_count": evaluated_count,
            "failed_count": failed_count,
            "coverage": evaluated_count / len(candidates),
            "evidence": selected,
            "failures": self._reported_failures(failures),
        }

    def _extract_feature_records(
        self,
        paths: list[Path],
        *,
        stage: str,
        should_cancel: Callable[[], bool] | None = None,
    ) -> tuple[list[tuple[Path, np.ndarray]], list[dict[str, str]]]:
        records: list[tuple[Path, np.ndarray]] = []
        failures: list[dict[str, str]] = []
        for path in paths:
            if should_cancel is not None and should_cancel():
                break
            try:
                feature = extract_visual_feature(
                    path,
                    grid_size=self.settings.feature_grid_size,
                    histogram_bins=self.settings.feature_histogram_bins,
                    image_reader=cv2.imread,
                )
                records.append((path, feature))
            except Exception as exc:
                failures.append(
                    {"path": str(path), "stage": stage, "error": str(exc)}
                )
                self.logger.warning("候选图像特征提取失败 %s: %s", path, exc)
        return records, failures

    def _reference_features(
        self,
        labeled_images_dir: Optional[str],
        *,
        should_cancel: Callable[[], bool] | None = None,
    ) -> tuple[np.ndarray | None, list[dict[str, str]]]:
        labeled_root = Path(labeled_images_dir) if labeled_images_dir else None
        if labeled_root is None or not labeled_root.is_dir():
            return None, []
        paths = iter_image_files(
            labeled_root,
            recursive=self.settings.recursive_scan,
            config=self.cfg,
        )
        records, failures = self._extract_feature_records(
            paths,
            stage="reference_feature",
            should_cancel=should_cancel,
        )
        if not records:
            return None, failures
        return np.vstack([feature for _, feature in records]), failures

    def diversity_sampling(
        self,
        labeled_images_dir: Optional[str] = None,
        budget: int = 50,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Select deterministic MaxMin coverage samples in visual feature space."""
        normalized_budget = self._normalize_budget(budget)
        if normalized_budget <= 0:
            return self._empty_result("diversity", score_key="diversity_scores")

        candidates = self._candidate_image_paths()
        if not candidates:
            return self._empty_result("diversity", score_key="diversity_scores")

        records, candidate_failures = self._extract_feature_records(
            candidates,
            stage="candidate_feature",
            should_cancel=should_cancel,
        )
        reference, reference_failures = self._reference_features(
            labeled_images_dir,
            should_cancel=should_cancel,
        )
        failures = candidate_failures + reference_failures
        if not records:
            result = self._failure_result(
                "diversity",
                candidates=candidates,
                stage="candidate_feature",
                error="没有候选图像成功提取特征",
                score_key="diversity_scores",
            )
            result["failures"] = self._reported_failures(failures)
            return result

        features = np.vstack([feature for _, feature in records])
        selected = farthest_first_selection(
            features,
            budget=normalized_budget,
            reference_features=reference,
        )
        evidence = [
            {
                "path": str(records[index][0]),
                "diversity": diversity_score,
                "selection_score": joint_score,
            }
            for index, joint_score, diversity_score in selected
        ]
        evaluated_count = len(records)
        return {
            "sampled_paths": [record["path"] for record in evidence],
            "diversity_scores": [record["diversity"] for record in evidence],
            "strategy": "diversity",
            "status": self._result_status(
                evaluated_count,
                len(candidate_failures),
            ),
            "total_candidates": len(candidates),
            "evaluated_count": evaluated_count,
            "failed_count": len(candidate_failures),
            "reference_count": 0 if reference is None else len(reference),
            "reference_failed_count": len(reference_failures),
            "policy": {
                "feature_grid_size": self.settings.feature_grid_size,
                "histogram_bins": self.settings.feature_histogram_bins,
            },
            "coverage": evaluated_count / len(candidates),
            "evidence": evidence,
            "failures": self._reported_failures(failures),
        }

    def hybrid_sampling(
        self,
        labeled_images_dir: Optional[str] = None,
        budget: int = 50,
        conf_low: Optional[float] = None,
        conf_high: Optional[float] = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Jointly optimize detector uncertainty and incremental visual diversity."""
        normalized_budget = self._normalize_budget(budget)
        if normalized_budget <= 0:
            return self._empty_result("hybrid")

        candidates = self._candidate_image_paths()
        if not candidates:
            return self._empty_result("hybrid")

        low, high = self._confidence_range(conf_low, conf_high)
        try:
            model = self._load_model()
        except Exception as exc:
            return self._failure_result(
                "hybrid",
                candidates=candidates,
                stage="model_load",
                error=exc,
            )

        uncertainty_records, prediction_failures = self._score_uncertainty(
            candidates,
            model,
            conf_low=low,
            conf_high=high,
            should_cancel=should_cancel,
        )
        feature_records, feature_failures = self._extract_feature_records(
            candidates,
            stage="candidate_feature",
            should_cancel=should_cancel,
        )
        feature_by_path = {
            str(path): feature for path, feature in feature_records
        }
        common_records = [
            record
            for record in uncertainty_records
            if record["eligible"] and record["path"] in feature_by_path
        ]
        failures = prediction_failures + feature_failures
        if not common_records:
            result = self._failure_result(
                "hybrid",
                candidates=candidates,
                stage="joint_evidence",
                error="没有候选图像同时具备预测证据和有效视觉特征",
            )
            result["failures"] = self._reported_failures(failures)
            return result

        features = np.vstack(
            [feature_by_path[record["path"]] for record in common_records]
        )
        uncertainty_scores = np.asarray(
            [record["uncertainty"] for record in common_records],
            dtype=np.float32,
        )
        reference, reference_failures = self._reference_features(
            labeled_images_dir,
            should_cancel=should_cancel,
        )
        failures.extend(reference_failures)
        uncertainty_weight, diversity_weight = (
            self.settings.normalized_hybrid_weights
        )
        selected = farthest_first_selection(
            features,
            budget=normalized_budget,
            reference_features=reference,
            base_scores=uncertainty_scores,
            base_weight=uncertainty_weight,
            diversity_weight=diversity_weight,
        )
        evidence = []
        for index, joint_score, diversity_score in selected:
            prediction = common_records[index]
            evidence.append(
                {
                    **prediction,
                    "diversity": diversity_score,
                    "selection_score": joint_score,
                }
            )

        evaluated_count = len(common_records)
        failed_candidate_paths = {
            failure["path"]
            for failure in prediction_failures + feature_failures
            if "path" in failure
        }
        return {
            "sampled_paths": [record["path"] for record in evidence],
            "scores": [record["selection_score"] for record in evidence],
            "strategy": "hybrid",
            "status": self._result_status(
                evaluated_count,
                len(failed_candidate_paths),
            ),
            "conf_range": (low, high),
            "model_path": self.model_path,
            "weights": {
                "uncertainty": uncertainty_weight,
                "diversity": diversity_weight,
            },
            "policy": {
                "inference_conf": self.settings.inference_conf,
                "device": self.settings.inference_device,
                "no_detection_uncertainty": (
                    self.settings.no_detection_uncertainty
                ),
                "include_no_detections": self.settings.include_no_detections,
                "feature_grid_size": self.settings.feature_grid_size,
                "histogram_bins": self.settings.feature_histogram_bins,
            },
            "total_candidates": len(candidates),
            "evaluated_count": evaluated_count,
            "failed_count": len(failed_candidate_paths),
            "reference_count": 0 if reference is None else len(reference),
            "reference_failed_count": len(reference_failures),
            "coverage": evaluated_count / len(candidates),
            "evidence": evidence,
            "failures": self._reported_failures(failures),
        }


__all__ = ["ActiveSampler"]
