"""Compatibility selector backed by the canonical active-learning evidence core."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from yolov8.utils.ai.active_learning_config import ActiveLearningSettings
from yolov8.utils.ai.active_learning_evidence import (
    confidences_from_detection_results,
    detection_evidence,
    distance_to_reference,
    extract_visual_feature,
    farthest_first_selection,
)
from yolov8.utils.common.file import atomic_write
from yolov8.utils.data.image_extensions import iter_image_files
from yolov8.core.raw_inference_runtime import (
    RawInferenceRuntime,
    load_raw_inference_runtime,
)


@dataclass
class SampleScore:
    image_path: str
    score: float
    uncertainty: float
    diversity: float
    representativeness: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ActiveLearningConfig:
    strategy: str
    num_samples: int
    uncertainty_threshold: Optional[float] = None
    diversity_weight: Optional[float] = None
    uncertainty_weight: Optional[float] = None
    representativeness_weight: Optional[float] = None


class ActiveLearningSelector:
    """Select from an explicit pool without maintaining a second scoring algorithm."""

    _STRATEGIES = {"uncertainty", "diversity", "representative", "hybrid"}

    def __init__(
        self,
        model_path: str | None = None,
        logger: Optional[logging.Logger] = None,
        *,
        cfg: Any = None,
        model: Any = None,
        runtime_factory: Callable[..., RawInferenceRuntime] = RawInferenceRuntime,
    ) -> None:
        if model_path is not None and (
            not isinstance(model_path, str) or not model_path.strip()
        ):
            raise ValueError("model_path 必须是非空字符串或 None")
        self.logger = logger or logging.getLogger(__name__)
        self.model_path = model_path.strip() if model_path is not None else None
        self._requested_model_path = model_path
        self.cfg = cfg
        self.settings = ActiveLearningSettings.from_config(cfg)
        self.model = model
        self._runtime_factory = runtime_factory
        self._runtime: RawInferenceRuntime | None = None
        self.images_root: Optional[Path] = None
        self.labels_root: Optional[Path] = None
        self.labeled_samples: list[str] = []
        self.unlabeled_pool: list[str] = []
        self.sample_features: dict[str, np.ndarray] = {}
        self.last_failures: list[dict[str, str]] = []
        self._total_selections = 0
        self._total_rounds = 0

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
        self.logger.info("模型已加载: %s", self.model_path)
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

    def __enter__(self) -> "ActiveLearningSelector":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def initialize_pool(
        self,
        images_dir: str,
        labels_dir: Optional[str] = None,
    ) -> None:
        """Reset and classify the pool using collision-safe relative label paths."""
        images_root = Path(images_dir)
        labels_root = Path(labels_dir) if labels_dir else None
        image_files = iter_image_files(
            images_root,
            recursive=self.settings.recursive_scan,
            config=self.cfg,
        )

        self.images_root = images_root
        self.labels_root = labels_root
        self.labeled_samples = []
        self.unlabeled_pool = []
        self.sample_features.clear()
        self.last_failures = []

        for image_path in image_files:
            if labels_root is None:
                self.unlabeled_pool.append(str(image_path))
                continue
            relative_label = image_path.relative_to(images_root).with_suffix(".txt")
            if (labels_root / relative_label).is_file():
                self.labeled_samples.append(str(image_path))
            else:
                self.unlabeled_pool.append(str(image_path))
        self.logger.info(
            "样本池初始化完成: %d 已标注, %d 未标注",
            len(self.labeled_samples),
            len(self.unlabeled_pool),
        )

    @staticmethod
    def _validated_count(value: Any) -> int:
        if isinstance(value, bool):
            raise ValueError("num_samples 必须是正整数")
        try:
            normalized = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("num_samples 必须是正整数") from exc
        if normalized != value or normalized <= 0:
            raise ValueError("num_samples 必须是正整数")
        return normalized

    @staticmethod
    def _validated_weights(values: tuple[Any, Any, Any]) -> tuple[float, float, float]:
        normalized = []
        for value in values:
            if isinstance(value, bool):
                raise ValueError("主动学习权重必须是非负有限数")
            number = float(value)
            if not math.isfinite(number) or number < 0:
                raise ValueError("主动学习权重必须是非负有限数")
            normalized.append(number)
        total = sum(normalized)
        if total <= 0:
            raise ValueError("主动学习权重之和必须大于 0")
        return tuple(value / total for value in normalized)

    def _resolved_weights(
        self,
        uncertainty_weight: Optional[float],
        diversity_weight: Optional[float],
        representativeness_weight: Optional[float],
    ) -> tuple[float, float, float]:
        configured = self.settings.normalized_selector_weights
        return self._validated_weights(
            (
                configured[0] if uncertainty_weight is None else uncertainty_weight,
                configured[1] if diversity_weight is None else diversity_weight,
                (
                    configured[2]
                    if representativeness_weight is None
                    else representativeness_weight
                ),
            )
        )

    def _get_image_feature(self, image_path: str) -> np.ndarray:
        cached = self.sample_features.get(image_path)
        if cached is not None:
            return cached
        feature = extract_visual_feature(
            image_path,
            grid_size=self.settings.feature_grid_size,
            histogram_bins=self.settings.feature_histogram_bins,
            image_reader=cv2.imread,
        )
        self.sample_features[image_path] = feature
        return feature

    def _feature_records(
        self,
        paths: list[str],
        stage: str,
    ) -> tuple[list[str], np.ndarray, list[dict[str, str]]]:
        valid_paths: list[str] = []
        features: list[np.ndarray] = []
        failures: list[dict[str, str]] = []
        for path in paths:
            try:
                features.append(self._get_image_feature(path))
                valid_paths.append(path)
            except Exception as exc:
                failures.append(
                    {"path": path, "stage": stage, "error": str(exc)}
                )
        if not features:
            return valid_paths, np.empty((0, 0), dtype=np.float32), failures
        return valid_paths, np.vstack(features), failures

    def _uncertainty_records(
        self,
        paths: list[str],
    ) -> tuple[dict[str, float], list[dict[str, str]]]:
        model = self._load_model()
        scores: dict[str, float] = {}
        failures: list[dict[str, str]] = []
        for path in paths:
            try:
                results = model.predict(path, **self._prediction_kwargs())
                evidence = detection_evidence(
                    confidences_from_detection_results(results),
                    no_detection_uncertainty=self.settings.no_detection_uncertainty,
                    epsilon=self.settings.entropy_epsilon,
                )
                if (
                    evidence.detection_count == 0
                    and not self.settings.include_no_detections
                ):
                    continue
                scores[path] = evidence.uncertainty
            except Exception as exc:
                failures.append(
                    {"path": path, "stage": "prediction", "error": str(exc)}
                )
        return scores, failures

    @staticmethod
    def _representativeness(features: np.ndarray) -> np.ndarray:
        if len(features) == 0:
            return np.empty(0, dtype=np.float32)
        distances = distance_to_reference(features, None)
        return 1.0 - np.clip(distances / 2.0, 0.0, 1.0)

    def _reference_features(self) -> tuple[np.ndarray | None, list[dict[str, str]]]:
        _, features, failures = self._feature_records(
            self.labeled_samples,
            "reference_feature",
        )
        return (features if len(features) else None), failures

    def select_samples(
        self,
        num_samples: int,
        strategy: str = "hybrid",
        uncertainty_weight: Optional[float] = None,
        diversity_weight: Optional[float] = None,
        representativeness_weight: Optional[float] = None,
    ) -> list[SampleScore]:
        """Select samples and expose only scores backed by successful evidence."""
        count = self._validated_count(num_samples)
        normalized_strategy = str(strategy).strip().lower()
        if normalized_strategy not in self._STRATEGIES:
            raise ValueError(f"不支持的主动学习策略: {strategy}")
        if not self.unlabeled_pool:
            return []

        feature_paths, features, feature_failures = self._feature_records(
            self.unlabeled_pool,
            "candidate_feature",
        )
        path_to_index = {path: index for index, path in enumerate(feature_paths)}
        representativeness = self._representativeness(features)
        reference, reference_failures = self._reference_features()
        uncertainty: dict[str, float] = {}
        prediction_failures: list[dict[str, str]] = []
        if normalized_strategy in {"uncertainty", "hybrid"}:
            uncertainty, prediction_failures = self._uncertainty_records(
                self.unlabeled_pool
            )

        failures = feature_failures + reference_failures + prediction_failures
        self.last_failures = failures[: self.settings.max_reported_failures]
        selected: list[SampleScore] = []

        if normalized_strategy == "uncertainty":
            ordered = sorted(
                uncertainty,
                key=lambda path: (-uncertainty[path], path),
            )[:count]
            for path in ordered:
                feature_index = path_to_index.get(path)
                representative_score = (
                    float(representativeness[feature_index])
                    if feature_index is not None
                    else 0.0
                )
                selected.append(
                    SampleScore(
                        image_path=path,
                        score=uncertainty[path],
                        uncertainty=uncertainty[path],
                        diversity=0.0,
                        representativeness=representative_score,
                        metadata={"strategy": normalized_strategy},
                    )
                )
        elif normalized_strategy in {"diversity", "representative"}:
            if normalized_strategy == "diversity":
                choices = farthest_first_selection(
                    features,
                    budget=count,
                    reference_features=reference,
                )
            else:
                order = np.argsort(-representativeness, kind="stable")[:count]
                choices = [
                    (
                        int(index),
                        float(representativeness[index]),
                        0.0,
                    )
                    for index in order
                ]
            for index, joint_score, diversity_score in choices:
                representative_score = float(representativeness[index])
                selected.append(
                    SampleScore(
                        image_path=feature_paths[index],
                        score=joint_score,
                        uncertainty=0.0,
                        diversity=diversity_score,
                        representativeness=representative_score,
                        metadata={"strategy": normalized_strategy},
                    )
                )
        else:
            weights = self._resolved_weights(
                uncertainty_weight,
                diversity_weight,
                representativeness_weight,
            )
            common_paths = [
                path for path in feature_paths if path in uncertainty
            ]
            common_indices = np.asarray(
                [path_to_index[path] for path in common_paths],
                dtype=np.int64,
            )
            common_features = features[common_indices]
            common_representativeness = representativeness[common_indices]
            common_uncertainty = np.asarray(
                [uncertainty[path] for path in common_paths],
                dtype=np.float32,
            )
            non_diversity_weight = weights[0] + weights[2]
            if non_diversity_weight > 0:
                base_scores = (
                    common_uncertainty * weights[0]
                    + common_representativeness * weights[2]
                ) / non_diversity_weight
            else:
                base_scores = np.zeros(len(common_paths), dtype=np.float32)
            choices = farthest_first_selection(
                common_features,
                budget=count,
                reference_features=reference,
                base_scores=base_scores,
                base_weight=non_diversity_weight,
                diversity_weight=weights[1],
            )
            for index, joint_score, diversity_score in choices:
                selected.append(
                    SampleScore(
                        image_path=common_paths[index],
                        score=joint_score,
                        uncertainty=float(common_uncertainty[index]),
                        diversity=diversity_score,
                        representativeness=float(
                            common_representativeness[index]
                        ),
                        metadata={
                            "strategy": normalized_strategy,
                            "weights": {
                                "uncertainty": weights[0],
                                "diversity": weights[1],
                                "representativeness": weights[2],
                            },
                        },
                    )
                )

        self._total_selections += len(selected)
        self._total_rounds += 1
        return selected

    def update_labeled_samples(self, image_paths: list[str]) -> None:
        known = set(self.labeled_samples) | set(self.unlabeled_pool)
        unknown = [path for path in image_paths if path not in known]
        if unknown:
            raise ValueError(f"不能更新未知样本: {unknown}")
        for image_path in dict.fromkeys(image_paths):
            if image_path in self.unlabeled_pool:
                self.unlabeled_pool.remove(image_path)
            if image_path not in self.labeled_samples:
                self.labeled_samples.append(image_path)

    def get_statistics(self) -> dict[str, Any]:
        total = len(self.labeled_samples) + len(self.unlabeled_pool)
        return {
            "total_selections": self._total_selections,
            "total_rounds": self._total_rounds,
            "labeled_samples_count": len(self.labeled_samples),
            "unlabeled_pool_count": len(self.unlabeled_pool),
            "labeling_progress": (
                len(self.labeled_samples) / total * 100.0 if total else 0.0
            ),
            "last_failure_count": len(self.last_failures),
        }

    def export_selection_report(
        self,
        selected_samples: list[SampleScore],
        output_path: str,
    ) -> None:
        data = {
            "selection_round": self._total_rounds,
            "num_selected": len(selected_samples),
            "samples": [
                {
                    "image_path": sample.image_path,
                    "score": sample.score,
                    "uncertainty": sample.uncertainty,
                    "diversity": sample.diversity,
                    "representativeness": sample.representativeness,
                    "metadata": sample.metadata,
                }
                for sample in selected_samples
            ],
            "failures": self.last_failures,
            "statistics": self.get_statistics(),
        }
        target = Path(output_path)
        payload = json.dumps(data, indent=2, ensure_ascii=False)
        if not atomic_write(target, payload + "\n", encoding="utf-8"):
            raise OSError(f"无法原子写入选择报告: {target}")


def create_active_learning_selector(
    model_path: str | None = None,
    logger: Optional[logging.Logger] = None,
) -> ActiveLearningSelector:
    return ActiveLearningSelector(model_path, logger)


__all__ = [
    "ActiveLearningConfig",
    "ActiveLearningSelector",
    "SampleScore",
    "create_active_learning_selector",
]
