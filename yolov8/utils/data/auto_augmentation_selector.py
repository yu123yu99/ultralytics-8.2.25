"""Configuration-driven augmentation recommendations from dataset quality evidence."""

from __future__ import annotations

import copy
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any, Optional

from yolov8.utils.data.auto_augmentation_selector_config import (
    AutoAugmentationSelectorSettings,
)
from yolov8.utils.data.image_extensions import iter_image_files


QualityCheckerFactory = Callable[..., Any]


@dataclass(frozen=True, slots=True)
class AugmentationStrategy:
    """A deterministic augmentation recommendation."""

    name: str
    parameters: dict[str, Any]
    score: float = 0.0


class AutoAugmentationSelector:
    """Select augmentation strategies from normalized dataset quality evidence."""

    def __init__(
        self,
        logger: Optional[logging.Logger] = None,
        *,
        config: Any = None,
        quality_checker_factory: QualityCheckerFactory | None = None,
    ) -> None:
        self.logger = logger if logger is not None else logging.getLogger(__name__)
        self.settings = AutoAugmentationSelectorSettings.from_config(config)
        self._config = config
        self._quality_checker_factory = (
            quality_checker_factory or self._default_quality_checker_factory
        )
        self._state_lock = RLock()
        self._selections_run = 0
        self._selections_failed = 0
        self._last_selection_report: dict[str, Any] = {}

    def select_strategy(
        self,
        images_dir: str | Path,
        labels_dir: str | Path,
        sample_size: int | None = None,
    ) -> list[AugmentationStrategy]:
        """Return ranked strategies after checking a bounded image sample."""

        images_path = self._directory(images_dir, "images_dir")
        labels_path = self._directory(labels_dir, "labels_dir")
        selected_sample_size = self._sample_size(sample_size)
        image_files = iter_image_files(images_path, config=self._config)
        if not image_files:
            raise ValueError(f"No configured image files found in {images_path}")
        sample_ratio = min(1.0, selected_sample_size / len(image_files))

        self.logger.info(
            "Analyzing dataset augmentation evidence: images=%d sample=%d ratio=%.4f",
            len(image_files),
            min(selected_sample_size, len(image_files)),
            sample_ratio,
        )
        checker = self._quality_checker_factory(
            str(images_path),
            str(labels_path),
            logger=self.logger,
        )
        try:
            quality_result = checker.check_dataset_quality(
                sample_ratio=sample_ratio,
                sample_method=self.settings.sample_method,
                parallel=self.settings.parallel_quality_check,
                max_workers=self.settings.max_workers,
            )
        except Exception as exc:
            self._record_failure(
                images_path,
                labels_path,
                image_count=len(image_files),
                sample_ratio=sample_ratio,
                error=exc,
            )
            self.logger.exception("Dataset quality analysis failed")
            raise RuntimeError("Dataset quality analysis failed") from exc

        if not isinstance(quality_result, Mapping):
            error = ValueError("Dataset quality checker must return a mapping")
            self._record_failure(
                images_path,
                labels_path,
                image_count=len(image_files),
                sample_ratio=sample_ratio,
                error=error,
            )
            raise error

        strategies, evidence = self._recommend(quality_result)
        report = {
            "status": "completed",
            "images_dir": str(images_path),
            "labels_dir": str(labels_path),
            "image_count": len(image_files),
            "requested_sample_size": selected_sample_size,
            "checked_sample_size": min(selected_sample_size, len(image_files)),
            "sample_ratio": sample_ratio,
            **evidence,
            "strategies": [strategy.name for strategy in strategies],
        }
        with self._state_lock:
            self._selections_run += 1
            self._last_selection_report = report
        self.logger.info(
            "Recommended %d augmentation strategies: %s",
            len(strategies),
            ", ".join(strategy.name for strategy in strategies),
        )
        return strategies

    def _recommend(
        self,
        quality_result: Mapping[str, Any],
    ) -> tuple[list[AugmentationStrategy], dict[str, Any]]:
        checks = self._mapping(quality_result.get("checks"))
        distribution = self._mapping(checks.get("distribution"))
        images = self._mapping(checks.get("images"))

        imbalance_ratio = self._finite_number(distribution.get("imbalance_ratio"))
        legacy_distribution = self._mapping(quality_result.get("class_distribution"))
        legacy_imbalance_score = self._finite_number(
            legacy_distribution.get("imbalance_score")
        )
        missing_class_detected = False
        if imbalance_ratio is None:
            imbalance_ratio, missing_class_detected = self._derive_imbalance_ratio(
                quality_result
            )

        legacy_image_quality = self._mapping(quality_result.get("image_quality"))
        image_quality_score = self._finite_number(
            legacy_image_quality.get("average_score")
        )
        image_issue_ratio = self._image_issue_ratio(images)

        imbalance_detected = (
            missing_class_detected
            or (
                imbalance_ratio is not None
                and imbalance_ratio > self.settings.imbalance_ratio_threshold
            )
        ) or (
            legacy_imbalance_score is not None
            and legacy_imbalance_score
            > self.settings.legacy_imbalance_score_threshold
        )
        low_quality_detected = (
            image_quality_score is not None
            and image_quality_score < self.settings.low_quality_score_threshold
        ) or (
            image_issue_ratio is not None
            and image_issue_ratio > self.settings.quality_issue_ratio_threshold
        )

        strategies: list[AugmentationStrategy] = []
        if imbalance_detected:
            strategies.append(
                AugmentationStrategy(
                    name="class_balance",
                    parameters={
                        "weighted_sampling": self.settings.weighted_sampling,
                    },
                    score=self.settings.class_balance_score,
                )
            )
        if low_quality_detected:
            strategies.append(
                AugmentationStrategy(
                    name="quality_enhancement",
                    parameters={
                        "brightness": self.settings.brightness_delta,
                        "contrast": self.settings.contrast_delta,
                    },
                    score=self.settings.quality_enhancement_score,
                )
            )
        strategies.append(
            AugmentationStrategy(
                name="basic_augmentation",
                parameters={
                    "flip": self.settings.flip_probability,
                    "rotate": self.settings.rotation_degrees,
                    "scale": self.settings.scale_delta,
                },
                score=self.settings.basic_augmentation_score,
            )
        )
        strategies.sort(key=lambda strategy: (-strategy.score, strategy.name))
        return strategies, {
            "imbalance_ratio": imbalance_ratio,
            "legacy_imbalance_score": legacy_imbalance_score,
            "missing_class_detected": missing_class_detected,
            "image_quality_score": image_quality_score,
            "image_issue_ratio": image_issue_ratio,
            "imbalance_detected": imbalance_detected,
            "low_quality_detected": low_quality_detected,
        }

    def _record_failure(
        self,
        images_path: Path,
        labels_path: Path,
        *,
        image_count: int,
        sample_ratio: float,
        error: Exception,
    ) -> None:
        with self._state_lock:
            self._selections_run += 1
            self._selections_failed += 1
            self._last_selection_report = {
                "status": "failed",
                "images_dir": str(images_path),
                "labels_dir": str(labels_path),
                "image_count": image_count,
                "sample_ratio": sample_ratio,
                "error_type": type(error).__name__,
                "error": str(error),
            }

    def get_last_selection_report(self) -> dict[str, Any]:
        """Return an isolated snapshot of the most recent selection."""

        with self._state_lock:
            return copy.deepcopy(self._last_selection_report)

    def get_statistics(self) -> dict[str, int]:
        """Return process-local selection counters."""

        with self._state_lock:
            return {
                "selections_run": self._selections_run,
                "selections_failed": self._selections_failed,
            }

    def _sample_size(self, value: int | None) -> int:
        candidate = self.settings.sample_size if value is None else value
        if isinstance(candidate, bool) or not isinstance(candidate, int) or candidate <= 0:
            raise ValueError("sample_size must be a positive integer or None")
        return candidate

    @staticmethod
    def _directory(value: str | Path, name: str) -> Path:
        if not isinstance(value, (str, Path)):
            raise TypeError(f"{name} must be a path")
        path = Path(value).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"{name} does not exist: {path}")
        if not path.is_dir():
            raise NotADirectoryError(f"{name} is not a directory: {path}")
        return path

    @staticmethod
    def _mapping(value: Any) -> Mapping[str, Any]:
        return value if isinstance(value, Mapping) else {}

    @staticmethod
    def _finite_number(value: Any) -> float | None:
        if isinstance(value, bool):
            return None
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return number if math.isfinite(number) else None

    @classmethod
    def _derive_imbalance_ratio(
        cls,
        quality_result: Mapping[str, Any],
    ) -> tuple[float | None, bool]:
        statistics = cls._mapping(quality_result.get("statistics"))
        distribution = cls._mapping(statistics.get("class_distribution"))
        counts: list[float] = []
        for value in distribution.values():
            raw_count = value.get("count") if isinstance(value, Mapping) else value
            count = cls._finite_number(raw_count)
            if count is not None and count >= 0:
                counts.append(count)
        positive_counts = [count for count in counts if count > 0]
        if not positive_counts:
            return None, False
        if len(positive_counts) != len(counts):
            return None, True
        return max(positive_counts) / min(positive_counts), False

    @classmethod
    def _image_issue_ratio(cls, images: Mapping[str, Any]) -> float | None:
        checked = cls._finite_number(images.get("checked_images"))
        if checked is None or checked <= 0:
            return None
        corrupted = cls._nonnegative_metric(images.get("corrupted_images"))
        invalid_format = cls._nonnegative_metric(images.get("invalid_format"))
        warnings = images.get("warnings")
        warning_count = (
            len(warnings)
            if isinstance(warnings, Sequence)
            and not isinstance(warnings, (str, bytes, bytearray))
            else 0
        )
        return min(1.0, (corrupted + invalid_format + warning_count) / checked)

    @classmethod
    def _nonnegative_metric(cls, value: Any) -> float:
        metric = cls._finite_number(value)
        return max(0.0, metric) if metric is not None else 0.0

    @staticmethod
    def _default_quality_checker_factory(*args: Any, **kwargs: Any) -> Any:
        from yolov8.data.quality_checker import DatasetQualityChecker

        return DatasetQualityChecker(*args, **kwargs)


def create_auto_augmentation_selector(
    logger: Optional[logging.Logger] = None,
    *,
    config: Any = None,
    quality_checker_factory: QualityCheckerFactory | None = None,
) -> AutoAugmentationSelector:
    """Create a validated auto-augmentation selector."""

    return AutoAugmentationSelector(
        logger=logger,
        config=config,
        quality_checker_factory=quality_checker_factory,
    )


__all__ = [
    "AugmentationStrategy",
    "AutoAugmentationSelector",
    "QualityCheckerFactory",
    "create_auto_augmentation_selector",
]
