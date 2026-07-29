"""Validated configuration for active-learning workflows."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from yolov8.utils.common.filesystem_retry import FilesystemRetrySettings


_PREFIX = "active_learning"
_MISSING = object()


@lru_cache(maxsize=1)
def _project_config() -> Any:
    from yolov8.utils.config_manager import ConfigManager

    return ConfigManager()


def _read(config: Any, name: str) -> Any:
    key = f"{_PREFIX}.{name}"
    for source in (config, _project_config()):
        if source is None:
            continue
        try:
            value = source.get(key, _MISSING)
        except Exception:
            continue
        if value is not _MISSING and value is not None:
            return value
    raise ValueError(f"缺少主动学习配置: {key}")


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是大于等于 {minimum} 的整数")
    try:
        normalized = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是大于等于 {minimum} 的整数") from exc
    if normalized != value or normalized < minimum:
        raise ValueError(f"{name} 必须是大于等于 {minimum} 的整数")
    return normalized


def _number(
    value: Any,
    name: str,
    minimum: float = 0.0,
    maximum: float = float("inf"),
    *,
    minimum_inclusive: bool = True,
) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是有限数值")
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是有限数值") from exc
    minimum_ok = normalized >= minimum if minimum_inclusive else normalized > minimum
    if not math.isfinite(normalized) or not minimum_ok or normalized > maximum:
        left = "[" if minimum_inclusive else "("
        raise ValueError(f"{name} 必须位于 {left}{minimum}, {maximum}]")
    return normalized


def _boolean(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "yes", "1", "on"}:
            return True
        if normalized in {"false", "no", "0", "off"}:
            return False
    raise ValueError(f"{name} 必须是布尔值")


def _string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} 必须是非空字符串")
    return value.strip()


def _number_tuple(value: Any, name: str, length: int) -> tuple[float, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} 必须是长度为 {length} 的数值列表")
    normalized = tuple(_number(item, name, -float("inf")) for item in value)
    if len(normalized) != length:
        raise ValueError(f"{name} 必须是长度为 {length} 的数值列表")
    return normalized


@dataclass(frozen=True)
class ActiveLearningSettings:
    """Configuration shared by sampling, labeling, and flywheel integration."""

    budget: int
    report_dir: Path
    conf_low: float
    conf_high: float
    inference_conf: float
    inference_device: str
    no_detection_uncertainty: float
    include_no_detections: bool
    recursive_scan: bool
    random_seed: int
    max_reported_failures: int
    feature_grid_size: int
    feature_histogram_bins: int
    hybrid_uncertainty_weight: float
    hybrid_diversity_weight: float
    hybrid_representativeness_weight: float
    max_candidates_per_round: int
    ui_max_budget: int
    ui_max_display_paths: int
    classification_input_size: int
    classification_device: str
    classification_mean: tuple[float, ...]
    classification_std: tuple[float, ...]
    entropy_epsilon: float
    retrain_epochs: int
    retrain_learning_rate: float
    pseudo_conf_threshold: float
    min_box_area: int
    pseudo_label_ignore_edge_margin: int
    pseudo_label_image_size: int
    commit_allow_overwrite: bool
    commit_retry_attempts: int
    commit_retry_delay_seconds: float
    finetune_threshold: int
    enable_vlm_verify: bool

    @classmethod
    def from_config(cls, config: Any = None) -> "ActiveLearningSettings":
        conf_low = _number(_read(config, "conf_low"), "conf_low", 0.0, 1.0)
        conf_high = _number(_read(config, "conf_high"), "conf_high", 0.0, 1.0)
        if conf_low > conf_high:
            raise ValueError("conf_low 不能大于 conf_high")

        uncertainty_weight = _number(
            _read(config, "hybrid.uncertainty_weight"),
            "hybrid.uncertainty_weight",
        )
        diversity_weight = _number(
            _read(config, "hybrid.diversity_weight"),
            "hybrid.diversity_weight",
        )
        representativeness_weight = _number(
            _read(config, "hybrid.representativeness_weight"),
            "hybrid.representativeness_weight",
        )
        if uncertainty_weight + diversity_weight <= 0:
            raise ValueError("不确定性与多样性权重之和必须大于 0")
        if (
            uncertainty_weight
            + diversity_weight
            + representativeness_weight
            <= 0
        ):
            raise ValueError("混合采样权重之和必须大于 0")

        std = _number_tuple(
            _read(config, "classification.normalization_std"),
            "classification.normalization_std",
            3,
        )
        if any(value <= 0 for value in std):
            raise ValueError("classification.normalization_std 必须全部大于 0")

        return cls(
            budget=_integer(_read(config, "budget"), "budget", 1),
            report_dir=Path(_string(_read(config, "report_dir"), "report_dir")),
            conf_low=conf_low,
            conf_high=conf_high,
            inference_conf=_number(
                _read(config, "inference_conf"),
                "inference_conf",
                0.0,
                1.0,
            ),
            inference_device=_string(
                _read(config, "device"),
                "device",
            ),
            no_detection_uncertainty=_number(
                _read(config, "no_detection_uncertainty"),
                "no_detection_uncertainty",
                0.0,
                1.0,
            ),
            include_no_detections=_boolean(
                _read(config, "include_no_detections"),
                "include_no_detections",
            ),
            recursive_scan=_boolean(
                _read(config, "recursive_scan"),
                "recursive_scan",
            ),
            random_seed=_integer(_read(config, "random_seed"), "random_seed"),
            max_reported_failures=_integer(
                _read(config, "max_reported_failures"),
                "max_reported_failures",
                1,
            ),
            feature_grid_size=_integer(
                _read(config, "diversity.feature_grid_size"),
                "diversity.feature_grid_size",
                2,
            ),
            feature_histogram_bins=_integer(
                _read(config, "diversity.histogram_bins"),
                "diversity.histogram_bins",
                2,
            ),
            hybrid_uncertainty_weight=uncertainty_weight,
            hybrid_diversity_weight=diversity_weight,
            hybrid_representativeness_weight=representativeness_weight,
            max_candidates_per_round=_integer(
                _read(config, "system.max_candidates_per_round"),
                "system.max_candidates_per_round",
                1,
            ),
            ui_max_budget=_integer(
                _read(config, "ui.max_budget"),
                "ui.max_budget",
                1,
            ),
            ui_max_display_paths=_integer(
                _read(config, "ui.max_display_paths"),
                "ui.max_display_paths",
                1,
            ),
            classification_input_size=_integer(
                _read(config, "classification.input_size"),
                "classification.input_size",
                1,
            ),
            classification_device=_string(
                _read(config, "classification.device"),
                "classification.device",
            ),
            classification_mean=_number_tuple(
                _read(config, "classification.normalization_mean"),
                "classification.normalization_mean",
                3,
            ),
            classification_std=std,
            entropy_epsilon=_number(
                _read(config, "entropy_epsilon"),
                "entropy_epsilon",
                0.0,
                1.0,
                minimum_inclusive=False,
            ),
            retrain_epochs=_integer(
                _read(config, "system.retrain_epochs"),
                "system.retrain_epochs",
                1,
            ),
            retrain_learning_rate=_number(
                _read(config, "system.retrain_learning_rate"),
                "system.retrain_learning_rate",
                0.0,
                minimum_inclusive=False,
            ),
            pseudo_conf_threshold=_number(
                _read(config, "pseudo_conf_threshold"),
                "pseudo_conf_threshold",
                0.0,
                1.0,
            ),
            min_box_area=_integer(
                _read(config, "min_box_area"),
                "min_box_area",
            ),
            pseudo_label_ignore_edge_margin=_integer(
                _read(config, "pseudo_label.ignore_edge_margin"),
                "pseudo_label.ignore_edge_margin",
            ),
            pseudo_label_image_size=_integer(
                _read(config, "pseudo_label.image_size"),
                "pseudo_label.image_size",
                1,
            ),
            commit_allow_overwrite=_boolean(
                _read(config, "commit.allow_overwrite"),
                "commit.allow_overwrite",
            ),
            commit_retry_attempts=_integer(
                _read(config, "commit.retry_attempts"),
                "commit.retry_attempts",
                1,
            ),
            commit_retry_delay_seconds=_number(
                _read(config, "commit.retry_delay_seconds"),
                "commit.retry_delay_seconds",
                0.0,
                60.0,
            ),
            finetune_threshold=_integer(
                _read(config, "finetune_threshold"),
                "finetune_threshold",
                1,
            ),
            enable_vlm_verify=_boolean(
                _read(config, "enable_vlm_verify"),
                "enable_vlm_verify",
            ),
        )

    @property
    def commit_retry_policy(self) -> FilesystemRetrySettings:
        return FilesystemRetrySettings(
            attempts=self.commit_retry_attempts,
            delay_seconds=self.commit_retry_delay_seconds,
        )

    @property
    def normalized_hybrid_weights(self) -> tuple[float, float]:
        total = self.hybrid_uncertainty_weight + self.hybrid_diversity_weight
        if total <= 0:
            raise ValueError("不确定性与多样性权重之和必须大于 0")
        return (
            self.hybrid_uncertainty_weight / total,
            self.hybrid_diversity_weight / total,
        )

    @property
    def normalized_selector_weights(self) -> tuple[float, float, float]:
        total = (
            self.hybrid_uncertainty_weight
            + self.hybrid_diversity_weight
            + self.hybrid_representativeness_weight
        )
        return (
            self.hybrid_uncertainty_weight / total,
            self.hybrid_diversity_weight / total,
            self.hybrid_representativeness_weight / total,
        )


__all__ = ["ActiveLearningSettings"]
