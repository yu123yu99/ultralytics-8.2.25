"""Validated global settings for model A/B testing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SUPPORTED_SUCCESS_METRICS = frozenset(
    {"avg_inference_time", "avg_confidence", "error_rate"}
)
SUPPORTED_EVALUATION_CRITERIA = frozenset(
    {"speed", "confidence", "accuracy", "comprehensive"}
)


def _required(config: Any, key: str) -> Any:
    value = config.get(key, None)
    if value is None:
        raise ValueError(f"A/B 测试配置缺失: {key}")
    return value


def _positive_int(config: Any, key: str) -> int:
    value = _required(config, key)
    if isinstance(value, bool):
        raise ValueError(f"A/B 测试配置必须为正整数: {key}")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"A/B 测试配置必须为正整数: {key}") from exc
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"A/B 测试配置必须为正整数: {key}")
    if parsed <= 0:
        raise ValueError(f"A/B 测试配置必须大于 0: {key}")
    return parsed


def _nonnegative_int(config: Any, key: str) -> int:
    value = _required(config, key)
    if isinstance(value, bool):
        raise ValueError(f"A/B 测试配置必须为非负整数: {key}")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"A/B 测试配置必须为非负整数: {key}") from exc
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"A/B 测试配置必须为非负整数: {key}")
    if parsed < 0:
        raise ValueError(f"A/B 测试配置必须大于等于 0: {key}")
    return parsed


def _strict_bool(config: Any, key: str) -> bool:
    value = _required(config, key)
    if not isinstance(value, bool):
        raise ValueError(f"A/B 测试配置必须为布尔值: {key}")
    return value


def _positive_float(config: Any, key: str) -> float:
    value = _required(config, key)
    if isinstance(value, bool):
        raise ValueError(f"A/B 测试配置必须为正数: {key}")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"A/B 测试配置必须为正数: {key}") from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise ValueError(f"A/B 测试配置必须为有限正数: {key}")
    return parsed


def _nonnegative_float(config: Any, key: str) -> float:
    value = _required(config, key)
    if isinstance(value, bool):
        raise ValueError(f"A/B 测试配置必须为非负数: {key}")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"A/B 测试配置必须为非负数: {key}") from exc
    if not math.isfinite(parsed) or parsed < 0:
        raise ValueError(f"A/B 测试配置必须为有限非负数: {key}")
    return parsed


@dataclass(frozen=True)
class ABTestingSettings:
    monitor_interval_seconds: float
    thread_join_timeout_seconds: float
    metrics_history_size: int
    default_min_requests: int
    default_success_metric: str
    default_success_threshold: float
    default_evaluation_criteria: str
    offline_warmup_rounds: int
    offline_alternate_order: bool
    report_directory: str
    random_seed: int | None
    comprehensive_speed_weight: float
    comprehensive_confidence_weight: float
    comprehensive_reliability_weight: float

    @classmethod
    def from_config(cls, config: Any) -> "ABTestingSettings":
        prefix = "ab_testing"
        success_metric = str(
            _required(config, f"{prefix}.default_success_metric")
        ).strip()
        if success_metric not in SUPPORTED_SUCCESS_METRICS:
            raise ValueError(f"不支持的 A/B 成功指标: {success_metric}")
        criteria = str(
            _required(config, f"{prefix}.default_evaluation_criteria")
        ).strip()
        if criteria not in SUPPORTED_EVALUATION_CRITERIA:
            raise ValueError(f"不支持的 A/B 离线评判标准: {criteria}")

        report_directory = str(_required(config, f"{prefix}.report_directory")).strip()
        if not report_directory or Path(report_directory).name in {"", ".", ".."}:
            raise ValueError("A/B 报告目录配置无效")

        raw_seed = config.get(f"{prefix}.random_seed", None)
        if isinstance(raw_seed, bool):
            raise ValueError("A/B random_seed 必须为整数或 null")
        try:
            random_seed = None if raw_seed is None else int(raw_seed)
        except (TypeError, ValueError) as exc:
            raise ValueError("A/B random_seed 必须为整数或 null") from exc
        if isinstance(raw_seed, float) and not raw_seed.is_integer():
            raise ValueError("A/B random_seed 必须为整数或 null")

        weights = (
            _nonnegative_float(config, f"{prefix}.comprehensive_speed_weight"),
            _nonnegative_float(config, f"{prefix}.comprehensive_confidence_weight"),
            _nonnegative_float(config, f"{prefix}.comprehensive_reliability_weight"),
        )
        if not math.isclose(sum(weights), 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("A/B 综合评分权重之和必须为 1.0")

        return cls(
            monitor_interval_seconds=_positive_float(
                config, f"{prefix}.monitor_interval_seconds"
            ),
            thread_join_timeout_seconds=_positive_float(
                config, f"{prefix}.thread_join_timeout_seconds"
            ),
            metrics_history_size=_positive_int(
                config, f"{prefix}.metrics_history_size"
            ),
            default_min_requests=_positive_int(
                config, f"{prefix}.default_min_requests"
            ),
            default_success_metric=success_metric,
            default_success_threshold=_nonnegative_float(
                config, f"{prefix}.default_success_threshold"
            ),
            default_evaluation_criteria=criteria,
            offline_warmup_rounds=_nonnegative_int(
                config, f"{prefix}.offline_warmup_rounds"
            ),
            offline_alternate_order=_strict_bool(
                config, f"{prefix}.offline_alternate_order"
            ),
            report_directory=report_directory,
            random_seed=random_seed,
            comprehensive_speed_weight=weights[0],
            comprehensive_confidence_weight=weights[1],
            comprehensive_reliability_weight=weights[2],
        )


__all__ = [
    "ABTestingSettings",
    "SUPPORTED_EVALUATION_CRITERIA",
    "SUPPORTED_SUCCESS_METRICS",
]
