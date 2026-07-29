"""Validated configuration for adversarial robustness testing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


_CONFIG_PREFIX = "ai.adversarial_testing"
_MISSING = object()


def _read(config: Any, name: str) -> Any:
    key = f"{_CONFIG_PREFIX}.{name}"
    value = config.get(key, _MISSING)
    if value is _MISSING:
        raise ValueError(f"缺少对抗测试配置: {key}")
    return value


def _read_optional(config: Any, name: str) -> Any:
    """Read a field where an explicit YAML null is a valid value."""

    return config.get(f"{_CONFIG_PREFIX}.{name}", None)


def _nonempty_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} 必须是非空字符串")
    return value.strip()


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是正整数")
    try:
        normalized = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是正整数") from exc
    if normalized <= 0 or normalized != value:
        raise ValueError(f"{name} 必须是正整数")
    return normalized


def _optional_positive_int(value: Any, name: str) -> int | None:
    if value is None:
        return None
    return _positive_int(value, name)


def _bounded_float(
    value: Any,
    name: str,
    minimum: float,
    maximum: float,
    *,
    minimum_inclusive: bool = True,
) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是有限数值")
    try:
        normalized = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是有限数值") from exc
    minimum_ok = (
        normalized >= minimum if minimum_inclusive else normalized > minimum
    )
    if not math.isfinite(normalized) or not minimum_ok or normalized > maximum:
        left = "[" if minimum_inclusive else "("
        raise ValueError(f"{name} 必须位于 {left}{minimum}, {maximum}]")
    return normalized


def _required_bool(config: Any, name: str) -> bool:
    value = _read(config, name)
    if not isinstance(value, bool):
        raise ValueError(f"{_CONFIG_PREFIX}.{name} 必须是布尔值")
    return value


def _string_tuple(value: Any, name: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} 必须是非空字符串列表")
    normalized = tuple(
        dict.fromkeys(_nonempty_string(item, name).lower() for item in value)
    )
    if not normalized:
        raise ValueError(f"{name} 必须是非空字符串列表")
    return normalized


@dataclass(frozen=True)
class AdversarialSettings:
    """All runtime policy for reproducible adversarial testing."""

    device: str
    image_size: int
    supported_attacks: tuple[str, ...]
    default_attack: str
    default_epsilon: float
    max_epsilon: float
    objective_top_k: int
    minimum_objective_improvement: float
    fgsm_max_backtracks: int
    pgd_steps: int
    pgd_step_size: float
    pgd_random_start: bool
    cw_steps: int
    cw_learning_rate: float
    cw_l2_weight: float
    cw_attack_weight: float
    prediction_confidence: float
    confidence_metric: str
    relative_confidence_drop: float
    absolute_confidence_drop: float
    minimum_original_confidence: float
    class_change_counts_as_success: bool
    image_extensions: tuple[str, ...]
    recursive_images: bool
    default_num_samples: int | None
    random_seed: int
    output_directory: Path | None
    output_prefix: str
    output_extension: str
    low_robustness_attack_rate: float
    strong_robustness_attack_rate: float

    @classmethod
    def from_config(cls, config: Any) -> "AdversarialSettings":
        supported_attacks = _string_tuple(
            _read(config, "attacks.supported"),
            "attacks.supported",
        )
        default_attack = _nonempty_string(
            _read(config, "attacks.default"),
            "attacks.default",
        ).lower()
        if default_attack not in supported_attacks:
            raise ValueError(
                f"默认攻击类型不在支持列表中: {default_attack}"
            )
        max_epsilon = _bounded_float(
            _read(config, "attacks.max_epsilon"),
            "attacks.max_epsilon",
            0.0,
            1.0,
            minimum_inclusive=False,
        )
        default_epsilon = _bounded_float(
            _read(config, "attacks.epsilon"),
            "attacks.epsilon",
            0.0,
            max_epsilon,
            minimum_inclusive=False,
        )
        confidence_metric = _nonempty_string(
            _read(config, "prediction.confidence_metric"),
            "prediction.confidence_metric",
        ).lower()
        if confidence_metric not in {"max", "mean"}:
            raise ValueError(
                "prediction.confidence_metric 仅支持 max 或 mean"
            )

        extensions = []
        for extension in _string_tuple(
            _read(config, "data.image_extensions"),
            "data.image_extensions",
        ):
            extensions.append(extension if extension.startswith(".") else f".{extension}")

        output_value = _read_optional(config, "output.directory")
        output_directory = (
            None
            if output_value in (None, "")
            else Path(_nonempty_string(output_value, "output.directory"))
        )
        output_extension = _nonempty_string(
            _read(config, "output.extension"),
            "output.extension",
        ).lower()
        if not output_extension.startswith("."):
            output_extension = f".{output_extension}"

        random_seed = _read(config, "data.random_seed")
        if isinstance(random_seed, bool):
            raise ValueError("data.random_seed 必须是整数")
        try:
            random_seed = int(random_seed)
        except (TypeError, ValueError) as exc:
            raise ValueError("data.random_seed 必须是整数") from exc

        settings = cls(
            device=_nonempty_string(_read(config, "device"), "device"),
            image_size=_positive_int(_read(config, "image_size"), "image_size"),
            supported_attacks=supported_attacks,
            default_attack=default_attack,
            default_epsilon=default_epsilon,
            max_epsilon=max_epsilon,
            objective_top_k=_positive_int(
                _read(config, "attacks.objective_top_k"),
                "attacks.objective_top_k",
            ),
            minimum_objective_improvement=_bounded_float(
                _read(config, "attacks.minimum_objective_improvement"),
                "attacks.minimum_objective_improvement",
                0.0,
                1.0,
                minimum_inclusive=False,
            ),
            fgsm_max_backtracks=_positive_int(
                _read(config, "attacks.fgsm.max_backtracks"),
                "attacks.fgsm.max_backtracks",
            ),
            pgd_steps=_positive_int(
                _read(config, "attacks.pgd.steps"),
                "attacks.pgd.steps",
            ),
            pgd_step_size=_bounded_float(
                _read(config, "attacks.pgd.step_size"),
                "attacks.pgd.step_size",
                0.0,
                max_epsilon,
                minimum_inclusive=False,
            ),
            pgd_random_start=_required_bool(
                config,
                "attacks.pgd.random_start",
            ),
            cw_steps=_positive_int(
                _read(config, "attacks.cw.steps"),
                "attacks.cw.steps",
            ),
            cw_learning_rate=_bounded_float(
                _read(config, "attacks.cw.learning_rate"),
                "attacks.cw.learning_rate",
                0.0,
                1.0,
                minimum_inclusive=False,
            ),
            cw_l2_weight=_bounded_float(
                _read(config, "attacks.cw.l2_weight"),
                "attacks.cw.l2_weight",
                0.0,
                1_000_000.0,
            ),
            cw_attack_weight=_bounded_float(
                _read(config, "attacks.cw.attack_weight"),
                "attacks.cw.attack_weight",
                0.0,
                1_000_000.0,
                minimum_inclusive=False,
            ),
            prediction_confidence=_bounded_float(
                _read(config, "prediction.confidence_threshold"),
                "prediction.confidence_threshold",
                0.0,
                1.0,
            ),
            confidence_metric=confidence_metric,
            relative_confidence_drop=_bounded_float(
                _read(config, "prediction.relative_confidence_drop"),
                "prediction.relative_confidence_drop",
                0.0,
                1.0,
            ),
            absolute_confidence_drop=_bounded_float(
                _read(config, "prediction.absolute_confidence_drop"),
                "prediction.absolute_confidence_drop",
                0.0,
                1.0,
            ),
            minimum_original_confidence=_bounded_float(
                _read(config, "prediction.minimum_original_confidence"),
                "prediction.minimum_original_confidence",
                0.0,
                1.0,
            ),
            class_change_counts_as_success=_required_bool(
                config,
                "prediction.class_change_counts_as_success",
            ),
            image_extensions=tuple(extensions),
            recursive_images=_required_bool(config, "data.recursive"),
            default_num_samples=_optional_positive_int(
                _read_optional(config, "data.default_num_samples"),
                "data.default_num_samples",
            ),
            random_seed=random_seed,
            output_directory=output_directory,
            output_prefix=_nonempty_string(
                _read(config, "output.prefix"),
                "output.prefix",
            ),
            output_extension=output_extension,
            low_robustness_attack_rate=_bounded_float(
                _read(config, "report.low_robustness_attack_rate"),
                "report.low_robustness_attack_rate",
                0.0,
                1.0,
            ),
            strong_robustness_attack_rate=_bounded_float(
                _read(config, "report.strong_robustness_attack_rate"),
                "report.strong_robustness_attack_rate",
                0.0,
                1.0,
            ),
        )
        if (
            settings.strong_robustness_attack_rate
            > settings.low_robustness_attack_rate
        ):
            raise ValueError(
                "strong_robustness_attack_rate 不能大于 "
                "low_robustness_attack_rate"
            )
        if (
            settings.relative_confidence_drop == 0.0
            and settings.absolute_confidence_drop == 0.0
        ):
            raise ValueError(
                "相对和绝对置信度下降阈值不能同时为零"
            )
        return settings

    def resolve_attack(self, attack_type: str | None) -> str:
        resolved = (
            self.default_attack
            if attack_type is None
            else _nonempty_string(attack_type, "attack_type").lower()
        )
        if resolved not in self.supported_attacks:
            raise ValueError(f"不支持的攻击类型: {resolved}")
        return resolved

    def resolve_epsilon(self, epsilon: float | None) -> float:
        return _bounded_float(
            self.default_epsilon if epsilon is None else epsilon,
            "epsilon",
            0.0,
            self.max_epsilon,
            minimum_inclusive=False,
        )

    def resolve_num_samples(self, num_samples: int | None) -> int | None:
        return (
            self.default_num_samples
            if num_samples is None
            else _positive_int(num_samples, "num_samples")
        )

    def resolve_output_directory(
        self,
        output_directory: str | Path | None,
    ) -> Path | None:
        if output_directory is None:
            return self.output_directory
        value = _nonempty_string(str(output_directory), "output_dir")
        return Path(value)


__all__ = ["AdversarialSettings"]
