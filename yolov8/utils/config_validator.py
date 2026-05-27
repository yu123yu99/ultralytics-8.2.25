#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compatibility configuration validator with concrete runtime checks."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    epochs: int = 100
    batch_size: int = 16
    learning_rate: float = 0.01

    def __post_init__(self) -> None:
        self.epochs = int(self.epochs)
        self.batch_size = int(self.batch_size)
        self.learning_rate = float(self.learning_rate)
        if self.epochs <= 0:
            raise ValueError(f"epochs must be greater than 0, got {self.epochs}")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be greater than 0, got {self.batch_size}")
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be greater than 0, got {self.learning_rate}")


@dataclass
class DetectionConfig:
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.45

    def __post_init__(self) -> None:
        self.confidence_threshold = float(self.confidence_threshold)
        self.iou_threshold = float(self.iou_threshold)
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be in [0, 1]")
        if not 0.0 <= self.iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be in [0, 1]")


@dataclass
class LoggingConfig:
    level: str = "INFO"
    log_dir: str = "logs"

    def __post_init__(self) -> None:
        self.level = str(self.level).upper()
        if self.level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError(f"unsupported logging level: {self.level}")
        self.log_dir = str(self.log_dir)


@dataclass(init=False)
class SystemConfig:
    training: TrainingConfig = field(default_factory=TrainingConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def __init__(
        self,
        training: Optional[dict[str, Any] | TrainingConfig] = None,
        detection: Optional[dict[str, Any] | DetectionConfig] = None,
        logging: Optional[dict[str, Any] | LoggingConfig] = None,
        **_: Any,
    ) -> None:
        training_kwargs = {k: v for k, v in training.items() if k in TrainingConfig.__dataclass_fields__} if isinstance(training, dict) else training
        detection_kwargs = {k: v for k, v in detection.items() if k in DetectionConfig.__dataclass_fields__} if isinstance(detection, dict) else detection
        logging_kwargs = {k: v for k, v in logging.items() if k in LoggingConfig.__dataclass_fields__} if isinstance(logging, dict) else logging

        self.training = training if isinstance(training, TrainingConfig) else TrainingConfig(**(training_kwargs or {}))
        self.detection = detection if isinstance(detection, DetectionConfig) else DetectionConfig(**(detection_kwargs or {}))
        self.logging = logging if isinstance(logging, LoggingConfig) else LoggingConfig(**(logging_kwargs or {}))


class ConfigValidator:
    """Load and validate YAML configuration files."""

    def __init__(self, config_path: str | Path = "config.yaml") -> None:
        self.config_path = Path(config_path)

    def load_and_validate(self) -> SystemConfig:
        if not self.config_path.exists():
            raise FileNotFoundError(f"configuration file does not exist: {self.config_path}")

        with self.config_path.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"configuration root must be a mapping: {self.config_path}")
        return SystemConfig(**raw)


def _get_value(cfg: Any, key: str, default: Any = None) -> Any:
    getter = getattr(cfg, "get", None)
    if callable(getter):
        try:
            value = getter(key, default=default)
        except TypeError:
            value = getter(key, default)
        if value is not None:
            return value

    current = cfg
    for part in key.split("."):
        if isinstance(current, dict):
            current = current.get(part)
        else:
            current = getattr(current, part, None)
        if current is None:
            return default
    return current


def _build_system_config(cfg: Any) -> SystemConfig:
    if isinstance(cfg, SystemConfig):
        return cfg
    if isinstance(cfg, dict):
        return SystemConfig(**cfg)
    return SystemConfig(
        training={
            "epochs": _get_value(cfg, "training.epochs", TrainingConfig.epochs),
            "batch_size": _get_value(cfg, "training.batch_size", _get_value(cfg, "training.batch", TrainingConfig.batch_size)),
            "learning_rate": _get_value(cfg, "training.learning_rate", _get_value(cfg, "training.lr0", TrainingConfig.learning_rate)),
        },
        detection={
            "confidence_threshold": _get_value(
                cfg,
                "detection.confidence_threshold",
                _get_value(cfg, "prediction.conf", DetectionConfig.confidence_threshold),
            ),
            "iou_threshold": _get_value(
                cfg,
                "detection.iou_threshold",
                _get_value(cfg, "prediction.iou", DetectionConfig.iou_threshold),
            ),
        },
        logging={
            "level": _get_value(cfg, "logging.level", _get_value(cfg, "system.log_level", LoggingConfig.level)),
            "log_dir": _get_value(cfg, "logging.log_dir", _get_value(cfg, "paths.logs.root", LoggingConfig.log_dir)),
        },
    )


def validate_config(cfg: Any) -> bool:
    try:
        _build_system_config(cfg)
        ok, issues = check_config_consistency(cfg)
        if not ok:
            logger.error("Configuration consistency validation failed: %s", "; ".join(issues))
        return ok
    except Exception as exc:
        logger.error("Configuration validation failed: %s", exc, exc_info=True)
        return False


def check_config_consistency(cfg: Any) -> tuple[bool, list[str]]:
    issues: list[str] = []
    try:
        _build_system_config(cfg)
    except Exception as exc:
        issues.append(str(exc))

    split_values = [
        _get_value(cfg, "data.split.train_ratio"),
        _get_value(cfg, "data.split.val_ratio"),
        _get_value(cfg, "data.split.test_ratio"),
    ]
    if all(value is not None for value in split_values):
        try:
            split_sum = sum(float(value) for value in split_values)
            if abs(split_sum - 1.0) > 1e-6:
                issues.append(f"data split ratios must sum to 1.0, got {split_sum}")
        except (TypeError, ValueError) as exc:
            issues.append(f"data split ratios must be numeric: {exc}")

    batch_size = _get_value(cfg, "training.batch_size")
    batch = _get_value(cfg, "training.batch")
    if batch_size not in (None, "") and batch not in (None, "") and int(batch_size) != int(batch):
        logger.info("training.batch_size and training.batch differ; canonical batch_size=%s batch=%s", batch_size, batch)

    return len(issues) == 0, issues


def load_config():
    from yolov8.utils.config import get_config_manager

    return get_config_manager()


__all__ = [
    "ConfigValidator",
    "SystemConfig",
    "TrainingConfig",
    "DetectionConfig",
    "LoggingConfig",
    "validate_config",
    "check_config_consistency",
    "load_config",
]
