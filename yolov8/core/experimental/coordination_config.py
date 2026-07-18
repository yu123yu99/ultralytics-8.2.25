"""Strict configuration contracts for experimental coordination runtimes."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


_MISSING = object()


def _config_value(config: Any, key: str) -> Any:
    try:
        value = config.get(key, _MISSING)
    except TypeError:
        value = config.get(key, default=_MISSING)
    if value is _MISSING:
        raise KeyError(f"Missing required configuration value: {key}")
    return value


def _non_empty_string(value: Any, key: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return value.strip()


def _positive_float(value: Any, key: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a positive finite number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{key} must be a positive finite number") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{key} must be a positive finite number")
    return number


def _unit_float(value: Any, key: str) -> float:
    number = _positive_float(value, key)
    if number > 1:
        raise ValueError(f"{key} must be in the range (0, 1]")
    return number


def _positive_int(value: Any, key: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{key} must be a positive integer")
    return value


def _string_tuple(value: Any, key: str, *, allow_empty: bool = False) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{key} must be a list of strings")
    items = tuple(_non_empty_string(item, key) for item in value)
    if not allow_empty and not items:
        raise ValueError(f"{key} must not be empty")
    if len(items) != len(set(items)):
        raise ValueError(f"{key} must not contain duplicates")
    return items


@dataclass(frozen=True)
class AgentCoordinationSettings:
    cluster_id: str
    state_ttl_seconds: float
    owner_confidence_threshold: float
    default_fps_limit: int
    conflict_fps_limit: int
    default_precision: str
    conflict_precision: str
    max_action_history: int


@dataclass(frozen=True)
class HPOCoordinationSettings:
    task_timeout_seconds: float
    max_result_history: int


@dataclass(frozen=True)
class CrossViewSettings:
    conflict_window_seconds: float
    target_ttl_seconds: float
    decision_fields: tuple[str, ...]
    max_conflict_history: int


@dataclass(frozen=True)
class HotMirrorSettings:
    heartbeat_timeout_seconds: float
    shutdown_timeout_seconds: float
    standby_command: tuple[str, ...]


@dataclass(frozen=True)
class CoordinationSettings:
    agent: AgentCoordinationSettings
    hpo: HPOCoordinationSettings
    cross_view: CrossViewSettings
    hot_mirror: HotMirrorSettings

    @classmethod
    def from_config(cls, config: Any) -> "CoordinationSettings":
        prefix = "experimental_coordination"
        agent = AgentCoordinationSettings(
            cluster_id=_non_empty_string(_config_value(config, f"{prefix}.agent.cluster_id"), "cluster_id"),
            state_ttl_seconds=_positive_float(
                _config_value(config, f"{prefix}.agent.state_ttl_seconds"),
                "state_ttl_seconds",
            ),
            owner_confidence_threshold=_unit_float(
                _config_value(config, f"{prefix}.agent.owner_confidence_threshold"),
                "owner_confidence_threshold",
            ),
            default_fps_limit=_positive_int(
                _config_value(config, f"{prefix}.agent.default_fps_limit"),
                "default_fps_limit",
            ),
            conflict_fps_limit=_positive_int(
                _config_value(config, f"{prefix}.agent.conflict_fps_limit"),
                "conflict_fps_limit",
            ),
            default_precision=_non_empty_string(
                _config_value(config, f"{prefix}.agent.default_precision"),
                "default_precision",
            ),
            conflict_precision=_non_empty_string(
                _config_value(config, f"{prefix}.agent.conflict_precision"),
                "conflict_precision",
            ),
            max_action_history=_positive_int(
                _config_value(config, f"{prefix}.agent.max_action_history"),
                "max_action_history",
            ),
        )
        if agent.conflict_fps_limit > agent.default_fps_limit:
            raise ValueError("conflict_fps_limit must not exceed default_fps_limit")

        return cls(
            agent=agent,
            hpo=HPOCoordinationSettings(
                task_timeout_seconds=_positive_float(
                    _config_value(config, f"{prefix}.hpo.task_timeout_seconds"),
                    "task_timeout_seconds",
                ),
                max_result_history=_positive_int(
                    _config_value(config, f"{prefix}.hpo.max_result_history"),
                    "max_result_history",
                ),
            ),
            cross_view=CrossViewSettings(
                conflict_window_seconds=_positive_float(
                    _config_value(config, f"{prefix}.cross_view.conflict_window_seconds"),
                    "conflict_window_seconds",
                ),
                target_ttl_seconds=_positive_float(
                    _config_value(config, f"{prefix}.cross_view.target_ttl_seconds"),
                    "target_ttl_seconds",
                ),
                decision_fields=_string_tuple(
                    _config_value(config, f"{prefix}.cross_view.decision_fields"),
                    "decision_fields",
                ),
                max_conflict_history=_positive_int(
                    _config_value(config, f"{prefix}.cross_view.max_conflict_history"),
                    "max_conflict_history",
                ),
            ),
            hot_mirror=HotMirrorSettings(
                heartbeat_timeout_seconds=_positive_float(
                    _config_value(config, f"{prefix}.hot_mirror.heartbeat_timeout_seconds"),
                    "heartbeat_timeout_seconds",
                ),
                shutdown_timeout_seconds=_positive_float(
                    _config_value(config, f"{prefix}.hot_mirror.shutdown_timeout_seconds"),
                    "shutdown_timeout_seconds",
                ),
                standby_command=_string_tuple(
                    _config_value(config, f"{prefix}.hot_mirror.standby_command"),
                    "standby_command",
                    allow_empty=True,
                ),
            ),
        )


def load_coordination_settings(config: Any = None) -> CoordinationSettings:
    if config is None:
        from yolov8.utils.common.env_config import get_config_manager

        config = get_config_manager()
    return CoordinationSettings.from_config(config)


__all__ = [
    "AgentCoordinationSettings",
    "CoordinationSettings",
    "CrossViewSettings",
    "HPOCoordinationSettings",
    "HotMirrorSettings",
    "load_coordination_settings",
]
