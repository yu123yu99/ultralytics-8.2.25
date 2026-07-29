"""Strict configuration contract for workflow reports and notifications."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


_MISSING = object()
_SUPPORTED_CHANNELS = frozenset({"wxwork", "dingtalk", "smtp"})


def _required(config: Any, key: str) -> Any:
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


def _positive_int(value: Any, key: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{key} must be a positive integer")
    return value


def _boolean(value: Any, key: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{key} must be a boolean")
    return value


def _file_suffix(value: Any, key: str) -> str:
    suffix = _non_empty_string(value, key)
    if "/" in suffix or "\\" in suffix:
        raise ValueError(f"{key} must be a filename suffix, not a path")
    return suffix


def _channels(value: Any) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError("notification_channels must be a list")
    channels = tuple(_non_empty_string(item, "notification_channels").lower() for item in value)
    if len(channels) != len(set(channels)):
        raise ValueError("notification_channels must not contain duplicates")
    unknown = set(channels) - _SUPPORTED_CHANNELS
    if unknown:
        raise ValueError(f"unsupported notification channels: {sorted(unknown)}")
    return channels


@dataclass(frozen=True)
class WorkflowReporterSettings:
    output_dir: str
    audit_log_path: str
    filename_prefix: str
    max_event_rows: int
    notification_enabled: bool
    notification_channels: tuple[str, ...]
    notification_force: bool
    notification_rule_id: str
    delivery_state_suffix: str

    @classmethod
    def from_config(cls, config: Any) -> "WorkflowReporterSettings":
        prefix = "workflow_reporter"
        return cls(
            output_dir=_non_empty_string(
                _required(config, f"{prefix}.output_dir"),
                "output_dir",
            ),
            audit_log_path=_non_empty_string(
                _required(config, f"{prefix}.audit_log_path"),
                "audit_log_path",
            ),
            filename_prefix=_non_empty_string(
                _required(config, f"{prefix}.filename_prefix"),
                "filename_prefix",
            ),
            max_event_rows=_positive_int(
                _required(config, f"{prefix}.max_event_rows"),
                "max_event_rows",
            ),
            notification_enabled=_boolean(
                _required(config, f"{prefix}.notification_enabled"),
                "notification_enabled",
            ),
            notification_channels=_channels(
                _required(config, f"{prefix}.notification_channels")
            ),
            notification_force=_boolean(
                _required(config, f"{prefix}.notification_force"),
                "notification_force",
            ),
            notification_rule_id=_non_empty_string(
                _required(config, f"{prefix}.notification_rule_id"),
                "notification_rule_id",
            ),
            delivery_state_suffix=_file_suffix(
                _required(config, f"{prefix}.delivery_state_suffix"),
                "delivery_state_suffix",
            ),
        )


def load_workflow_reporter_settings(config: Any = None) -> WorkflowReporterSettings:
    if config is None:
        from yolov8.utils.common.env_config import get_config_manager

        config = get_config_manager()
    return WorkflowReporterSettings.from_config(config)


__all__ = ["WorkflowReporterSettings", "load_workflow_reporter_settings"]
