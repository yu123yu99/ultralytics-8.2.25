"""Validated runtime configuration for Jetson environment checks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


def _config_get(config: Any, key: str) -> Any:
    try:
        return config.get(key, None)
    except TypeError:
        return config.get(key, default=None)


def _required_text(config: Any, key: str) -> str:
    value = _config_get(config, key)
    text = str(value).strip() if value is not None else ""
    if not text:
        raise ValueError(f"{key} 必须是非空字符串")
    return text


def _required_text_list(config: Any, key: str) -> tuple[str, ...]:
    value = _config_get(config, key)
    if (
        not isinstance(value, (list, tuple))
        or not value
        or any(not isinstance(item, str) or not item.strip() for item in value)
    ):
        raise ValueError(f"{key} 必须是非空字符串列表")
    normalized = tuple(item.strip() for item in value)
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{key} 不允许包含重复值")
    return normalized


def _required_timeout(config: Any, key: str) -> float:
    value = _config_get(config, key)
    if isinstance(value, bool):
        raise ValueError(f"{key} 必须是正数")
    try:
        timeout = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{key} 必须是正数") from exc
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(f"{key} 必须是正数")
    return timeout


@dataclass(frozen=True, slots=True)
class JetsonSettings:
    """Validated settings consumed by :class:`JetsonTensorRTHelper`."""

    command_timeout_seconds: float
    dpkg_command: str
    nvcc_command: str
    environment_markers: tuple[str, ...]
    device_marker_paths: tuple[str, ...]
    device_model_path: str
    tensorrt_library_paths: tuple[str, ...]
    cuda_paths: tuple[str, ...]
    tensorrt_package_names: tuple[str, ...]

    @classmethod
    def from_config(cls, config: Any) -> "JetsonSettings":
        if config is None or not callable(getattr(config, "get", None)):
            raise TypeError("Jetson 配置对象必须提供 get()")
        return cls(
            command_timeout_seconds=_required_timeout(
                config,
                "jetson.command_timeout_seconds",
            ),
            dpkg_command=_required_text(
                config,
                "jetson.commands.dpkg",
            ),
            nvcc_command=_required_text(
                config,
                "jetson.commands.nvcc",
            ),
            environment_markers=_required_text_list(
                config,
                "jetson.environment_markers",
            ),
            device_marker_paths=_required_text_list(
                config,
                "jetson.device_marker_paths",
            ),
            device_model_path=_required_text(
                config,
                "jetson.device_model_path",
            ),
            tensorrt_library_paths=_required_text_list(
                config,
                "jetson.paths.tensorrt",
            ),
            cuda_paths=_required_text_list(
                config,
                "jetson.paths.cuda",
            ),
            tensorrt_package_names=tuple(
                value.lower()
                for value in _required_text_list(
                    config,
                    "jetson.tensorrt_package_names",
                )
            ),
        )


__all__ = ["JetsonSettings"]
