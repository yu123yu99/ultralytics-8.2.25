"""Configuration resolution and validation for the gRPC service."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch

from yolov8.utils.common.env_config import get_config_manager
from yolov8.utils.inference_config import get_inference_model_path


@dataclass(frozen=True)
class GrpcServerConfig:
    model_path: str
    bind_host: str
    port: int
    max_workers: int
    max_batch_size: int
    max_receive_message_bytes: int
    max_send_message_bytes: int
    max_image_pixels: int
    shutdown_grace_sec: float
    device: str


def configured_value(config_manager: Any, key: str, default_key: Optional[str] = None) -> Any:
    value = config_manager.get(key, None)
    if value in (None, "") and default_key:
        value = config_manager.get(default_key, None)
    return value


def resolve_grpc_device(device: Optional[str], config_manager: Any) -> str:
    configured = device or configured_value(config_manager, "api.grpc.device", "prediction.device")
    if configured in (None, "", "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    return str(configured)


def validated_int(name: str, value: Any, *, minimum: int, maximum: Optional[int] = None) -> int:
    try:
        resolved = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if resolved < minimum or (maximum is not None and resolved > maximum):
        bounds = f"between {minimum} and {maximum}" if maximum is not None else f"at least {minimum}"
        raise ValueError(f"{name} must be {bounds}")
    return resolved


def validated_float(name: str, value: Any, *, minimum: float) -> float:
    try:
        resolved = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number") from exc
    if resolved < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return resolved


def resolve_grpc_server_config(
    *,
    config_manager: Any = None,
    model_path: Optional[str] = None,
    bind_host: Optional[str] = None,
    port: Optional[int] = None,
    max_workers: Optional[int] = None,
    max_batch_size: Optional[int] = None,
    device: Optional[str] = None,
) -> GrpcServerConfig:
    """Resolve and validate gRPC settings from the unified config layer."""
    cfg = config_manager or get_config_manager()
    configured_model = get_inference_model_path(cfg, default=configured_value(cfg, "model.path"))
    resolved = {
        "model_path": model_path or configured_model,
        "bind_host": bind_host or configured_value(cfg, "api.grpc.bind_host", "api.host"),
        "port": port if port is not None else configured_value(cfg, "api.grpc.port", "cluster.port"),
        "max_workers": max_workers if max_workers is not None else configured_value(cfg, "api.grpc.max_workers"),
        "max_batch_size": (
            max_batch_size if max_batch_size is not None else configured_value(cfg, "api.grpc.max_batch_size")
        ),
        "max_receive_message_bytes": configured_value(cfg, "api.grpc.max_receive_message_bytes"),
        "max_send_message_bytes": configured_value(cfg, "api.grpc.max_send_message_bytes"),
        "max_image_pixels": configured_value(cfg, "api.grpc.max_image_pixels"),
        "shutdown_grace_sec": configured_value(cfg, "api.grpc.shutdown_grace_sec"),
    }
    missing_keys = [name for name, value in resolved.items() if value in (None, "")]
    if missing_keys:
        raise ValueError(f"Missing gRPC server configuration: {', '.join(missing_keys)}")

    return GrpcServerConfig(
        model_path=str(resolved["model_path"]),
        bind_host=str(resolved["bind_host"]),
        port=validated_int("api.grpc.port", resolved["port"], minimum=0, maximum=65535),
        max_workers=validated_int("api.grpc.max_workers", resolved["max_workers"], minimum=1),
        max_batch_size=validated_int("api.grpc.max_batch_size", resolved["max_batch_size"], minimum=1),
        max_receive_message_bytes=validated_int(
            "api.grpc.max_receive_message_bytes",
            resolved["max_receive_message_bytes"],
            minimum=1,
        ),
        max_send_message_bytes=validated_int(
            "api.grpc.max_send_message_bytes",
            resolved["max_send_message_bytes"],
            minimum=1,
        ),
        max_image_pixels=validated_int(
            "api.grpc.max_image_pixels",
            resolved["max_image_pixels"],
            minimum=1,
        ),
        shutdown_grace_sec=validated_float(
            "api.grpc.shutdown_grace_sec",
            resolved["shutdown_grace_sec"],
            minimum=0.0,
        ),
        device=resolve_grpc_device(device, cfg),
    )


def resolve_stop_poll_interval(config_manager: Any) -> float:
    raw_value = configured_value(config_manager, "api.grpc.stop_poll_interval_sec")
    if raw_value in (None, ""):
        raise ValueError("Missing gRPC server configuration: stop_poll_interval_sec")
    interval = validated_float("api.grpc.stop_poll_interval_sec", raw_value, minimum=0.0)
    if interval == 0:
        raise ValueError("api.grpc.stop_poll_interval_sec must be positive")
    return interval


__all__ = [
    "GrpcServerConfig",
    "configured_value",
    "resolve_grpc_device",
    "resolve_grpc_server_config",
    "resolve_stop_poll_interval",
    "validated_float",
    "validated_int",
]
