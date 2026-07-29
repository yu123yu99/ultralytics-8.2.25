"""Strict resource limits for cross-node inference forwarding."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


def _cfg_get(config: Any, key: str, default: Any) -> Any:
    if config is None:
        return default
    try:
        return config.get(key, default=default)
    except TypeError:
        try:
            return config.get(key, default)
        except Exception:
            return default
    except Exception:
        return default


def _positive_int(config: Any, key: str, default: int) -> int:
    value = _cfg_get(config, key, default)
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a positive integer")
    try:
        number = int(value)
        raw_number = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be a positive integer") from exc
    if not math.isfinite(raw_number) or raw_number != number or number <= 0:
        raise ValueError(f"{key} must be a positive integer")
    return number


def _jpeg_quality(config: Any) -> int:
    quality = _positive_int(
        config,
        "api.inference_proxy.jpeg_quality",
        90,
    )
    if quality > 100:
        raise ValueError("api.inference_proxy.jpeg_quality must be between 1 and 100")
    return quality


def _allowed_hosts(config: Any, remote_hostname: str) -> tuple[str, ...]:
    value = _cfg_get(
        config,
        "api.inference_proxy.allowed_hosts",
        [remote_hostname],
    )
    if isinstance(value, str):
        values = value.replace(";", ",").split(",")
    elif isinstance(value, (list, tuple)):
        values = value
    else:
        raise ValueError(
            "api.inference_proxy.allowed_hosts must be a list of hostnames"
        )
    normalized = []
    for item in values:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("api.inference_proxy.allowed_hosts must contain hostnames")
        hostname = item.strip().rstrip(".").lower()
        if (
            "/" in hostname
            or "\\" in hostname
            or "@" in hostname
            or any(ord(character) < 33 for character in hostname)
        ):
            raise ValueError(
                "api.inference_proxy.allowed_hosts contains an invalid hostname"
            )
        if hostname not in normalized:
            normalized.append(hostname)
    if not normalized:
        raise ValueError("api.inference_proxy.allowed_hosts must not be empty")
    return tuple(normalized)


@dataclass(frozen=True)
class InferenceProxyLimits:
    max_frame_pixels: int
    max_encoded_image_bytes: int
    max_metadata_bytes: int
    max_response_bytes: int
    response_chunk_bytes: int
    jpeg_quality: int
    allowed_hosts: tuple[str, ...]


def load_inference_proxy_limits(
    config: Any,
    *,
    remote_hostname: str,
) -> InferenceProxyLimits:
    """Load bounded request and response settings."""
    return InferenceProxyLimits(
        max_frame_pixels=_positive_int(
            config,
            "api.inference_proxy.max_frame_pixels",
            16_777_216,
        ),
        max_encoded_image_bytes=_positive_int(
            config,
            "api.inference_proxy.max_encoded_image_bytes",
            10_485_760,
        ),
        max_metadata_bytes=_positive_int(
            config,
            "api.inference_proxy.max_metadata_bytes",
            262_144,
        ),
        max_response_bytes=_positive_int(
            config,
            "api.inference_proxy.max_response_bytes",
            4_194_304,
        ),
        response_chunk_bytes=_positive_int(
            config,
            "api.inference_proxy.response_chunk_bytes",
            65_536,
        ),
        jpeg_quality=_jpeg_quality(config),
        allowed_hosts=_allowed_hosts(config, remote_hostname),
    )


__all__ = ["InferenceProxyLimits", "load_inference_proxy_limits"]
