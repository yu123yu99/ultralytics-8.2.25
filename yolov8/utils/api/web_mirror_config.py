"""Validated runtime settings for the web mirror service."""

from __future__ import annotations

import ipaddress
import os
from dataclasses import dataclass, field
from typing import Any

from yolov8.core.protocol_runtime_config import load_runtime_config, web_mirror_defaults


def _parse_actions(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        items = value.split(",")
    elif isinstance(value, (list, tuple, set, frozenset)):
        items = value
    else:
        raise TypeError("web_mirror.allowed_control_actions must be a sequence or comma-separated string")

    actions = tuple(dict.fromkeys(str(item).strip().lower() for item in items if str(item).strip()))
    if not actions:
        raise ValueError("web_mirror.allowed_control_actions must not be empty")
    return actions


def _is_loopback_host(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True, slots=True)
class WebMirrorSettings:
    """Immutable, validated settings used by one web mirror server."""

    host: str
    port: int
    jpeg_quality: int
    max_fps: float
    max_clients: int
    max_frame_bytes: int
    control_message_max_bytes: int
    startup_timeout_sec: float
    shutdown_timeout_sec: float
    broadcast_timeout_sec: float
    websocket_heartbeat_sec: float
    reconnect_delay_ms: int
    health_poll_interval_ms: int
    allowed_control_actions: tuple[str, ...]
    auth_token_env: str
    require_token_for_remote: bool
    access_log: bool
    auth_token: str = field(default="", repr=False, compare=False)

    @classmethod
    def from_config(
        cls,
        cfg: Any = None,
        *,
        host: str | None = None,
        port: int | None = None,
    ) -> "WebMirrorSettings":
        values = web_mirror_defaults(load_runtime_config(cfg))
        token_env = str(values["auth_token_env"]).strip()
        settings = cls(
            host=str(host if host is not None else values["host"]).strip(),
            port=int(port if port is not None else values["port"]),
            jpeg_quality=int(values["jpeg_quality"]),
            max_fps=float(values["max_fps"]),
            max_clients=int(values["max_clients"]),
            max_frame_bytes=int(values["max_frame_bytes"]),
            control_message_max_bytes=int(values["control_message_max_bytes"]),
            startup_timeout_sec=float(values["startup_timeout_sec"]),
            shutdown_timeout_sec=float(values["shutdown_timeout_sec"]),
            broadcast_timeout_sec=float(values["broadcast_timeout_sec"]),
            websocket_heartbeat_sec=float(values["websocket_heartbeat_sec"]),
            reconnect_delay_ms=int(values["reconnect_delay_ms"]),
            health_poll_interval_ms=int(values["health_poll_interval_ms"]),
            allowed_control_actions=_parse_actions(values["allowed_control_actions"]),
            auth_token_env=token_env,
            require_token_for_remote=bool(values["require_token_for_remote"]),
            access_log=bool(values["access_log"]),
            auth_token=os.environ.get(token_env, "").strip() if token_env else "",
        )
        settings.validate()
        return settings

    @property
    def is_loopback(self) -> bool:
        return _is_loopback_host(self.host)

    @property
    def requires_authentication(self) -> bool:
        return bool(self.auth_token)

    def validate(self) -> None:
        if not self.host:
            raise ValueError("web_mirror.host must not be empty")
        if not 0 <= self.port <= 65535:
            raise ValueError("web_mirror.port must be between 0 and 65535")
        if not 1 <= self.jpeg_quality <= 100:
            raise ValueError("web_mirror.jpeg_quality must be between 1 and 100")
        if self.max_fps <= 0:
            raise ValueError("web_mirror.max_fps must be greater than zero")
        if self.max_clients <= 0:
            raise ValueError("web_mirror.max_clients must be greater than zero")
        if self.max_frame_bytes <= 0:
            raise ValueError("web_mirror.max_frame_bytes must be greater than zero")
        if self.control_message_max_bytes <= 0:
            raise ValueError("web_mirror.control_message_max_bytes must be greater than zero")
        for name in (
            "startup_timeout_sec",
            "shutdown_timeout_sec",
            "broadcast_timeout_sec",
            "websocket_heartbeat_sec",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"web_mirror.{name} must be greater than zero")
        if self.reconnect_delay_ms <= 0 or self.health_poll_interval_ms <= 0:
            raise ValueError("web mirror browser polling intervals must be greater than zero")
        if self.require_token_for_remote and not self.is_loopback and not self.auth_token:
            raise ValueError(
                f"remote web mirror bind requires a token in environment variable {self.auth_token_env!r}"
            )

    def browser_config(self) -> dict[str, int]:
        return {
            "reconnectDelayMs": self.reconnect_delay_ms,
            "healthPollIntervalMs": self.health_poll_interval_ms,
        }


__all__ = ["WebMirrorSettings"]
