"""Strict runtime settings for the model asset hub."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit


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


def _path_string(config: Any, key: str, default: str) -> str:
    value = _cfg_get(config, key, default)
    if isinstance(value, os.PathLike):
        value = os.fspath(value)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty path string")
    return value.strip()


def _positive_float(config: Any, key: str, default: float) -> float:
    value = _cfg_get(config, key, default)
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a positive finite number")
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be a positive finite number") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{key} must be a positive finite number")
    return number


def _positive_int(config: Any, key: str, default: int) -> int:
    value = _cfg_get(config, key, default)
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a positive integer")
    try:
        number = int(value)
        raw_number = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be a positive integer") from exc
    if not math.isfinite(raw_number) or number <= 0 or raw_number != number:
        raise ValueError(f"{key} must be a positive integer")
    return number


def _string_sequence(
    config: Any, key: str, default: tuple[str, ...]
) -> tuple[str, ...]:
    value = _cfg_get(config, key, list(default))
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ValueError(f"{key} must be a list of strings")
    normalized = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{key} must contain non-empty strings")
        candidate = item.strip()
        if candidate not in normalized:
            normalized.append(candidate)
    if not normalized:
        raise ValueError(f"{key} must not be empty")
    return tuple(normalized)


def _allowed_extensions(config: Any) -> tuple[str, ...]:
    values = _string_sequence(
        config,
        "asset_hub.allowed_extensions",
        (".pt", ".engine"),
    )
    normalized = []
    for value in values:
        extension = value.lower()
        if not extension.startswith("."):
            extension = f".{extension}"
        if extension in {".", ".."} or "/" in extension or "\\" in extension:
            raise ValueError(
                "asset_hub.allowed_extensions contains an invalid extension"
            )
        if extension not in normalized:
            normalized.append(extension)
    return tuple(normalized)


def _asset_name(value: str, extensions: tuple[str, ...]) -> str:
    if not isinstance(value, str):
        raise ValueError("model asset name must be a string")
    name = value.strip()
    if (
        not name
        or len(name) > 255
        or name in {".", ".."}
        or "/" in name
        or "\\" in name
        or any(ord(character) < 32 for character in name)
    ):
        raise ValueError(f"invalid model asset name: {value!r}")
    if not name.lower().endswith(extensions):
        raise ValueError(f"unsupported model asset extension: {name}")
    return name


def _manifest_url(config: Any) -> str:
    value = _cfg_get(config, "asset_hub.cloud_manifest_url", "")
    if not isinstance(value, str):
        raise ValueError("asset_hub.cloud_manifest_url must be a string")
    value = value.strip()
    if not value:
        return ""
    parsed = urlsplit(value)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("asset_hub.cloud_manifest_url must be an HTTP(S) URL")
    if parsed.username or parsed.password or parsed.fragment:
        raise ValueError(
            "asset_hub.cloud_manifest_url must not contain credentials or a fragment"
        )
    return value


@dataclass(frozen=True)
class AssetHubConfig:
    target_path: str
    cloud_manifest_url: str
    request_timeout_sec: float
    core_models: tuple[str, ...]
    allowed_extensions: tuple[str, ...]
    max_manifest_bytes: int
    max_manifest_models: int
    hash_chunk_bytes: int


def load_asset_hub_config(config: Any = None) -> AssetHubConfig:
    """Load and validate model asset hub settings."""
    extensions = _allowed_extensions(config)
    core_models = tuple(
        _asset_name(name, extensions)
        for name in _string_sequence(
            config,
            "asset_hub.core_models",
            ("yolov8n.pt", "yolov8s.pt"),
        )
    )
    return AssetHubConfig(
        target_path=_path_string(
            config,
            "asset_hub.target_path",
            "yolov8/weights",
        ),
        cloud_manifest_url=_manifest_url(config),
        request_timeout_sec=_positive_float(
            config,
            "asset_hub.request_timeout_sec",
            5.0,
        ),
        core_models=core_models,
        allowed_extensions=extensions,
        max_manifest_bytes=_positive_int(
            config,
            "asset_hub.max_manifest_bytes",
            1_048_576,
        ),
        max_manifest_models=_positive_int(
            config,
            "asset_hub.max_manifest_models",
            10_000,
        ),
        hash_chunk_bytes=_positive_int(
            config,
            "asset_hub.hash_chunk_bytes",
            1_048_576,
        ),
    )


__all__ = [
    "AssetHubConfig",
    "load_asset_hub_config",
    "_asset_name",
]
