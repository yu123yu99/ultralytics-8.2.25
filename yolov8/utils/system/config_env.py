"""Environment-variable overrides shared by all configuration loaders."""

from __future__ import annotations

import os
from typing import Any


def parse_env_override_value(value: str) -> str | bool | int | float:
    """Parse one scalar environment value without guessing compound types."""
    text = value.strip()
    lowered = text.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if text and text.lstrip("+-").isdigit():
        return int(text)
    if any(marker in lowered for marker in (".", "e")):
        try:
            return float(text)
        except ValueError:
            pass
    return text


def apply_env_overrides(config: dict[str, Any]) -> dict[str, Any]:
    """Apply ``YOLO_<SECTION>_<KEY>`` overrides to an existing config mapping."""
    for env_key, env_value in os.environ.items():
        if not env_key.startswith("YOLO_"):
            continue

        parts = env_key[5:].lower().split("_")
        if len(parts) < 2:
            continue

        section = parts[0]
        key = "_".join(parts[1:])
        section_config = config.get(section)
        if isinstance(section_config, dict):
            section_config[key] = parse_env_override_value(env_value)

    return config


__all__ = ["apply_env_overrides", "parse_env_override_value"]
