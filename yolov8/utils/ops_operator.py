"""Shared operator resolution helpers for ops workflows."""

from __future__ import annotations

from yolov8.utils.common.env_config import get_config_manager

_OPERATOR_CONFIG_KEYS = ("ops.default_operator", "operator.default_name")


def resolve_ops_operator(operator: str | None = None, *, fallback: str = "") -> str:
    """Resolve an operator label from explicit input or the unified config layer."""

    explicit = str(operator or "").strip()
    if explicit:
        return explicit

    cfg = get_config_manager()
    for key in _OPERATOR_CONFIG_KEYS:
        value = cfg.get(key, "")
        resolved = str(value or "").strip()
        if resolved:
            return resolved
    return str(fallback or "").strip()
