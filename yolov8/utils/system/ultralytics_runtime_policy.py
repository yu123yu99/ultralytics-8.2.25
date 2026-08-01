"""Process-local policy controls for third-party Ultralytics runtime behavior."""

from __future__ import annotations

import os
import sys
from typing import Any


ULTRALYTICS_AUTOINSTALL_ENV = "YOLO_AUTOINSTALL"
_AUTOINSTALL_MODULES = (
    "ultralytics.utils",
    "ultralytics.utils.checks",
)
_MANAGED_ENVIRONMENT = False


def _config_bool(config: Any, key: str, default: bool) -> bool:
    getter = getattr(config, "get", None)
    if not callable(getter):
        return default
    try:
        value = getter(key, default)
    except TypeError:
        value = getter(key)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off"}:
            return False
    return default


def configure_ultralytics_runtime_policy(config: Any) -> bool:
    """Apply the configured auto-install policy before importing Ultralytics.

    An explicitly supplied ``YOLO_AUTOINSTALL`` environment variable takes
    precedence. Otherwise the project-owned optional dependency policy is
    mirrored into Ultralytics' process-level setting. Already imported
    Ultralytics modules are updated as well.
    """

    global _MANAGED_ENVIRONMENT
    configured = _config_bool(
        config,
        "auto_setup.auto_install_edge_deps",
        False,
    )
    raw_environment = os.environ.get(ULTRALYTICS_AUTOINSTALL_ENV)
    if raw_environment is None or _MANAGED_ENVIRONMENT:
        enabled = configured
        os.environ[ULTRALYTICS_AUTOINSTALL_ENV] = str(enabled).lower()
        _MANAGED_ENVIRONMENT = True
    else:
        enabled = raw_environment.strip().lower() == "true"

    for module_name in _AUTOINSTALL_MODULES:
        module = sys.modules.get(module_name)
        if module is not None:
            setattr(module, "AUTOINSTALL", enabled)
    return enabled


__all__ = [
    "ULTRALYTICS_AUTOINSTALL_ENV",
    "configure_ultralytics_runtime_policy",
]
