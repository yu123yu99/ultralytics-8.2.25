"""Compatibility wrapper around the unified configuration manager."""

import logging
from pathlib import Path
from typing import Union

from yolov8.utils.common.env_config import ConfigManager as UnifiedConfigManager

logger = logging.getLogger(__name__)


class ConfigManager(UnifiedConfigManager):
    """Backward-compatible wrapper that delegates to the unified config layer."""

    def __init__(self, config_path: Union[str, Path] = "config.yaml", *args, **kwargs):
        # Legacy callers may pass hot-reload related kwargs; keep them as harmless no-ops.
        self.enable_hot_reload = bool(kwargs.pop("enable_hot_reload", False))
        self.reload_interval = float(kwargs.pop("reload_interval", 0.0) or 0.0)
        self._reload_callbacks = []
        super().__init__(config_path)

    def add_reload_callback(self, callback):
        self._reload_callbacks.append(callback)

    def reload_config(self):
        self.reload()
        for callback in list(self._reload_callbacks):
            try:
                callback(self.data)
            except Exception as exc:
                logger.exception("Configuration reload callback failed: %s", exc)

    def stop_hot_reload(self):
        self.enable_hot_reload = False
