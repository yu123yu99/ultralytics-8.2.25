# -*- coding: utf-8 -*-
"""
Core setup utilities for training.
Handles environment checks, config loading, and resource management initialization.
"""
import logging
import os
import platform
import json
from pathlib import Path
from typing import Any
from yolov8.utils.common.standardized_logger import get_logger
from yolov8.utils.config import get_config_manager
from yolov8.utils.config_validator import load_config
from yolov8.utils.resource_manager import get_resource_manager, ResourceManager

logger = get_logger(__name__)

# Global cache for singletons in this module scope
_config_instance = None
_resource_manager_instance = None


def ensure_environment_if_needed() -> None:
    """
    Ensure the execution environment is correct.
    Should be called before heavy imports.
    Also ensures offline mode settings for Ultralytics.
    """
    try:
        from yolov8.utils.env_manager import ensure_target_environment

        ensure_target_environment()
    except ImportError:
        logging.warning("Environment manager not available; ensure you are using the correct Python environment.")

    # ✅ CLEAN FIX: Directly modify Ultralytics settings.json to disable network features
    # This avoids importing ultralytics (which triggers checks) before we can configure it.
    os.environ["YOLO_VERBOSE"] = "False"
    try:
        # 1. Determine Settings Path (Standard Ultralytics Paths)
        if platform.system() == "Windows":
            config_dir = Path(os.getenv("APPDATA")) / "Ultralytics"
        else:
            config_dir = Path.home() / ".config" / "Ultralytics"

        settings_path = config_dir / "settings.json"

        # 2. Create/Update Settings
        if not config_dir.exists():
            config_dir.mkdir(parents=True, exist_ok=True)

        settings = {}
        if settings_path.exists():
            try:
                with open(settings_path, "r") as f:
                    settings = json.load(f)
            except Exception as exc:
                logger.warning("Ignoring corrupt or unreadable Ultralytics settings at %s: %s", settings_path, exc)

        # 3. Enforce Offline Mode
        needs_save = False
        # Only modify what we absolutely must to stop network calls
        updates = {
            "sync": False,  # No statistics sync
            "auto_install": False,  # No auto-installing dependencies
            "check_version": False,  # No version checking
        }

        for k, v in updates.items():
            if settings.get(k) != v:
                settings[k] = v
                needs_save = True

        # Fix uuid type if wrong (common error source)
        if "uuid" in settings and not isinstance(settings["uuid"], str):
            settings["uuid"] = "offline"  # Reset to safe value
            needs_save = True

        if needs_save:
            with open(settings_path, "w") as f:
                json.dump(settings, f, indent=2)

    except Exception as e:
        logger.warning(f"Failed to configure Ultralytics settings: {e}")


# ✅ 性能优化：添加缓存装饰器
try:
    from yolov8.utils.performance_optimizer import lru_cache_with_ttl

    PERFORMANCE_OPTIMIZER_AVAILABLE = True
except ImportError:
    PERFORMANCE_OPTIMIZER_AVAILABLE = False

    def lru_cache_with_ttl(*args, **kwargs):
        def decorator(func):
            return func

        return decorator


@lru_cache_with_ttl(maxsize=1, ttl=3600)  # 缓存1小时
def get_config() -> Any:
    """
    Get the configuration object (ConfigManager or SystemConfig).
    Uses caching to avoid reloading (with TTL cache decorator).
    """
    global _config_instance
    if _config_instance is None:
        try:
            # Prefer ConfigManager
            _config_instance = get_config_manager()
            logger.info("Configuration loaded and validated successfully")
        except Exception as e:
            logger.warning(f"Failed to load ConfigManager: {e}, falling back to SystemConfig")
            _config_instance = load_config()
            logger.info("Configuration loaded and validated successfully (fallback)")
    return _config_instance


def get_shared_resource_manager() -> ResourceManager:
    """
    Get the shared resource manager instance.
    """
    global _resource_manager_instance
    if _resource_manager_instance is None:
        _resource_manager_instance = get_resource_manager()
    return _resource_manager_instance
