"""Model configuration loading for modular YOLOv8 model classes."""

from pathlib import Path
from typing import Any


def load_model_config(config: dict[str, Any] | str | Path) -> dict[str, Any]:
    """Resolve a model YAML name or preserve an already-loaded model mapping."""
    if isinstance(config, dict):
        return config

    # Imported lazily because tasks.py re-exports the modular model classes.
    from yolov8.models.tasks import yaml_model_load

    return yaml_model_load(config)


__all__ = ["load_model_config"]
