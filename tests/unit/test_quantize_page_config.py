from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from yolov8.gui.widgets.quantize_page_config import (
    QuantizePageConfig,
    load_quantize_page_config,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CANONICAL_CONFIGS = (
    PROJECT_ROOT / "config.yaml",
    PROJECT_ROOT / "config.example.yaml",
    PROJECT_ROOT / "yolov8" / "config.yaml",
    PROJECT_ROOT / "yolov8" / "config" / "default_config.yaml",
)


class DictConfig:
    def __init__(self, data):
        self.data = data

    def get(self, key, default=None):
        value = self.data
        for part in key.split("."):
            if not isinstance(value, dict) or part not in value:
                return default
            value = value[part]
        return value


@pytest.mark.parametrize("config_path", CANONICAL_CONFIGS)
def test_canonical_configs_define_quantize_page(config_path: Path) -> None:
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    assert load_quantize_page_config(DictConfig(payload)) == QuantizePageConfig(
        model_dialog_initial_dir=".",
        calibration_dialog_initial_dir=".",
        shutdown_timeout_ms=3000,
    )


@pytest.mark.parametrize(
    "data",
    [
        {},
        {
            "quantize_page": {
                "model_dialog_initial_dir": "",
                "calibration_dialog_initial_dir": ".",
                "shutdown_timeout_ms": 3000,
            }
        },
        {
            "quantize_page": {
                "model_dialog_initial_dir": ".",
                "calibration_dialog_initial_dir": "",
                "shutdown_timeout_ms": 3000,
            }
        },
        {
            "quantize_page": {
                "model_dialog_initial_dir": ".",
                "calibration_dialog_initial_dir": ".",
                "shutdown_timeout_ms": True,
            }
        },
        {
            "quantize_page": {
                "model_dialog_initial_dir": ".",
                "calibration_dialog_initial_dir": ".",
                "shutdown_timeout_ms": 0,
            }
        },
    ],
)
def test_quantize_page_config_rejects_invalid_values(data) -> None:
    with pytest.raises((KeyError, ValueError)):
        load_quantize_page_config(DictConfig(data))


def test_quantize_page_config_supports_positional_getter() -> None:
    values = {
        "quantize_page.model_dialog_initial_dir": "models",
        "quantize_page.calibration_dialog_initial_dir": "data",
        "quantize_page.shutdown_timeout_ms": 1200,
    }

    class PositionalConfig:
        def get(self, key, default, /):
            return values.get(key, default)

    assert load_quantize_page_config(PositionalConfig()) == QuantizePageConfig(
        "models",
        "data",
        1200,
    )


def test_quantize_page_config_requires_getter() -> None:
    with pytest.raises(ValueError, match="provide get"):
        load_quantize_page_config(object())
