from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from yolov8.utils.deployment_validation_config import (
    DeploymentPreflightConfig,
    load_deployment_preflight_config,
)


def test_nested_preflight_thresholds_are_loaded():
    settings = load_deployment_preflight_config(
        {
            "deployment": {
                "preflight": {
                    "min_model_size_mb": 0.25,
                    "max_model_size_mb": 512,
                }
            }
        }
    )

    assert settings == DeploymentPreflightConfig(
        min_model_size_mb=0.25,
        max_model_size_mb=512.0,
    )


@pytest.mark.parametrize(
    "value",
    [True, 0, -1, float("nan"), float("inf"), "bad"],
)
def test_invalid_minimum_threshold_is_rejected(value):
    with pytest.raises(ValueError, match="positive finite"):
        load_deployment_preflight_config(
            {
                "deployment.preflight.min_model_size_mb": value,
                "deployment.preflight.max_model_size_mb": 1000,
            }
        )


def test_minimum_must_be_less_than_maximum():
    with pytest.raises(ValueError, match="must be less"):
        load_deployment_preflight_config(
            {
                "deployment.preflight.min_model_size_mb": 10,
                "deployment.preflight.max_model_size_mb": 10,
            }
        )


def test_all_project_config_copies_share_preflight_settings():
    root = Path(__file__).resolve().parents[2]
    paths = [
        root / "config.example.yaml",
        root / "config.yaml",
        root / "yolov8" / "config.yaml",
        root / "yolov8" / "config" / "default_config.yaml",
    ]
    values = []
    for path in paths:
        with path.open("r", encoding="utf-8") as stream:
            values.append(yaml.safe_load(stream)["deployment"]["preflight"])

    assert all(value == values[0] for value in values[1:])
