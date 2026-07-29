from pathlib import Path

import yaml

from yolov8.deployment.healthcheck_config import (
    HealthCheckConfig,
    resolve_healthcheck_config,
)


CONFIG_PATHS = (
    Path("config.yaml"),
    Path("config.example.yaml"),
    Path("config.yaml.stable"),
    Path("yolov8/config.yaml"),
    Path("yolov8/config/default_config.yaml"),
)


def test_healthcheck_config_defaults_without_a_config():
    assert resolve_healthcheck_config(None) == HealthCheckConfig()


def test_healthcheck_config_supports_nested_and_legacy_keys():
    nested = {
        "api": {
            "oom_memory_threshold_gb": 2.5,
            "health": {
                "memory_usage_threshold_pct": 82.0,
                "gpu_device_index": 1,
                "require_ready_model": False,
            },
        }
    }
    legacy = {
        "api.oom_memory_threshold_gb": 3.0,
        "api.memory_usage_threshold_pct": 75.0,
    }

    assert resolve_healthcheck_config(nested) == HealthCheckConfig(
        gpu_memory_threshold_gb=2.5,
        memory_usage_threshold_pct=82.0,
        gpu_device_index=1,
        require_ready_model=False,
    )
    assert resolve_healthcheck_config(legacy) == HealthCheckConfig(
        gpu_memory_threshold_gb=3.0,
        memory_usage_threshold_pct=75.0,
        gpu_device_index=0,
        require_ready_model=True,
    )


def test_healthcheck_config_rejects_invalid_values():
    config = {
        "api.health.gpu_memory_threshold_gb": float("nan"),
        "api.health.memory_usage_threshold_pct": 101,
        "api.health.gpu_device_index": 1.5,
        "api.health.require_ready_model": "yes",
    }

    assert resolve_healthcheck_config(config) == HealthCheckConfig()


def test_healthcheck_settings_match_across_all_project_configs():
    settings = []
    for path in CONFIG_PATHS:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        settings.append(resolve_healthcheck_config(data))

    assert all(item == settings[0] for item in settings[1:])
    assert settings[0] == HealthCheckConfig()
