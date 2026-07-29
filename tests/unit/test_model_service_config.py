import math

import pytest

from yolov8.utils.model.model_service_config import (
    config_get,
    resolve_model_service_config,
)


def _config(**overrides):
    values = {
        "api.model_service.oom_memory_threshold_gb": 1.0,
        "api.model_service.load_wait_timeout_sec": 0.5,
        "api.model_service.loader_shutdown_timeout_sec": 0.5,
        "api.model_service.warmup_enabled": False,
        "api.model_service.max_name_length": 32,
        "api.model_service.max_tags": 4,
        "api.model_service.max_tag_length": 16,
    }
    values.update(overrides)
    return values


class _KeywordConfig:
    def __init__(self, values):
        self.values = values

    def get(self, key, *, default=None):
        return self.values.get(key, default)


class _BrokenConfig:
    def get(self, key, default=None):
        raise ValueError("unavailable")


def test_config_get_supports_flat_nested_and_keyword_only_sources():
    assert config_get({"value": 3}, "value") == 3
    assert config_get({"api": {"model_service": {"value": 4}}}, "api.model_service.value") == 4
    assert config_get(_KeywordConfig({"value": 5}), "value") == 5
    assert config_get({}, "missing", default=6) == 6

    with pytest.raises(ValueError, match="Missing model service configuration"):
        config_get({}, "missing")
    with pytest.raises(ValueError, match="Missing model service configuration"):
        config_get(None, "missing")
    assert config_get(None, "missing", default=7) == 7
    assert config_get(_BrokenConfig(), "missing", default=8) == 8


def test_resolve_model_service_config_supports_parent_oom_fallback():
    values = _config()
    values.pop("api.model_service.oom_memory_threshold_gb")
    values["api.oom_memory_threshold_gb"] = 2.5

    resolved = resolve_model_service_config(values)

    assert resolved.oom_memory_threshold_gb == pytest.approx(2.5)
    assert resolved.load_wait_timeout_sec == pytest.approx(0.5)
    assert resolved.loader_shutdown_timeout_sec == pytest.approx(0.5)
    assert resolved.warmup_enabled is False
    assert resolved.max_name_length == 32
    assert resolved.max_tags == 4
    assert resolved.max_tag_length == 16


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("api.model_service.oom_memory_threshold_gb", -1),
        ("api.model_service.oom_memory_threshold_gb", math.inf),
        ("api.model_service.oom_memory_threshold_gb", "not-a-number"),
        ("api.model_service.load_wait_timeout_sec", 0),
        ("api.model_service.load_wait_timeout_sec", True),
        ("api.model_service.loader_shutdown_timeout_sec", -1),
        ("api.model_service.warmup_enabled", 1),
        ("api.model_service.max_name_length", 0),
        ("api.model_service.max_name_length", True),
        ("api.model_service.max_name_length", "not-an-int"),
        ("api.model_service.max_tags", -1),
        ("api.model_service.max_tag_length", 0),
    ],
)
def test_resolve_model_service_config_rejects_invalid_values(key, value):
    with pytest.raises(ValueError):
        resolve_model_service_config(_config(**{key: value}))


def test_resolve_model_service_config_requires_all_service_keys():
    values = _config()
    values.pop("api.model_service.max_tags")

    with pytest.raises(ValueError, match="max_tags"):
        resolve_model_service_config(values)


def test_resolve_model_service_config_supports_nested_mapping():
    resolved = resolve_model_service_config(
        {
            "api": {
                "model_service": {
                    "oom_memory_threshold_gb": 3.0,
                    "load_wait_timeout_sec": 2.0,
                    "loader_shutdown_timeout_sec": 1.0,
                    "warmup_enabled": True,
                    "max_name_length": 64,
                    "max_tags": 8,
                    "max_tag_length": 24,
                }
            }
        }
    )

    assert resolved.oom_memory_threshold_gb == pytest.approx(3.0)
    assert resolved.warmup_enabled is True
