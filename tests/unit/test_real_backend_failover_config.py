from __future__ import annotations

from pathlib import Path

import pytest

from yolov8.simulation.real_backend_failover_config import (
    RealBackendFailoverDrillSettings,
    build_real_drill_config_overlay,
)


class _Config:
    def __init__(self, config_path: Path, values: dict) -> None:
        self.config_path = str(config_path)
        self._values = values

    def get(self, key: str, default=None):
        value = self._values
        for part in key.split("."):
            if not isinstance(value, dict) or part not in value:
                return default
            value = value[part]
        return value


def _config(tmp_path: Path) -> _Config:
    image = tmp_path / "sample.jpg"
    image.write_bytes(b"image")
    config_path = tmp_path / "config.yaml"
    config_path.write_text("source: unchanged\n", encoding="utf-8")
    return _Config(
        config_path,
        {
            "auto_setup": {"auto_install_edge_deps": True},
            "model": {"auto_download": True},
            "prediction": {"save": True, "model_path": "model.pt"},
            "inference": {
                "model_cache_enabled": True,
                "backend_policy": {
                    "real_drill": {
                        "image": str(image),
                        "emergency_backend": "openvino",
                        "recovery_initial_delay_sec": 0.1,
                        "recovery_retry_interval_sec": 0.2,
                        "recovery_max_retry_interval_sec": 0.4,
                        "recovery_backoff_multiplier": 2.0,
                        "recovery_timeout_sec": 2.0,
                        "poll_interval_sec": 0.01,
                    },
                    "recovery": {"enabled": False},
                    "observability": {
                        "enabled": False,
                        "notifications_enabled": True,
                    },
                },
            },
        },
    )


def test_real_drill_settings_and_overlay_are_config_driven_and_read_only(
    tmp_path,
) -> None:
    config = _config(tmp_path)
    settings = RealBackendFailoverDrillSettings.from_config(config)
    overlay = build_real_drill_config_overlay(config, settings)

    assert settings.image == (tmp_path / "sample.jpg").resolve()
    assert settings.emergency_backend == "openvino"
    assert settings.recovery_timeout_sec == 2.0
    assert overlay.get("inference.backend_policy.recovery.enabled") is True
    assert overlay.get("inference.backend_policy.recovery.initial_delay_sec") == 0.1
    assert overlay.get("inference.backend_policy.observability.enabled") is True
    assert (
        overlay.get("inference.backend_policy.observability.notifications_enabled")
        is False
    )
    assert overlay.get("inference.model_cache_enabled") is False
    assert overlay.get("model.auto_download") is False
    assert overlay.get_model_path() == "model.pt"
    assert config.get("inference.backend_policy.recovery.enabled") is False
    assert (
        config.get("inference.backend_policy.observability.notifications_enabled")
        is True
    )
    assert overlay.config_path == config.config_path
    assert not hasattr(overlay, "save")


def test_real_drill_settings_reject_timeout_not_after_initial_delay(
    tmp_path,
) -> None:
    config = _config(tmp_path)
    config._values["inference"]["backend_policy"]["real_drill"].update(
        {
            "recovery_initial_delay_sec": 2.0,
            "recovery_timeout_sec": 2.0,
        }
    )

    with pytest.raises(ValueError, match="recovery_timeout_sec"):
        RealBackendFailoverDrillSettings.from_config(config)


def test_real_drill_settings_reject_missing_sample_image(tmp_path) -> None:
    config = _config(tmp_path)
    config._values["inference"]["backend_policy"]["real_drill"]["image"] = str(
        tmp_path / "missing.jpg"
    )

    with pytest.raises(ValueError, match="does not exist"):
        RealBackendFailoverDrillSettings.from_config(config)


def test_real_drill_asset_falls_back_to_runtime_root(tmp_path) -> None:
    config = _config(tmp_path)
    config._values["inference"]["backend_policy"]["real_drill"]["image"] = (
        "data/samples/bus.jpg"
    )

    settings = RealBackendFailoverDrillSettings.from_config(config)

    assert settings.image.is_file()
    assert settings.image.as_posix().endswith("/data/samples/bus.jpg")
