import logging
from pathlib import Path

import yaml

from yolov8.core import predict as predict_module
from yolov8.utils.prediction_cache import PredictionCache


class _Config:
    def __init__(self, values):
        self.values = values

    def get(self, key, default=None):
        return self.values.get(key, default)


def test_prediction_cache_uses_nested_configuration(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        predict_module,
        "create_prediction_cache",
        lambda **kwargs: captured.update(kwargs) or object(),
    )
    config = _Config(
        {
            "prediction.cache.enabled": True,
            "prediction.cache.max_size": 23,
            "prediction.cache.ttl": 45,
            "prediction.cache.dir": "custom-cache",
            "prediction.cache.hash_method": "sha512",
        }
    )

    result = predict_module._create_prediction_cache_from_config(
        config, logging.getLogger("test")
    )

    assert result is not None
    assert captured["max_size"] == 23
    assert captured["ttl"] == 45
    assert captured["cache_dir"] == "custom-cache"
    assert captured["hash_method"] == "sha512"


def test_prediction_cache_supports_legacy_enable_and_ttl_keys(monkeypatch):
    captured = {}
    monkeypatch.setattr(
        predict_module,
        "create_prediction_cache",
        lambda **kwargs: captured.update(kwargs) or object(),
    )
    config = _Config(
        {
            "prediction.enable_cache": True,
            "prediction.cache_ttl": 91,
        }
    )

    result = predict_module._create_prediction_cache_from_config(
        config, logging.getLogger("test")
    )

    assert result is not None
    assert captured["ttl"] == 91
    assert captured["hash_method"] == "sha256"


def test_nested_disabled_value_overrides_legacy_enabled_value(monkeypatch):
    monkeypatch.setattr(
        predict_module,
        "create_prediction_cache",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("must stay disabled")),
    )
    config = _Config(
        {
            "prediction.cache.enabled": False,
            "prediction.enable_cache": True,
        }
    )

    assert (
        predict_module._create_prediction_cache_from_config(
            config, logging.getLogger("test")
        )
        is None
    )


def test_prediction_cache_rejects_weak_hash_algorithm(tmp_path, caplog):
    caplog.set_level(logging.WARNING)
    cache = PredictionCache(
        cache_dir=str(tmp_path),
        hash_method="md5",
        enable_disk=False,
        logger=logging.getLogger("prediction-cache-test"),
    )

    key = cache._make_key("image.jpg", conf=0.25)

    assert cache.hash_method == "sha256"
    assert len(key) == 64
    assert "已回退为 sha256" in caplog.text


def test_all_runtime_configs_define_secure_prediction_cache_settings():
    root = Path(__file__).parents[2]
    paths = [
        root / "config.yaml",
        root / "config.example.yaml",
        root / "yolov8" / "config.yaml",
        root / "yolov8" / "config" / "default_config.yaml",
    ]

    for path in paths:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        cache = data["prediction"]["cache"]
        assert isinstance(cache["enabled"], bool)
        assert cache["hash_method"] == "sha256"
        assert int(cache["max_size"]) > 0
        assert float(cache["ttl"]) > 0
