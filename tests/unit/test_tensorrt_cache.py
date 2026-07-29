from __future__ import annotations

import sys
from types import SimpleNamespace

from yolov8.deployment import tensorrt_cache as cache_module
from yolov8.deployment.tensorrt_cache import (
    TensorRTRuntimeFingerprint,
    build_tensorrt_runtime_fingerprint,
    evaluate_cached_tensorrt_engine,
    load_tensorrt_cache_settings,
)


def _config(**cache_overrides):
    cache = {
        "reuse_enabled": True,
        "require_runtime_fingerprint": True,
        "validate_engine_on_reuse": True,
    }
    cache.update(cache_overrides)
    return {
        "optimization": {
            "tensorrt_device": 0,
            "tensorrt_cache": cache,
            "tensorrt_validation": {
                "minimum_engine_bytes": 1,
                "minimum_inputs": 1,
                "minimum_outputs": 1,
            },
        }
    }


def _fingerprint(version="10.13.0"):
    return TensorRTRuntimeFingerprint(
        tensorrt_version=version,
        cuda_runtime_version="11.8",
        gpu_name="RTX 4060",
        gpu_compute_capability="8.9",
        platform_tag="Windows-AMD64",
    )


def test_runtime_fingerprint_collects_configured_cuda_device(monkeypatch):
    requested_devices = []
    fake_cuda = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 2,
        get_device_properties=lambda index: requested_devices.append(index)
        or SimpleNamespace(name="RTX 4060"),
        get_device_capability=lambda index: (8, 9),
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=fake_cuda, version=SimpleNamespace(cuda="11.8")),
    )
    monkeypatch.setitem(sys.modules, "tensorrt", SimpleNamespace(__version__="10.13.0"))
    monkeypatch.setattr(cache_module.platform, "system", lambda: "Windows")
    monkeypatch.setattr(cache_module.platform, "machine", lambda: "AMD64")

    result = build_tensorrt_runtime_fingerprint(_config())

    assert result == _fingerprint()
    assert requested_devices == [0]
    assert len(result.cache_key) == 64


def test_cache_settings_require_explicit_valid_policy():
    settings = load_tensorrt_cache_settings(_config())
    assert settings.reuse_enabled is True
    assert settings.device_index == 0

    invalid = _config(reuse_enabled="yes")
    try:
        load_tensorrt_cache_settings(invalid)
    except ValueError as exc:
        assert "reuse_enabled" in str(exc)
    else:
        raise AssertionError("invalid cache policy was accepted")


def test_cached_engine_is_invalidated_when_runtime_fingerprint_changes(monkeypatch):
    current = _fingerprint("10.13.0")
    monkeypatch.setattr(
        cache_module,
        "build_tensorrt_runtime_fingerprint",
        lambda _config: current,
    )
    monkeypatch.setattr(
        cache_module,
        "validate_tensorrt_engine",
        lambda *_args: (_ for _ in ()).throw(AssertionError("must not deserialize")),
    )

    decision = evaluate_cached_tensorrt_engine(
        "cached.engine",
        _fingerprint("10.12.0").to_dict(),
        _config(),
    )

    assert decision.reusable is False
    assert "tensorrt_version" in decision.reason
    assert decision.current_fingerprint == current


def test_matching_cached_engine_must_also_deserialize(monkeypatch):
    current = _fingerprint()
    validation = SimpleNamespace(context_created=True)
    calls = []
    monkeypatch.setattr(
        cache_module,
        "build_tensorrt_runtime_fingerprint",
        lambda _config: current,
    )
    monkeypatch.setattr(
        cache_module,
        "validate_tensorrt_engine",
        lambda path, settings: calls.append((path, settings)) or validation,
    )

    accepted = evaluate_cached_tensorrt_engine(
        "cached.engine",
        current.to_dict(),
        _config(),
    )
    rejected = evaluate_cached_tensorrt_engine(
        "cached.engine",
        None,
        _config(),
    )

    assert accepted.reusable is True
    assert accepted.engine_validation is validation
    assert calls and calls[0][0] == "cached.engine"
    assert rejected.reusable is False
    assert "no complete runtime fingerprint" in rejected.reason
