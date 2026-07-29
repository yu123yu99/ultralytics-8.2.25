"""TensorRT runtime fingerprinting and cached-engine compatibility checks."""

from __future__ import annotations

import hashlib
import json
import platform
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from yolov8.deployment.tensorrt_validation import (
    TensorRTEngineValidationResult,
    load_tensorrt_validation_settings,
    validate_tensorrt_engine,
)


@dataclass(frozen=True)
class TensorRTCacheSettings:
    """Config-backed policy for reusing serialized TensorRT engines."""

    reuse_enabled: bool
    require_runtime_fingerprint: bool
    validate_engine_on_reuse: bool
    device_index: int


@dataclass(frozen=True)
class TensorRTRuntimeFingerprint:
    """Runtime and GPU attributes that determine engine portability."""

    tensorrt_version: str
    cuda_runtime_version: str
    gpu_name: str
    gpu_compute_capability: str
    platform_tag: str

    def to_dict(self) -> dict[str, str]:
        return {
            "tensorrt_version": self.tensorrt_version,
            "cuda_runtime_version": self.cuda_runtime_version,
            "gpu_name": self.gpu_name,
            "gpu_compute_capability": self.gpu_compute_capability,
            "platform_tag": self.platform_tag,
        }

    @property
    def cache_key(self) -> str:
        payload = json.dumps(
            self.to_dict(), ensure_ascii=True, sort_keys=True, separators=(",", ":")
        ).encode("ascii")
        return hashlib.sha256(payload).hexdigest()

    @classmethod
    def from_mapping(cls, value: Any) -> "TensorRTRuntimeFingerprint | None":
        if not isinstance(value, Mapping):
            return None
        field_names = (
            "tensorrt_version",
            "cuda_runtime_version",
            "gpu_name",
            "gpu_compute_capability",
            "platform_tag",
        )
        normalized = {name: str(value.get(name, "")).strip() for name in field_names}
        if any(not normalized[name] for name in field_names):
            return None
        return cls(**normalized)


@dataclass(frozen=True)
class TensorRTCacheDecision:
    """Result of evaluating whether a cached engine may be reused."""

    reusable: bool
    reason: str
    current_fingerprint: TensorRTRuntimeFingerprint | None = None
    engine_validation: TensorRTEngineValidationResult | None = None


def _read_config_value(config: Any, key: str) -> Any:
    if isinstance(config, Mapping):
        value: Any = config
        for part in key.split("."):
            if not isinstance(value, Mapping) or part not in value:
                return None
            value = value[part]
        return value
    if config is None or not hasattr(config, "get"):
        return None
    try:
        return config.get(key, None)
    except TypeError:
        return config.get(key)


def _required_bool(config: Any, key: str) -> bool:
    value = _read_config_value(config, key)
    if not isinstance(value, bool):
        raise ValueError(f"TensorRT cache config must be boolean: {key}")
    return value


def _required_device_index(config: Any, key: str) -> int:
    value = _read_config_value(config, key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"TensorRT device index must be a non-negative integer: {key}")
    return value


def load_tensorrt_cache_settings(config: Any) -> TensorRTCacheSettings:
    """Load TensorRT cache policy from the unified configuration layer."""

    prefix = "optimization.tensorrt_cache"
    return TensorRTCacheSettings(
        reuse_enabled=_required_bool(config, f"{prefix}.reuse_enabled"),
        require_runtime_fingerprint=_required_bool(
            config, f"{prefix}.require_runtime_fingerprint"
        ),
        validate_engine_on_reuse=_required_bool(
            config, f"{prefix}.validate_engine_on_reuse"
        ),
        device_index=_required_device_index(config, "optimization.tensorrt_device"),
    )


def build_tensorrt_runtime_fingerprint(
    config: Any,
) -> TensorRTRuntimeFingerprint:
    """Collect the TensorRT, CUDA, platform, and GPU identity for one export device."""

    settings = load_tensorrt_cache_settings(config)
    try:
        import tensorrt as trt
        import torch
    except ImportError as exc:
        raise RuntimeError("TensorRT runtime fingerprint dependencies are unavailable") from exc

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable for TensorRT runtime fingerprinting")
    if settings.device_index >= torch.cuda.device_count():
        raise RuntimeError(
            "Configured TensorRT device index is unavailable: "
            f"{settings.device_index} >= {torch.cuda.device_count()}"
        )

    properties = torch.cuda.get_device_properties(settings.device_index)
    capability = torch.cuda.get_device_capability(settings.device_index)
    return TensorRTRuntimeFingerprint(
        tensorrt_version=str(trt.__version__),
        cuda_runtime_version=str(torch.version.cuda or "unknown"),
        gpu_name=str(properties.name),
        gpu_compute_capability=f"{int(capability[0])}.{int(capability[1])}",
        platform_tag=f"{platform.system()}-{platform.machine()}",
    )


def evaluate_cached_tensorrt_engine(
    engine_path: str | Path,
    recorded_fingerprint: Any,
    config: Any,
) -> TensorRTCacheDecision:
    """Decide whether a cached engine is compatible and loadable in this runtime."""

    settings = load_tensorrt_cache_settings(config)
    if not settings.reuse_enabled:
        return TensorRTCacheDecision(False, "TensorRT cache reuse is disabled")

    current = build_tensorrt_runtime_fingerprint(config)
    recorded = TensorRTRuntimeFingerprint.from_mapping(recorded_fingerprint)
    if recorded is None and settings.require_runtime_fingerprint:
        return TensorRTCacheDecision(
            False,
            "cached TensorRT engine has no complete runtime fingerprint",
            current,
        )
    if recorded is not None and recorded != current:
        changed = [
            key
            for key, value in current.to_dict().items()
            if recorded.to_dict().get(key) != value
        ]
        return TensorRTCacheDecision(
            False,
            f"cached TensorRT runtime fingerprint changed: {', '.join(changed)}",
            current,
        )

    if not settings.validate_engine_on_reuse:
        return TensorRTCacheDecision(True, "runtime fingerprint accepted", current)

    try:
        validation = validate_tensorrt_engine(
            engine_path,
            load_tensorrt_validation_settings(config),
        )
    except Exception as exc:
        return TensorRTCacheDecision(
            False,
            f"cached TensorRT engine validation failed: {exc}",
            current,
        )
    return TensorRTCacheDecision(
        True,
        "runtime fingerprint and engine validation accepted",
        current,
        validation,
    )


__all__ = [
    "TensorRTCacheDecision",
    "TensorRTCacheSettings",
    "TensorRTRuntimeFingerprint",
    "build_tensorrt_runtime_fingerprint",
    "evaluate_cached_tensorrt_engine",
    "load_tensorrt_cache_settings",
]
