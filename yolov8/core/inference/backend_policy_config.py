"""Configuration contract for production inference backend selection."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from yolov8.utils.auto_tuner_backends import normalize_backend
from yolov8.utils.common.runtime_paths import resolve_configured_path


_CONFIG_PREFIX = "inference.backend_policy"
_ADMISSIONS = frozenset({"production", "emergency", "experimental"})
_ACCEPTANCE_STATUSES = frozenset({"passed", "failed", "not_run"})


def _config_get(config: Any, key: str, default: Any) -> Any:
    if isinstance(config, Mapping):
        value: Any = config
        for part in key.split("."):
            if not isinstance(value, Mapping) or part not in value:
                return default
            value = value[part]
        return value
    if config is None or not hasattr(config, "get"):
        return default
    sentinel = object()
    try:
        value = config.get(key, sentinel)
    except TypeError:
        value = config.get(key, default=sentinel)
    return default if value is sentinel else value


def _optional_bool(config: Any, key: str, default: bool) -> bool:
    value = _config_get(config, key, default)
    if not isinstance(value, bool):
        raise ValueError(f"{key} 必须是布尔值")
    return value


def _required_text(value: Any, key: str) -> str:
    normalized = str(value or "").strip()
    if not normalized:
        raise ValueError(f"{key} 不能为空")
    return normalized


def infer_backend_from_artifact(artifact: str | Path) -> str:
    """Infer a supported backend name from an artifact path."""

    path = Path(artifact)
    if path.is_dir() or path.suffix.casefold() in {"", ".xml"}:
        return "openvino"
    suffix_backends = {
        ".engine": "tensorrt",
        ".onnx": "onnx",
        ".pt": "pytorch",
        ".pth": "pytorch",
    }
    try:
        return suffix_backends[path.suffix.casefold()]
    except KeyError as exc:
        raise ValueError(
            f"无法从模型产物后缀识别推理后端: {path.suffix or '<none>'}"
        ) from exc


@dataclass(frozen=True)
class ProductionBackendCandidate:
    """One configured backend candidate in automatic fallback order."""

    backend: str
    artifact: Path
    device: str
    admission: str
    acceptance: str
    enabled: bool

    @property
    def automatic_tier(self) -> str:
        if self.admission == "production" and self.acceptance == "passed":
            return "production"
        if self.admission == "emergency":
            return "emergency"
        return "blocked"


@dataclass(frozen=True)
class ProductionBackendPolicySettings:
    """All configurable production backend policy values."""

    enabled: bool
    health_check_on_startup: bool
    enable_emergency_fallback: bool
    allow_experimental_automatic: bool
    expected_input_size: Any
    candidates: tuple[ProductionBackendCandidate, ...]

    @classmethod
    def from_config(cls, config: Any) -> "ProductionBackendPolicySettings":
        enabled = _optional_bool(config, f"{_CONFIG_PREFIX}.enabled", False)
        raw_candidates = _config_get(
            config,
            f"{_CONFIG_PREFIX}.candidates",
            (),
        )
        if isinstance(raw_candidates, (str, bytes)) or not isinstance(
            raw_candidates,
            Sequence,
        ):
            raise ValueError(f"{_CONFIG_PREFIX}.candidates 必须是候选列表")
        candidates = tuple(
            _parse_candidate(item, index=index, config=config)
            for index, item in enumerate(raw_candidates)
        )
        if enabled and not candidates:
            raise ValueError(f"{_CONFIG_PREFIX}.candidates 不能为空")
        return cls(
            enabled=enabled,
            health_check_on_startup=_optional_bool(
                config,
                f"{_CONFIG_PREFIX}.health_check_on_startup",
                True,
            ),
            enable_emergency_fallback=_optional_bool(
                config,
                f"{_CONFIG_PREFIX}.enable_emergency_fallback",
                False,
            ),
            allow_experimental_automatic=_optional_bool(
                config,
                f"{_CONFIG_PREFIX}.allow_experimental_automatic",
                False,
            ),
            expected_input_size=_config_get(config, "prediction.imgsz", None),
            candidates=candidates,
        )


def _parse_candidate(
    raw_candidate: Any,
    *,
    index: int,
    config: Any,
) -> ProductionBackendCandidate:
    key = f"{_CONFIG_PREFIX}.candidates[{index}]"
    if not isinstance(raw_candidate, Mapping):
        raise ValueError(f"{key} 必须是映射")
    backend = normalize_backend(_required_text(raw_candidate.get("backend"), f"{key}.backend"))
    artifact_text = _required_text(raw_candidate.get("artifact"), f"{key}.artifact")
    artifact = resolve_configured_path(artifact_text, config=config).resolve()
    if not artifact.exists():
        runtime_artifact = resolve_configured_path(artifact_text).resolve()
        if runtime_artifact.exists():
            artifact = runtime_artifact
    inferred_backend = infer_backend_from_artifact(artifact)
    if inferred_backend != backend:
        raise ValueError(
            f"{key}.backend 与产物格式不一致: {backend} != {inferred_backend}"
        )
    device = _required_text(raw_candidate.get("device"), f"{key}.device")
    admission = _required_text(
        raw_candidate.get("admission"),
        f"{key}.admission",
    ).casefold()
    if admission not in _ADMISSIONS:
        raise ValueError(
            f"{key}.admission 必须是: {', '.join(sorted(_ADMISSIONS))}"
        )
    acceptance = _required_text(
        raw_candidate.get("acceptance"),
        f"{key}.acceptance",
    ).casefold()
    if acceptance not in _ACCEPTANCE_STATUSES:
        raise ValueError(
            f"{key}.acceptance 必须是: "
            f"{', '.join(sorted(_ACCEPTANCE_STATUSES))}"
        )
    enabled = raw_candidate.get("enabled")
    if not isinstance(enabled, bool):
        raise ValueError(f"{key}.enabled 必须是布尔值")
    return ProductionBackendCandidate(
        backend=backend,
        artifact=artifact,
        device=device,
        admission=admission,
        acceptance=acceptance,
        enabled=enabled,
    )


__all__ = [
    "ProductionBackendCandidate",
    "ProductionBackendPolicySettings",
    "infer_backend_from_artifact",
]
