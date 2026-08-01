from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from yolov8.core.inference import inference_engine as engine_module
from yolov8.core.inference.backend_policy import (
    BackendPolicyError,
    ProductionBackendPolicy,
)
from yolov8.core.inference.backend_policy_config import (
    ProductionBackendCandidate,
    ProductionBackendPolicySettings,
)
from yolov8.core.inference.backend_recovery import BackendRecoverySettings
from yolov8.core.inference.backend_observability import (
    BackendObservabilitySettings,
)
from yolov8.core.inference.inference_engine import InferenceEngine


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class _Config:
    def __init__(self, values: dict):
        self._values = values

    def get(self, key: str, default=None):
        value = self._values
        for part in key.split("."):
            if not isinstance(value, dict) or part not in value:
                return default
            value = value[part]
        return value


def _candidate(
    tmp_path: Path,
    backend: str,
    *,
    admission: str = "production",
    acceptance: str = "passed",
    enabled: bool = True,
) -> ProductionBackendCandidate:
    suffixes = {
        "onnx": ".onnx",
        "openvino": ".xml",
        "pytorch": ".pt",
        "tensorrt": ".engine",
    }
    artifact = tmp_path / f"{backend}{suffixes[backend]}"
    artifact.write_bytes(b"stub")
    return ProductionBackendCandidate(
        backend=backend,
        artifact=artifact,
        device="cpu",
        admission=admission,
        acceptance=acceptance,
        enabled=enabled,
    )


def _settings(
    candidates: tuple[ProductionBackendCandidate, ...],
    *,
    emergency: bool = True,
    experimental: bool = False,
) -> ProductionBackendPolicySettings:
    return ProductionBackendPolicySettings(
        enabled=True,
        health_check_on_startup=False,
        enable_emergency_fallback=emergency,
        allow_experimental_automatic=experimental,
        expected_input_size=640,
        candidates=candidates,
    )


def _ready_policy(
    settings: ProductionBackendPolicySettings,
) -> ProductionBackendPolicy:
    return ProductionBackendPolicy(
        settings,
        dependency_checker=lambda _backend: (True, "dependency ready"),
        device_checker=lambda _device: (True, "device ready"),
    )


def test_policy_falls_back_to_second_production_candidate(tmp_path) -> None:
    pytorch = _candidate(tmp_path, "pytorch")
    onnx = _candidate(tmp_path, "onnx")
    policy = _ready_policy(_settings((pytorch, onnx)))
    attempted = []

    def loader(candidate: ProductionBackendCandidate) -> None:
        attempted.append(candidate.backend)
        if candidate.backend == "pytorch":
            raise RuntimeError("primary failed")

    selection = policy.load(loader)

    assert attempted == ["pytorch", "onnx"]
    assert selection.candidate.backend == "onnx"
    assert selection.degraded is False
    assert selection.attempts[0].status == "load_failed"
    assert selection.attempts[1].status == "selected"


def test_policy_uses_emergency_only_after_production_fails(tmp_path) -> None:
    pytorch = _candidate(tmp_path, "pytorch")
    openvino = _candidate(
        tmp_path,
        "openvino",
        admission="emergency",
        acceptance="failed",
    )
    policy = _ready_policy(_settings((pytorch, openvino)))

    def loader(candidate: ProductionBackendCandidate) -> None:
        if candidate.backend == "pytorch":
            raise RuntimeError("production failed")

    selection = policy.load(loader)

    assert selection.candidate.backend == "openvino"
    assert selection.degraded is True


def test_recovery_policy_never_reselects_emergency_candidate(tmp_path) -> None:
    pytorch = _candidate(tmp_path, "pytorch")
    openvino = _candidate(
        tmp_path,
        "openvino",
        admission="emergency",
        acceptance="failed",
    )
    policy = _ready_policy(_settings((pytorch, openvino)))
    attempted = []

    def loader(candidate: ProductionBackendCandidate) -> None:
        attempted.append(candidate.backend)
        raise RuntimeError("production unavailable")

    with pytest.raises(BackendPolicyError):
        policy.load_production(loader)

    assert attempted == ["pytorch"]


def test_failed_experimental_tensorrt_is_never_automatic(tmp_path) -> None:
    tensorrt = _candidate(
        tmp_path,
        "tensorrt",
        admission="experimental",
        acceptance="failed",
    )
    policy = _ready_policy(
        _settings((tensorrt,), experimental=True),
    )

    report = policy.inspect()[0]

    assert report.status == "blocked"
    with pytest.raises(BackendPolicyError):
        policy.load(lambda _candidate: pytest.fail("must not load TensorRT"))


def test_policy_config_resolves_candidates_and_rejects_format_mismatch(
    tmp_path,
) -> None:
    artifact = tmp_path / "model.onnx"
    artifact.write_bytes(b"stub")
    values = {
        "prediction": {"imgsz": 640},
        "inference": {
            "backend_policy": {
                "enabled": True,
                "health_check_on_startup": False,
                "enable_emergency_fallback": False,
                "allow_experimental_automatic": False,
                "candidates": [
                    {
                        "backend": "onnx",
                        "artifact": str(artifact),
                        "device": "cpu",
                        "admission": "production",
                        "acceptance": "passed",
                        "enabled": True,
                    }
                ],
            }
        },
    }

    settings = ProductionBackendPolicySettings.from_config(_Config(values))

    assert settings.candidates[0].artifact == artifact.resolve()
    values["inference"]["backend_policy"]["candidates"][0]["backend"] = "pytorch"
    with pytest.raises(ValueError, match="产物格式"):
        ProductionBackendPolicySettings.from_config(_Config(values))


def test_inference_engine_uses_policy_and_preserves_explicit_override(
    tmp_path,
    monkeypatch,
) -> None:
    pytorch = _candidate(tmp_path, "pytorch")
    onnx = _candidate(tmp_path, "onnx")
    policy = _ready_policy(_settings((pytorch, onnx)))
    monkeypatch.setattr(
        engine_module.ProductionBackendPolicy,
        "from_config",
        classmethod(lambda cls, _config: policy),
    )
    engine = InferenceEngine(_Config({}))
    attempted = []

    def fake_load(path: str, *, runtime_device: str | None = None) -> None:
        attempted.append((Path(path).suffix, runtime_device))
        if Path(path).suffix == ".pt":
            raise RuntimeError("primary failed")

    monkeypatch.setattr(engine, "_load_model_candidate", fake_load)

    engine.load_model()

    assert attempted == [(".pt", "cpu"), (".onnx", "cpu")]
    assert engine.active_backend == "onnx"
    assert engine.active_backend_device == "cpu"
    assert engine.backend_policy_status is not None

    explicit_engine = tmp_path / "manual.engine"
    explicit_engine.write_bytes(b"stub")
    engine.load_model(str(explicit_engine))

    assert attempted[-1] == (".engine", None)
    assert engine.active_backend == "tensorrt"
    assert engine.active_backend_device is None
    assert engine.backend_policy_status is None

    engine.load_model(str(explicit_engine), runtime_device="cuda:1")
    assert attempted[-1] == (".engine", "cuda:1")
    assert engine.active_backend_device == "cuda:1"

    engine.load_model(runtime_device="cuda:1")
    assert attempted[-2:] == [(".pt", "cuda:1"), (".onnx", "cuda:1")]
    assert engine.active_backend == "onnx"
    assert engine.active_backend_device == "cuda:1"
    engine.release()


def test_default_policy_keeps_failed_tensorrt_disabled() -> None:
    config_files = (
        PROJECT_ROOT / "config.example.yaml",
        PROJECT_ROOT / "yolov8" / "config.yaml",
        PROJECT_ROOT / "yolov8" / "config" / "default_config.yaml",
    )

    for config_file in config_files:
        payload = yaml.safe_load(config_file.read_text(encoding="utf-8"))
        policy = payload["inference"]["backend_policy"]
        tensorrt = next(
            item
            for item in policy["candidates"]
            if item["backend"] == "tensorrt"
        )
        assert policy["allow_experimental_automatic"] is False
        assert tensorrt == {
            "backend": "tensorrt",
            "artifact": "yolov8/yolov8n_fp16_d4b2f538.engine",
            "device": "cuda:0",
            "admission": "experimental",
            "acceptance": "failed",
            "enabled": False,
        }


def test_default_policy_has_verified_cpu_fallback() -> None:
    config_files = (
        PROJECT_ROOT / "config.example.yaml",
        PROJECT_ROOT / "yolov8" / "config.yaml",
        PROJECT_ROOT / "yolov8" / "config" / "default_config.yaml",
    )

    for config_file in config_files:
        payload = yaml.safe_load(config_file.read_text(encoding="utf-8"))
        settings = ProductionBackendPolicySettings.from_config(payload)
        settings = replace(settings, health_check_on_startup=False)
        policy = ProductionBackendPolicy(
            settings,
            dependency_checker=lambda _backend: (True, "ready"),
            device_checker=lambda device: (
                device == "cpu",
                "CPU ready" if device == "cpu" else "CUDA unavailable",
            ),
        )
        loaded = []

        selection = policy.load(
            lambda candidate: loaded.append(
                (candidate.backend, candidate.device)
            )
        )

        assert loaded == [("pytorch", "cpu")]
        assert selection.candidate.backend == "pytorch"
        assert selection.candidate.device == "cpu"
        assert selection.candidate.acceptance == "passed"
        assert selection.degraded is False


def test_default_policy_retains_accepted_openvino_as_last_resort_emergency() -> None:
    config_files = (
        PROJECT_ROOT / "config.example.yaml",
        PROJECT_ROOT / "yolov8" / "config.yaml",
        PROJECT_ROOT / "yolov8" / "config" / "default_config.yaml",
    )

    for config_file in config_files:
        payload = yaml.safe_load(config_file.read_text(encoding="utf-8"))
        policy = payload["inference"]["backend_policy"]
        candidates = policy["candidates"]
        emergency_candidates = [
            (index, candidate)
            for index, candidate in enumerate(candidates)
            if candidate["admission"] == "emergency"
            and candidate["enabled"]
        ]

        assert policy["enable_emergency_fallback"] is True
        assert emergency_candidates == [
            (
                3,
                {
                    "backend": "openvino",
                    "artifact": "assets/yolov8n_openvino_model",
                    "device": "cpu",
                    "admission": "emergency",
                    "acceptance": "passed",
                    "enabled": True,
                },
            )
        ]
        assert all(
            candidate["admission"] == "production"
            and candidate["acceptance"] == "passed"
            and candidate["enabled"]
            for candidate in candidates[: emergency_candidates[0][0]]
        )


def test_default_policy_enables_bounded_automatic_recovery() -> None:
    config_files = (
        PROJECT_ROOT / "config.example.yaml",
        PROJECT_ROOT / "yolov8" / "config.yaml",
        PROJECT_ROOT / "yolov8" / "config" / "default_config.yaml",
    )

    for config_file in config_files:
        payload = yaml.safe_load(config_file.read_text(encoding="utf-8"))
        settings = BackendRecoverySettings.from_config(payload)

        assert settings.enabled is True
        assert settings.initial_delay_sec >= 0
        assert settings.retry_interval_sec > 0
        assert settings.max_retry_interval_sec >= settings.retry_interval_sec
        assert settings.backoff_multiplier >= 1


def test_default_policy_enables_bounded_degradation_alerts() -> None:
    config_files = (
        PROJECT_ROOT / "config.example.yaml",
        PROJECT_ROOT / "yolov8" / "config.yaml",
        PROJECT_ROOT / "yolov8" / "config" / "default_config.yaml",
    )

    for config_file in config_files:
        payload = yaml.safe_load(config_file.read_text(encoding="utf-8"))
        settings = BackendObservabilitySettings.from_config(payload)

        assert settings.enabled is True
        assert settings.notifications_enabled is True
        assert settings.degraded_alert_after_sec >= 0
        assert settings.alert_cooldown_sec > 0
        assert settings.recovery_failure_threshold > 0
        assert settings.emit_recovery_notification is True
        assert settings.shutdown_timeout_sec >= 0
