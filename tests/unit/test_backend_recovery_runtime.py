from __future__ import annotations

from pathlib import Path
import threading
import time

import pytest

from yolov8.core.inference import inference_engine as engine_module
from yolov8.core.inference.backend_policy import (
    BackendPolicyError,
    BackendPolicySelection,
    ProductionBackendPolicy,
)
from yolov8.core.inference.backend_policy_config import (
    ProductionBackendCandidate,
    ProductionBackendPolicySettings,
)
from yolov8.core.inference.inference_engine import InferenceEngine


class _Config:
    def __init__(self, values=None):
        self._values = values or {}

    def get(self, key: str, default=None):
        value = self._values
        for part in key.split("."):
            if not isinstance(value, dict) or part not in value:
                return default
            value = value[part]
        return value


def _recovery_config() -> _Config:
    return _Config(
        {
            "inference": {
                "backend_policy": {
                    "recovery": {
                        "enabled": True,
                        "initial_delay_sec": 0.0,
                        "retry_interval_sec": 0.01,
                        "max_retry_interval_sec": 0.02,
                        "backoff_multiplier": 2.0,
                    }
                }
            }
        }
    )


def _candidate(
    tmp_path: Path,
    backend: str,
    *,
    admission: str,
    acceptance: str,
) -> ProductionBackendCandidate:
    suffix = {
        "pytorch": ".pt",
        "onnx": ".onnx",
        "openvino": ".xml",
    }[backend]
    artifact = tmp_path / f"{backend}{suffix}"
    artifact.write_bytes(b"stub")
    return ProductionBackendCandidate(
        backend=backend,
        artifact=artifact,
        device="cpu",
        admission=admission,
        acceptance=acceptance,
        enabled=True,
    )


def _policy(
    candidates: tuple[ProductionBackendCandidate, ...],
) -> ProductionBackendPolicy:
    return ProductionBackendPolicy(
        ProductionBackendPolicySettings(
            enabled=True,
            health_check_on_startup=False,
            enable_emergency_fallback=True,
            allow_experimental_automatic=False,
            expected_input_size=640,
            candidates=candidates,
        ),
        dependency_checker=lambda _backend: (True, "ready"),
        device_checker=lambda _device: (True, "ready"),
    )


def _degraded_engine(
    emergency: ProductionBackendCandidate,
) -> tuple[InferenceEngine, object]:
    engine = InferenceEngine(_Config())
    old_model = object()
    engine._model = old_model
    engine._model_path = str(emergency.artifact)
    engine._model_runtime_key = "cpu"
    engine._runtime_device_override = "cpu"
    engine._active_backend = emergency.backend
    engine._backend_policy_status = BackendPolicySelection(
        candidate=emergency,
        degraded=True,
        attempts=(),
    )
    return engine, old_model


def _install_recovery_token(engine: InferenceEngine) -> object:
    token = object()
    with engine._backend_recovery_lock:
        engine._backend_recovery_token = token
    return token


def test_engine_recovers_with_shadow_load_and_atomic_promotion(
    tmp_path,
    monkeypatch,
) -> None:
    production = _candidate(
        tmp_path,
        "pytorch",
        admission="production",
        acceptance="passed",
    )
    emergency = _candidate(
        tmp_path,
        "openvino",
        admission="emergency",
        acceptance="failed",
    )
    policy = _policy((production, emergency))
    monkeypatch.setattr(
        engine_module.ProductionBackendPolicy,
        "from_config",
        classmethod(lambda cls, _config: policy),
    )
    engine, old_model = _degraded_engine(emergency)
    token = _install_recovery_token(engine)
    shadow = InferenceEngine(_Config())
    recovered_model = object()

    def load_shadow(path, *, runtime_device=None) -> None:
        shadow._model = recovered_model
        shadow._model_path = str(path)
        shadow._model_runtime_key = str(runtime_device)
        shadow._runtime_device_override = str(runtime_device)
        shadow._active_backend = "pytorch"

    monkeypatch.setattr(shadow, "load_model", load_shadow)
    monkeypatch.setattr(
        engine,
        "_new_recovery_shadow_engine",
        lambda: shadow,
    )

    result = engine._attempt_backend_recovery(token)

    assert result.recovered is True
    assert engine.model is recovered_model
    assert engine.model is not old_model
    assert engine.active_backend == "pytorch"
    assert engine.active_backend_device == "cpu"
    assert engine.active_model_path == str(production.artifact)
    assert engine.backend_policy_status is not None
    assert engine.backend_policy_status.degraded is False
    assert shadow.model is None
    engine.release()


def test_failed_recovery_keeps_emergency_model_untouched(
    tmp_path,
    monkeypatch,
) -> None:
    production = _candidate(
        tmp_path,
        "onnx",
        admission="production",
        acceptance="passed",
    )
    emergency = _candidate(
        tmp_path,
        "openvino",
        admission="emergency",
        acceptance="failed",
    )
    policy = _policy((production, emergency))
    monkeypatch.setattr(
        engine_module.ProductionBackendPolicy,
        "from_config",
        classmethod(lambda cls, _config: policy),
    )
    engine, emergency_model = _degraded_engine(emergency)
    token = _install_recovery_token(engine)
    shadow = InferenceEngine(_Config())
    monkeypatch.setattr(
        shadow,
        "load_model",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            RuntimeError("production unavailable")
        ),
    )
    monkeypatch.setattr(
        engine,
        "_new_recovery_shadow_engine",
        lambda: shadow,
    )

    with pytest.raises(BackendPolicyError):
        engine._attempt_backend_recovery(token)

    assert engine.model is emergency_model
    assert engine.active_backend == "openvino"
    assert engine.backend_policy_status is not None
    assert engine.backend_policy_status.degraded is True
    engine.release()


def test_shadow_recovery_waits_for_inflight_inference_before_promotion(
    tmp_path,
    monkeypatch,
) -> None:
    production = _candidate(
        tmp_path,
        "pytorch",
        admission="production",
        acceptance="passed",
    )
    emergency = _candidate(
        tmp_path,
        "openvino",
        admission="emergency",
        acceptance="failed",
    )
    policy = _policy((production, emergency))
    monkeypatch.setattr(
        engine_module.ProductionBackendPolicy,
        "from_config",
        classmethod(lambda cls, _config: policy),
    )
    engine, emergency_model = _degraded_engine(emergency)
    token = _install_recovery_token(engine)
    shadow = InferenceEngine(_Config())
    recovered_model = object()
    shadow_load_started = threading.Event()
    allow_shadow_load = threading.Event()

    def load_shadow(path, *, runtime_device=None) -> None:
        shadow_load_started.set()
        assert allow_shadow_load.wait(1.0)
        shadow._model = recovered_model
        shadow._model_path = str(path)
        shadow._model_runtime_key = str(runtime_device)
        shadow._runtime_device_override = str(runtime_device)

    monkeypatch.setattr(shadow, "load_model", load_shadow)
    monkeypatch.setattr(
        engine,
        "_new_recovery_shadow_engine",
        lambda: shadow,
    )
    result_holder = []
    recovery_thread = threading.Thread(
        target=lambda: result_holder.append(
            engine._attempt_backend_recovery(token)
        )
    )
    recovery_thread.start()
    assert shadow_load_started.wait(1.0)

    with engine._lock:
        allow_shadow_load.set()
        assert recovery_thread.is_alive()
        assert engine.model is emergency_model

    recovery_thread.join(timeout=1.0)
    assert recovery_thread.is_alive() is False
    assert result_holder[0].recovered is True
    assert engine.model is recovered_model
    engine.release()


def test_degraded_load_automatically_recovers_and_updates_status(
    tmp_path,
    monkeypatch,
) -> None:
    production = _candidate(
        tmp_path,
        "pytorch",
        admission="production",
        acceptance="passed",
    )
    emergency = _candidate(
        tmp_path,
        "openvino",
        admission="emergency",
        acceptance="failed",
    )
    policy = _policy((production, emergency))
    monkeypatch.setattr(
        engine_module.ProductionBackendPolicy,
        "from_config",
        classmethod(lambda cls, _config: policy),
    )
    config = _recovery_config()
    config._values["inference"]["backend_policy"]["observability"] = {
        "enabled": True,
        "notifications_enabled": False,
        "degraded_alert_after_sec": 0.0,
        "alert_cooldown_sec": 30.0,
        "recovery_failure_threshold": 3,
        "emit_recovery_notification": True,
        "shutdown_timeout_sec": 1.0,
    }
    observability_events = []

    class FakeAlertDispatcher:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def dispatch(self, event):
            observability_events.append(event)

    monkeypatch.setattr(
        engine_module,
        "InferenceBackendAlertDispatcher",
        FakeAlertDispatcher,
    )
    engine = InferenceEngine(config)
    emergency_model = object()
    recovered_model = object()

    def load_initial(path, *, runtime_device=None) -> None:
        if Path(path) == production.artifact:
            raise RuntimeError("primary unavailable during startup")
        engine._model = emergency_model
        engine._model_path = str(path)
        engine._model_runtime_key = str(runtime_device)

    monkeypatch.setattr(engine, "_load_model_candidate", load_initial)
    shadow = InferenceEngine(config)

    def load_shadow(path, *, runtime_device=None) -> None:
        shadow._model = recovered_model
        shadow._model_path = str(path)
        shadow._model_runtime_key = str(runtime_device)
        shadow._runtime_device_override = str(runtime_device)

    monkeypatch.setattr(shadow, "load_model", load_shadow)
    monkeypatch.setattr(
        engine,
        "_new_recovery_shadow_engine",
        lambda: shadow,
    )

    engine.load_model()

    deadline = time.monotonic() + 1.0
    while engine.backend_recovery_status["state"] != "recovered":
        assert time.monotonic() < deadline
        time.sleep(0.001)
    while engine.backend_observability_status["state"] != "healthy":
        assert time.monotonic() < deadline
        time.sleep(0.001)

    assert engine.model is recovered_model
    assert engine.active_backend == "pytorch"
    assert engine.backend_policy_status is not None
    assert engine.backend_policy_status.degraded is False
    assert engine.backend_recovery_status["attempt_count"] == 1
    assert engine.backend_recovery_status["recovered_at"]
    assert [event.kind for event in observability_events] == [
        "degraded",
        "recovered",
    ]
    assert observability_events[0].incident_id == (
        observability_events[1].incident_id
    )
    assert engine.backend_observability_status["recovery_success_count_total"] == 1
    engine.release()


def test_manual_model_load_cancels_inflight_recovery_promotion(
    tmp_path,
    monkeypatch,
) -> None:
    production = _candidate(
        tmp_path,
        "pytorch",
        admission="production",
        acceptance="passed",
    )
    emergency = _candidate(
        tmp_path,
        "openvino",
        admission="emergency",
        acceptance="failed",
    )
    manual_path = tmp_path / "manual.pt"
    manual_path.write_bytes(b"stub")
    policy = _policy((production, emergency))
    monkeypatch.setattr(
        engine_module.ProductionBackendPolicy,
        "from_config",
        classmethod(lambda cls, _config: policy),
    )
    config = _recovery_config()
    engine = InferenceEngine(config)
    emergency_model = object()
    manual_model = object()

    def load_main(path, *, runtime_device=None) -> None:
        path = str(path)
        if Path(path) == production.artifact:
            raise RuntimeError("primary unavailable during startup")
        engine._model = (
            manual_model
            if Path(path) == manual_path
            else emergency_model
        )
        engine._model_path = path
        engine._model_runtime_key = str(runtime_device or "cpu")

    monkeypatch.setattr(engine, "_load_model_candidate", load_main)
    shadow = InferenceEngine(config)
    shadow_load_started = threading.Event()
    allow_shadow_load = threading.Event()
    shadow_released = threading.Event()

    def load_shadow(path, *, runtime_device=None) -> None:
        shadow_load_started.set()
        assert allow_shadow_load.wait(1.0)
        shadow._model = object()
        shadow._model_path = str(path)
        shadow._model_runtime_key = str(runtime_device)

    original_shadow_release = shadow.release

    def release_shadow() -> None:
        original_shadow_release()
        shadow_released.set()

    monkeypatch.setattr(shadow, "load_model", load_shadow)
    monkeypatch.setattr(shadow, "release", release_shadow)
    monkeypatch.setattr(
        engine,
        "_new_recovery_shadow_engine",
        lambda: shadow,
    )

    engine.load_model()
    assert shadow_load_started.wait(1.0)
    engine.load_model(str(manual_path), runtime_device="cpu")
    allow_shadow_load.set()

    assert shadow_released.wait(1.0)
    assert engine.model is manual_model
    assert engine.active_model_path == str(manual_path)
    assert engine.active_backend == "pytorch"
    assert engine.backend_policy_status is None
    assert engine.backend_recovery_status["state"] == "not_applicable"
    engine.release()
