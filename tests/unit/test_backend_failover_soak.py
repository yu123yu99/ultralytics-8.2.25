from __future__ import annotations

from pathlib import Path
import threading
import time
from types import SimpleNamespace

import pytest

from yolov8.core.inference.backend_policy import (
    BackendCandidateHealth,
    BackendPolicySelection,
)
from yolov8.core.inference.backend_policy_config import (
    ProductionBackendPolicySettings,
)
from yolov8.simulation import real_backend_failover_drill as drill_module
from yolov8.simulation.backend_failover_soak import BackendFailoverSoakRunner
from yolov8.simulation.backend_failover_soak_config import (
    BackendFailoverSoakSettings,
)
from yolov8.simulation.backend_failover_soak_resources import (
    SoakResourceSnapshot,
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
    production = tmp_path / "model.pt"
    production.write_bytes(b"production")
    emergency = tmp_path / "model_openvino_model"
    emergency.mkdir()
    config_path = tmp_path / "config.yaml"
    config_path.write_text("source: unchanged\n", encoding="utf-8")
    return _Config(
        config_path,
        {
            "prediction": {"imgsz": 640},
            "inference": {
                "backend_policy": {
                    "enabled": True,
                    "health_check_on_startup": False,
                    "enable_emergency_fallback": True,
                    "allow_experimental_automatic": False,
                    "real_drill": {
                        "image": str(image),
                        "emergency_backend": "openvino",
                        "recovery_initial_delay_sec": 0.001,
                        "recovery_retry_interval_sec": 0.001,
                        "recovery_max_retry_interval_sec": 0.002,
                        "recovery_backoff_multiplier": 2.0,
                        "recovery_timeout_sec": 2.0,
                        "poll_interval_sec": 0.001,
                        "soak": {
                            "rounds": 2,
                            "warmup_requests": 1,
                            "requests_per_phase": 2,
                            "worker_count": 1,
                            "request_interval_sec": 0.001,
                            "phase_timeout_sec": 2.0,
                            "worker_join_timeout_sec": 1.0,
                            "maximum_request_failure_ratio": 0.0,
                            "maximum_p95_latency_ms": 1000.0,
                            "maximum_transition_latency_ms": 1000.0,
                            "minimum_detection_match_ratio": 1.0,
                            "maximum_rss_growth_mb": 10.0,
                            "maximum_gpu_memory_growth_mb": 10.0,
                            "gpu_device_index": 0,
                            "require_gpu_telemetry": True,
                            "gpu_telemetry_providers": ["torch"],
                        },
                    },
                    "candidates": [
                        {
                            "backend": "pytorch",
                            "artifact": str(production),
                            "device": "cpu",
                            "admission": "production",
                            "acceptance": "passed",
                            "enabled": True,
                        },
                        {
                            "backend": "openvino",
                            "artifact": str(emergency),
                            "device": "cpu",
                            "admission": "emergency",
                            "acceptance": "passed",
                            "enabled": True,
                        },
                    ],
                }
            },
        },
    )


class _FakeEngine:
    def __init__(
        self,
        config,
        fault_gate,
        production,
        emergency,
        *,
        fail_on_predict_call: int | None = None,
    ) -> None:
        self.config = config
        self._fault_gate = fault_gate
        self._production = production
        self._emergency = emergency
        self._selection = None
        self._active_backend = ""
        self._active_device = ""
        self._active_path = ""
        self._recovery = _recovery("not_needed", attempts=0)
        self._observability = _observability("healthy")
        self._load_count = 0
        self._predict_count = 0
        self._fail_on_predict_call = fail_on_predict_call
        self._lock = threading.RLock()
        self.released = False

    @property
    def backend_policy_status(self):
        with self._lock:
            self._recover_if_ready()
            return self._selection

    @property
    def active_backend(self):
        with self._lock:
            return self._active_backend

    @property
    def active_backend_device(self):
        with self._lock:
            return self._active_device

    @property
    def active_model_path(self):
        with self._lock:
            return self._active_path

    @property
    def backend_recovery_status(self):
        with self._lock:
            self._recover_if_ready()
            return dict(self._recovery)

    @property
    def backend_observability_status(self):
        with self._lock:
            self._recover_if_ready()
            return dict(self._observability)

    def backend_runtime_snapshot(self):
        with self._lock:
            self._recover_if_ready()
            return {
                "active_backend": self._active_backend,
                "active_backend_device": self._active_device,
                "active_model_path": self._active_path,
                "backend_policy_status": self._selection,
            }

    def load_model(self) -> None:
        with self._lock:
            self._load_count += 1
            if self._load_count == 1:
                self._select(self._production, degraded=False)
                return
            assert self._fault_gate.should_fail(self._production.artifact)
            self._select(self._emergency, degraded=True)
            self._recovery = _recovery("scheduled", attempts=0)
            self._observability = _observability("degraded")

    def predict(self, **_kwargs):
        with self._lock:
            self._predict_count += 1
            if self._predict_count == self._fail_on_predict_call:
                raise RuntimeError("injected request failure")
            time.sleep(0.001)
            return SimpleNamespace(
                detections=(object(), object()),
                width=640,
                height=480,
                inference_time_ms=1.0,
            )

    def release(self) -> None:
        with self._lock:
            self.released = True

    def _recover_if_ready(self) -> None:
        if (
            self._selection is None
            or not self._selection.degraded
            or self._fault_gate.enabled
        ):
            return
        self._select(self._production, degraded=False)
        self._recovery = _recovery("recovered", attempts=1)
        self._observability = _observability("healthy")

    def _select(self, candidate, *, degraded: bool) -> None:
        other = self._emergency if candidate is self._production else self._production
        attempts = (
            BackendCandidateHealth(
                other,
                "ready_emergency" if candidate is self._production else "load_failed",
                "alternate",
            ),
            BackendCandidateHealth(candidate, "selected", "selected"),
        )
        self._selection = BackendPolicySelection(
            candidate=candidate,
            degraded=degraded,
            attempts=attempts,
        )
        self._active_backend = candidate.backend
        self._active_device = candidate.device
        self._active_path = str(candidate.artifact)


def _recovery(state: str, *, attempts: int) -> dict:
    return {
        "enabled": True,
        "state": state,
        "attempt_count": attempts,
        "consecutive_failures": 0,
        "last_attempt_at": "",
        "next_attempt_at": "",
        "last_error": "",
        "recovered_at": "now" if state == "recovered" else "",
    }


def _observability(state: str) -> dict:
    return {
        "enabled": True,
        "notifications_enabled": False,
        "state": state,
        "alert_emitted_count_total": 1 if state == "degraded" else 0,
    }


def _resource_sampler(label, _device_index, _providers):
    final_offset = 2 if label == "final_recovered" else 1
    mib = 1024 * 1024
    return SoakResourceSnapshot(
        label=label,
        rss_bytes=(100 + final_offset) * mib,
        thread_count=4,
        gpu_available=True,
        gpu_provider="torch",
        gpu_memory_scope="device",
        gpu_memory_used_bytes=300 * mib,
        gpu_memory_total_bytes=1000 * mib,
        torch_cuda_available=True,
        torch_allocated_bytes=100 * mib,
        torch_reserved_bytes=(200 + final_offset) * mib,
    )


def _patch_runtime_policy(monkeypatch) -> None:
    def policy_from_config(cls, policy_config):
        return cls(
            ProductionBackendPolicySettings.from_config(policy_config),
            dependency_checker=lambda _backend: (True, "ready"),
            device_checker=lambda _device: (True, "ready"),
        )

    monkeypatch.setattr(
        drill_module.ProductionBackendPolicy,
        "from_config",
        classmethod(policy_from_config),
    )
    monkeypatch.setattr(
        drill_module.InferenceGateway,
        "get_existing_instance",
        classmethod(lambda cls: None),
    )


def test_soak_settings_are_config_driven(tmp_path) -> None:
    settings = BackendFailoverSoakSettings.from_config(_config(tmp_path))

    assert settings.rounds == 2
    assert settings.requests_per_phase == 2
    assert settings.gpu_device_index == 0
    assert settings.gpu_telemetry_providers == ("torch",)


def test_soak_settings_reject_invalid_failure_ratio(tmp_path) -> None:
    config = _config(tmp_path)
    config._values["inference"]["backend_policy"]["real_drill"]["soak"][
        "maximum_request_failure_ratio"
    ] = 1.1

    with pytest.raises(ValueError, match="between 0 and 1"):
        BackendFailoverSoakSettings.from_config(config)


def test_soak_repeats_failover_under_continuous_requests(tmp_path, monkeypatch) -> None:
    config = _config(tmp_path)
    _patch_runtime_policy(monkeypatch)
    policy_settings = ProductionBackendPolicySettings.from_config(config)
    production, emergency = policy_settings.candidates
    engines = []

    def engine_factory(overlay, fault_gate):
        engine = _FakeEngine(overlay, fault_gate, production, emergency)
        engines.append(engine)
        return engine

    report = BackendFailoverSoakRunner(
        config,
        engine_factory=engine_factory,
        resource_sampler=_resource_sampler,
    ).run()

    assert report.passed is True
    assert report.rounds_completed == 2
    assert [item.degraded_backend for item in report.rounds] == [
        "openvino",
        "openvino",
    ]
    assert all(item.recovered_backend == "pytorch" for item in report.rounds)
    assert report.request_totals["failure_count"] == 0
    assert report.request_totals["stable_detection_match_ratio"] == 1.0
    assert report.resource_trend["rss_positive_growth_mb"] == 1.0
    assert report.resource_trend["gpu_process_positive_growth_mb"] == 1.0
    assert report.config_integrity["unchanged"] is True
    assert report.safety["training_started"] is False
    assert engines[0].released is True
    assert (tmp_path / "config.yaml").read_text(encoding="utf-8") == (
        "source: unchanged\n"
    )


def test_soak_report_fails_when_continuous_request_fails(
    tmp_path,
    monkeypatch,
) -> None:
    config = _config(tmp_path)
    _patch_runtime_policy(monkeypatch)
    policy_settings = ProductionBackendPolicySettings.from_config(config)
    production, emergency = policy_settings.candidates

    report = BackendFailoverSoakRunner(
        config,
        engine_factory=lambda overlay, fault_gate: _FakeEngine(
            overlay,
            fault_gate,
            production,
            emergency,
            fail_on_predict_call=2,
        ),
        resource_sampler=_resource_sampler,
    ).run()

    checks = {check.name: check for check in report.checks}
    assert report.passed is False
    assert report.request_totals["failure_count"] == 1
    assert checks["request_reliability"].passed is False
