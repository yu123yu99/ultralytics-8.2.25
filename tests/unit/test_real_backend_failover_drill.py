from __future__ import annotations

from pathlib import Path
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
from yolov8.simulation.real_backend_failover_drill import (
    RealBackendFailoverDrillError,
    RealBackendFailoverDrillRunner,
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
                        "recovery_initial_delay_sec": 0.01,
                        "recovery_retry_interval_sec": 0.01,
                        "recovery_max_retry_interval_sec": 0.02,
                        "recovery_backoff_multiplier": 2.0,
                        "recovery_timeout_sec": 1.0,
                        "poll_interval_sec": 0.001,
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
    def __init__(self, config, fault_gate, production, emergency) -> None:
        self.config = config
        self._fault_gate = fault_gate
        self._production = production
        self._emergency = emergency
        self._selection = None
        self._active_backend = ""
        self._active_device = ""
        self._active_path = ""
        self._load_count = 0
        self._recovery = _recovery("not_needed", attempts=0)
        self._observability = _observability("healthy", alerts=0)
        self.released = False

    @property
    def backend_policy_status(self):
        self._recover_if_fault_cleared()
        return self._selection

    @property
    def active_backend(self):
        return self._active_backend

    @property
    def active_backend_device(self):
        return self._active_device

    @property
    def active_model_path(self):
        return self._active_path

    @property
    def backend_recovery_status(self):
        self._recover_if_fault_cleared()
        return dict(self._recovery)

    @property
    def backend_observability_status(self):
        self._recover_if_fault_cleared()
        return dict(self._observability)

    def backend_runtime_snapshot(self):
        self._recover_if_fault_cleared()
        return {
            "active_backend": self._active_backend,
            "active_backend_device": self._active_device,
            "active_model_path": self._active_path,
            "backend_policy_status": self._selection,
        }

    def load_model(self) -> None:
        self._load_count += 1
        if self._load_count == 1:
            self._select(
                self._production,
                degraded=False,
                attempts=(
                    BackendCandidateHealth(
                        self._production,
                        "selected",
                        "baseline selected",
                    ),
                    BackendCandidateHealth(
                        self._emergency,
                        "ready_emergency",
                        "emergency ready",
                    ),
                ),
            )
            return

        assert self._fault_gate.should_fail(self._production.artifact)
        self._select(
            self._emergency,
            degraded=True,
            attempts=(
                BackendCandidateHealth(
                    self._production,
                    "load_failed",
                    "injected failure",
                ),
                BackendCandidateHealth(
                    self._emergency,
                    "selected",
                    "emergency selected",
                ),
            ),
        )
        self._recovery = _recovery("scheduled", attempts=0)
        self._observability = _observability("degraded", alerts=1)

    def predict(self, **_kwargs):
        return SimpleNamespace(
            detections=(object(), object()),
            width=640,
            height=480,
            inference_time_ms=5.0,
        )

    def release(self) -> None:
        self.released = True

    def _recover_if_fault_cleared(self) -> None:
        if (
            self._selection is None
            or not self._selection.degraded
            or self._fault_gate.enabled
        ):
            return
        self._select(
            self._production,
            degraded=False,
            attempts=(
                BackendCandidateHealth(
                    self._production,
                    "selected",
                    "recovered",
                ),
                BackendCandidateHealth(
                    self._emergency,
                    "ready_emergency",
                    "emergency ready",
                ),
            ),
        )
        self._recovery = _recovery("recovered", attempts=1)
        self._observability = _observability("healthy", alerts=1)

    def _select(self, candidate, *, degraded: bool, attempts) -> None:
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


def _observability(state: str, *, alerts: int) -> dict:
    return {
        "enabled": True,
        "notifications_enabled": False,
        "state": state,
        "alert_emitted_count_total": alerts,
        "recovery_success_count_total": 1 if state == "healthy" else 0,
    }


def test_real_drill_exercises_baseline_failover_and_recovery_without_writes(
    tmp_path,
    monkeypatch,
) -> None:
    config = _config(tmp_path)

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
    policy_settings = ProductionBackendPolicySettings.from_config(config)
    production, emergency = policy_settings.candidates
    engines = []

    def engine_factory(overlay, fault_gate):
        engine = _FakeEngine(overlay, fault_gate, production, emergency)
        engines.append(engine)
        return engine

    report = RealBackendFailoverDrillRunner(
        config,
        engine_factory=engine_factory,
    ).run()

    assert report.passed is True
    assert report.baseline.backend == "pytorch"
    assert report.baseline.degraded is False
    assert report.degraded.backend == "openvino"
    assert report.degraded.degraded is True
    assert report.recovered.backend == "pytorch"
    assert report.recovered.status["recovery"]["state"] == "recovered"
    assert report.fault_injection["attempt_count"] == 1
    assert report.config_integrity["unchanged"] is True
    assert report.safety["training_started"] is False
    assert report.safety["formal_config_written"] is False
    assert engines[0].released is True
    assert (tmp_path / "config.yaml").read_text(encoding="utf-8") == (
        "source: unchanged\n"
    )


def test_real_drill_rejects_unaccepted_emergency_backend(tmp_path) -> None:
    config = _config(tmp_path)
    config._values["inference"]["backend_policy"]["candidates"][1]["acceptance"] = (
        "failed"
    )

    with pytest.raises(RealBackendFailoverDrillError, match="accepted emergency"):
        RealBackendFailoverDrillRunner(
            config,
            engine_factory=lambda *_args: pytest.fail(
                "engine must not be created for an unsafe policy"
            ),
        ).run()
