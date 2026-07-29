import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from yolov8.deployment import healthcheck
from yolov8.deployment.healthcheck import HealthInspector, build_health_router
from yolov8.utils.model.model_service import ModelService


def _config(**health_values):
    return {
        "api": {
            "oom_memory_threshold_gb": 1.0,
            "health": {
                "memory_usage_threshold_pct": 90.0,
                "gpu_device_index": 0,
                "require_ready_model": True,
                **health_values,
            },
        }
    }


@pytest.fixture(autouse=True)
def _reset_model_service():
    existing = ModelService.get_existing_instance()
    if existing is not None:
        existing.shutdown()
    yield
    existing = ModelService.get_existing_instance()
    if existing is not None:
        existing.shutdown()


def test_liveness_uses_monotonic_time_and_never_reports_negative(monkeypatch):
    values = iter([10.0, 9.0, 12.26])
    monkeypatch.setattr(healthcheck.time, "monotonic", lambda: next(values))
    inspector = HealthInspector(cfg=_config())

    assert inspector.liveness() == {"status": "alive", "uptime_sec": 0.0}
    assert inspector.liveness() == {"status": "alive", "uptime_sec": 2.3}


def test_gpu_check_handles_cpu_valid_cuda_and_invalid_statistics(monkeypatch):
    state = {"index": None}
    fake_cuda = SimpleNamespace(
        is_available=lambda: False,
        mem_get_info=lambda index: (0, 0),
        get_device_name=lambda index: "Fake GPU",
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=fake_cuda))
    cpu = HealthInspector(cfg=_config())._check_gpu()
    assert cpu["ok"] is True
    assert cpu["device"] == "cpu"

    fake_cuda.is_available = lambda: True
    fake_cuda.mem_get_info = lambda index: (
        state.__setitem__("index", index) or 2 * 1024**3,
        4 * 1024**3,
    )
    gpu = HealthInspector(
        cfg=_config(
            gpu_device_index=2,
            gpu_memory_threshold_gb=2.5,
        )
    )._check_gpu()
    assert state["index"] == 2
    assert gpu["ok"] is False
    assert gpu["used_pct"] == pytest.approx(50.0)
    assert gpu["threshold_gb"] == pytest.approx(2.5)

    fake_cuda.mem_get_info = lambda index: (2, 1)
    invalid = HealthInspector(cfg=_config())._check_gpu()
    assert invalid["ok"] is False
    assert "invalid memory statistics" in invalid["note"]


def test_memory_check_validates_thresholds_and_psutil_output(monkeypatch):
    memory = SimpleNamespace(percent=88.0, available=3 * 1024**3)
    monkeypatch.setitem(
        sys.modules,
        "psutil",
        SimpleNamespace(virtual_memory=lambda: memory),
    )

    healthy = HealthInspector(
        cfg=_config(memory_usage_threshold_pct=90.0)
    )._check_memory()
    strict = HealthInspector(
        cfg=_config(memory_usage_threshold_pct=85.0)
    )._check_memory()
    assert healthy["ok"] is True
    assert strict["ok"] is False
    assert strict["threshold_pct"] == pytest.approx(85.0)

    memory.percent = float("nan")
    invalid = HealthInspector(cfg=_config())._check_memory()
    assert invalid["ok"] is False
    assert "invalid memory statistics" in invalid["note"]


def test_model_service_check_does_not_create_the_singleton():
    assert ModelService.get_existing_instance() is None

    result = HealthInspector(cfg=_config())._check_model_service()

    assert result["total_slots"] == 0
    assert result["ready_slots"] == 0
    assert "not initialized" in result["note"]
    assert ModelService.get_existing_instance() is None


def test_model_service_check_sanitizes_malformed_status(monkeypatch):
    module = ModuleType("yolov8.utils.model.model_service")

    class FakeModelService:
        @staticmethod
        def get_existing_instance():
            return SimpleNamespace(
                status=lambda: {
                    "registered_slots": -4,
                    "slots": {
                        "ready": {"state": "ready"},
                        "bad": object(),
                    },
                }
            )

    module.ModelService = FakeModelService
    monkeypatch.setitem(sys.modules, "yolov8.utils.model.model_service", module)

    assert HealthInspector._check_model_service() == {
        "total_slots": 2,
        "ready_slots": 1,
    }

    FakeModelService.get_existing_instance = staticmethod(
        lambda: SimpleNamespace(status=lambda: [])
    )
    result = HealthInspector._check_model_service()
    assert result["total_slots"] == 0
    assert "not a dictionary" in result["note"]


def test_readiness_respects_required_model_and_failed_resource_checks(monkeypatch):
    inspector = HealthInspector(cfg=_config(require_ready_model=False))
    monkeypatch.setattr(inspector, "_check_gpu", lambda: {"ok": True})
    monkeypatch.setattr(inspector, "_check_memory", lambda: {"ok": True})
    monkeypatch.setattr(
        inspector,
        "_check_model_service",
        lambda: {"total_slots": 0, "ready_slots": 0},
    )
    assert inspector.readiness()["status"] == "ready"

    required = HealthInspector(cfg=_config(require_ready_model=True))
    monkeypatch.setattr(required, "_check_gpu", lambda: {"ok": True})
    monkeypatch.setattr(required, "_check_memory", lambda: {"ok": True})
    monkeypatch.setattr(
        required,
        "_check_model_service",
        lambda: {"total_slots": 0, "ready_slots": 0},
    )
    assert required.readiness()["status"] == "degraded"

    monkeypatch.setattr(required, "_check_memory", lambda: {"ok": False})
    monkeypatch.setattr(
        required,
        "_check_model_service",
        lambda: {"total_slots": 1, "ready_slots": 1},
    )
    assert required.readiness()["status"] == "degraded"


def test_metrics_are_finite_and_include_resource_health(monkeypatch):
    inspector = HealthInspector(cfg=_config())
    monkeypatch.setattr(
        inspector,
        "_check_gpu",
        lambda: {"ok": False, "available_gb": float("nan")},
    )
    monkeypatch.setattr(
        inspector,
        "_check_memory",
        lambda: {"ok": True, "used_pct": 25.0},
    )
    monkeypatch.setattr(
        inspector,
        "_check_model_service",
        lambda: {"total_slots": 2, "ready_slots": 1},
    )

    metrics = inspector.metrics()

    assert "yolov8_gpu_health 0" in metrics
    assert "yolov8_memory_health 1" in metrics
    assert "yolov8_gpu_memory_available_gb" not in metrics
    assert "yolov8_model_slots_total 2" in metrics
    assert "yolov8_model_slots_ready 1" in metrics
    assert "nan" not in metrics.lower()


def test_fastapi_health_router_returns_probe_status_codes(monkeypatch):
    monkeypatch.setattr(
        HealthInspector,
        "liveness",
        lambda self: {"status": "alive", "uptime_sec": 1.0},
    )
    monkeypatch.setattr(
        HealthInspector,
        "readiness",
        lambda self: {"status": "degraded", "checks": {}, "uptime_sec": 1.0},
    )
    monkeypatch.setattr(HealthInspector, "metrics", lambda self: "metric 1\n")
    router = build_health_router(cfg=_config())
    endpoints = {route.path: route.endpoint for route in router.routes}

    live = endpoints["/healthz"]()
    ready = endpoints["/readyz"]()
    metrics = endpoints["/metrics"]()

    assert live.status_code == 200
    assert json.loads(live.body) == {"status": "alive", "uptime_sec": 1.0}
    assert ready.status_code == 503
    assert json.loads(ready.body)["status"] == "degraded"
    assert metrics.status_code == 200
    assert metrics.body == b"metric 1\n"
    assert metrics.media_type == "text/plain; version=0.0.4"
