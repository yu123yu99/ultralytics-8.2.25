from types import SimpleNamespace

from yolov8.core.inference.backend_runtime_status import (
    build_backend_runtime_status,
)
from yolov8.core.inference.backend_observability import (
    inactive_backend_observability_snapshot,
)


def test_backend_runtime_status_exposes_emergency_degradation() -> None:
    candidate = SimpleNamespace(
        backend="openvino",
        device="cpu",
        artifact="assets/model_openvino",
        admission="emergency",
        acceptance="failed",
    )
    runtime = SimpleNamespace(
        active_backend="openvino",
        active_backend_device="cpu",
        active_model_path="assets/model_openvino",
        backend_policy_status=SimpleNamespace(
            candidate=candidate,
            degraded=True,
        ),
    )

    assert build_backend_runtime_status(runtime) == {
        "backend": "openvino",
        "device": "cpu",
        "model_path": "assets/model_openvino",
        "admission": "emergency",
        "acceptance": "failed",
        "degraded": True,
        "policy_managed": True,
        "recovery": {
            "enabled": False,
            "state": "unavailable",
            "attempt_count": 0,
            "consecutive_failures": 0,
            "last_attempt_at": "",
            "next_attempt_at": "",
            "last_error": "",
            "recovered_at": "",
        },
        "observability": inactive_backend_observability_snapshot(
            state="unavailable"
        ),
    }


def test_backend_runtime_status_marks_explicit_runtime_as_unmanaged() -> None:
    runtime = SimpleNamespace(
        active_backend="pytorch",
        active_backend_device="cuda:0",
        active_model_path="weights/explicit.pt",
        backend_policy_status=None,
    )

    status = build_backend_runtime_status(runtime)

    assert status["backend"] == "pytorch"
    assert status["admission"] == "unmanaged"
    assert status["acceptance"] == "not_applicable"
    assert status["degraded"] is False
    assert status["policy_managed"] is False
    assert status["recovery"]["state"] == "not_applicable"


def test_backend_runtime_status_exposes_recovery_progress() -> None:
    runtime = SimpleNamespace(
        active_backend="openvino",
        active_backend_device="cpu",
        active_model_path="assets/model_openvino",
        backend_policy_status=SimpleNamespace(
            candidate=SimpleNamespace(
                backend="openvino",
                device="cpu",
                artifact="assets/model_openvino",
                admission="emergency",
                acceptance="failed",
            ),
            degraded=True,
        ),
        backend_recovery_status={
            "enabled": True,
            "state": "retry_scheduled",
            "attempt_count": 3,
            "consecutive_failures": 2,
            "last_attempt_at": "2026-07-31T12:00:00+00:00",
            "next_attempt_at": "2026-07-31T12:01:00+00:00",
            "last_error": "CUDA unavailable",
            "recovered_at": "",
        },
    )

    recovery = build_backend_runtime_status(runtime)["recovery"]

    assert recovery["enabled"] is True
    assert recovery["state"] == "retry_scheduled"
    assert recovery["attempt_count"] == 3
    assert recovery["last_error"] == "CUDA unavailable"
