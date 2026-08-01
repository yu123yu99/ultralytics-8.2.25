from __future__ import annotations

import types

from yolov8.gui.core import video_thread as video_thread_module
from yolov8.gui.core.video_thread import VideoThread
from yolov8.gui.main_window.window_inference_runtime import (
    WindowInferenceRuntimeMixin,
)


class _Config:
    def __init__(self):
        self._values = {
            "prediction.model_path": "configured-default.pt",
            "prediction.conf": 0.25,
            "prediction.iou": 0.45,
            "prediction.device": "cuda:0",
            "prediction.imgsz": 640,
            "prediction.half_precision": False,
        }

    def get(self, key: str, default=None):
        return self._values.get(key, default)

    def get_model_path(self):
        return self._values["prediction.model_path"]

def test_gui_default_model_load_uses_policy_selected_artifact(
    monkeypatch,
    qapp,
) -> None:
    del qapp
    config = _Config()

    class FakeEngine:
        def __init__(self, _config):
            self.model = object()
            self.active_model_path = "assets/model_openvino"
            self.active_backend = "openvino"
            self.active_backend_device = "cpu"
            self.backend_policy_status = types.SimpleNamespace(
                candidate=types.SimpleNamespace(
                    backend="openvino",
                    device="cpu",
                    artifact="assets/model_openvino",
                    admission="emergency",
                    acceptance="failed",
                ),
                degraded=True,
            )
            self.load_calls = []

        def load_model(self, model_path=None):
            self.load_calls.append(model_path)

    monkeypatch.setattr(
        video_thread_module,
        "UnifiedInferenceEngine",
        FakeEngine,
    )
    thread = VideoThread()
    thread._config = config
    statuses = []
    backend_statuses = []
    thread.status_changed.connect(statuses.append)
    thread.backend_status_changed.connect(backend_statuses.append)

    thread.load_model()

    assert thread._engine.load_calls == [None]
    assert thread.active_model_path == "assets/model_openvino"
    assert thread._device == "cpu"
    assert thread.backend_status["degraded"] is True
    assert statuses == ["Degraded"]
    assert backend_statuses[-1]["admission"] == "emergency"


def test_main_window_surfaces_emergency_backend_warning() -> None:
    runtime = WindowInferenceRuntimeMixin()
    log_messages = []
    toast_messages = []
    runtime._layout_manager = types.SimpleNamespace(
        log_card=types.SimpleNamespace(
            append=lambda message, level: log_messages.append((message, level))
        )
    )
    runtime._show_runtime_toast = (
        lambda message, level, toast_name: toast_messages.append(
            (message, level, toast_name)
        )
    )

    runtime._on_runtime_backend_status_changed(
        {
            "backend": "openvino",
            "admission": "emergency",
            "acceptance": "failed",
            "degraded": True,
        }
    )

    assert len(log_messages) == 1
    assert log_messages[0][1] == "WARN"
    assert "openvino" in log_messages[0][0]
    assert "failed" in log_messages[0][0]
    assert toast_messages == [(log_messages[0][0], "WARN", "warning")]

    runtime._on_runtime_backend_status_changed(
        {
            "backend": "pytorch",
            "admission": "production",
            "acceptance": "passed",
            "degraded": False,
            "recovery": {"state": "recovered"},
        }
    )

    assert len(log_messages) == 2
    assert "pytorch" in log_messages[1][0]
    assert toast_messages[1] == (log_messages[1][0], "INFO", "success")


def test_gui_emits_running_after_backend_recovers(qapp) -> None:
    del qapp
    thread = VideoThread()
    emergency_candidate = types.SimpleNamespace(
        backend="openvino",
        device="cpu",
        artifact="assets/model_openvino",
        admission="emergency",
        acceptance="failed",
    )
    engine = types.SimpleNamespace(
        active_backend="openvino",
        active_backend_device="cpu",
        active_model_path="assets/model_openvino",
        backend_policy_status=types.SimpleNamespace(
            candidate=emergency_candidate,
            degraded=True,
        ),
        backend_recovery_status={
            "enabled": True,
            "state": "scheduled",
        },
    )
    thread._engine = engine
    runtime_states = []
    backend_statuses = []
    thread.status_changed.connect(runtime_states.append)
    thread.backend_status_changed.connect(backend_statuses.append)
    thread._update_backend_status()

    engine.active_backend = "pytorch"
    engine.active_model_path = "weights/model.pt"
    engine.backend_policy_status = types.SimpleNamespace(
        candidate=types.SimpleNamespace(
            backend="pytorch",
            device="cpu",
            artifact="weights/model.pt",
            admission="production",
            acceptance="passed",
        ),
        degraded=False,
    )
    engine.backend_recovery_status = {
        "enabled": True,
        "state": "recovered",
        "attempt_count": 2,
        "recovered_at": "2026-07-31T12:00:00+00:00",
    }
    thread._update_backend_status()

    assert runtime_states == ["Degraded", "Running"]
    assert backend_statuses[-1]["backend"] == "pytorch"
    assert backend_statuses[-1]["recovery"]["state"] == "recovered"
    assert thread.active_model_path == "weights/model.pt"
    assert thread._device == "cpu"


def test_gui_ignores_volatile_observability_metric_changes(qapp) -> None:
    del qapp
    thread = VideoThread()
    observability = {
        "state": "degraded",
        "incident_id": "incident-1",
        "degraded_duration_sec": 1.0,
    }
    engine = types.SimpleNamespace(
        active_backend="openvino",
        active_backend_device="cpu",
        active_model_path="assets/model_openvino",
        backend_policy_status=types.SimpleNamespace(
            candidate=types.SimpleNamespace(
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
            "state": "scheduled",
        },
        backend_observability_status=observability,
    )
    thread._engine = engine
    backend_statuses = []
    thread.backend_status_changed.connect(backend_statuses.append)

    thread._update_backend_status()
    observability["degraded_duration_sec"] = 2.0
    thread._update_backend_status()

    assert len(backend_statuses) == 1
    assert thread.backend_status["observability"]["degraded_duration_sec"] == 2.0


def test_gui_failed_reload_preserves_emergency_backend_status(qapp) -> None:
    del qapp
    thread = VideoThread()
    previous_status = {
        "backend": "openvino",
        "device": "cpu",
        "model_path": "assets/model_openvino",
        "admission": "emergency",
        "acceptance": "failed",
        "degraded": True,
        "policy_managed": True,
    }

    class FakeEngine:
        def __init__(self):
            self.model = object()
            self.active_model_path = "assets/model_openvino"
            self.load_calls = []

        def load_model(self, model_path=None):
            self.load_calls.append(model_path)
            if model_path == "broken.pt":
                raise RuntimeError("broken model")

    engine = FakeEngine()
    thread._engine = engine
    thread._model = engine.model
    thread._active_model_path = engine.active_model_path
    thread._backend_status = previous_status
    thread.request_model_reload("broken.pt")

    thread._apply_pending_model_reload()

    assert engine.load_calls == ["broken.pt"]
    assert thread.active_model_path == "assets/model_openvino"
    assert thread.backend_status == previous_status
