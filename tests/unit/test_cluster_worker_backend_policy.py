from __future__ import annotations

from types import SimpleNamespace

import pytest

from yolov8.core import cluster_task_engine
from yolov8.core.cluster_task_engine import ClusterWorkerServer, TaskSpec


class _Capture:
    def __init__(self) -> None:
        self.frames = [(True, object()), (False, None)]
        self.released = False

    def isOpened(self) -> bool:
        return True

    def read(self):
        return self.frames.pop(0)

    def get(self, _property):
        return 25.0

    def release(self) -> None:
        self.released = True


class _CV2:
    CAP_PROP_FPS = 5

    def __init__(self) -> None:
        self.capture = _Capture()
        self.sources = []

    def VideoCapture(self, source):
        self.sources.append(source)
        return self.capture


class _Engine:
    def __init__(self) -> None:
        self.loaded = []
        self.predict_calls = []
        self.released = False
        self.active_backend = "openvino"
        self.active_backend_device = "cpu"
        self.active_model_path = "assets/model_openvino"
        self.backend_policy_status = SimpleNamespace(
            candidate=SimpleNamespace(
                backend="openvino",
                device="cpu",
                artifact="assets/model_openvino",
                admission="emergency",
                acceptance="failed",
            ),
            degraded=True,
        )
        self.backend_recovery_status = {
            "enabled": True,
            "state": "scheduled",
        }

    def load_model(self, model_path=None, *, runtime_device=None) -> None:
        self.loaded.append((model_path, runtime_device))

    def predict(self, frame, **kwargs):
        self.predict_calls.append((frame, kwargs))
        detection = SimpleNamespace(class_name="part")
        return SimpleNamespace(detections=[detection])

    def release(self) -> None:
        self.released = True


@pytest.mark.parametrize(
    ("model_path", "device", "source", "expected_source"),
    [
        (None, None, "camera:2", 2),
        ("weights/explicit.onnx", "cpu", "sample.mp4", "sample.mp4"),
    ],
)
def test_cluster_worker_uses_policy_or_explicit_override_and_releases(
    monkeypatch,
    model_path,
    device,
    source,
    expected_source,
):
    engine = _Engine()
    cv2 = _CV2()
    messages = []
    stopped = []
    config = {
        "cluster.task_bind_host": "127.0.0.1",
        "cluster.task_port": 59002,
    }
    server = ClusterWorkerServer(
        config=config,
        engine_factory=lambda received_config: (
            engine
            if received_config is config
            else pytest.fail("worker did not forward its config")
        ),
        cv2_module=cv2,
        on_task_stop=lambda: stopped.append(True),
    )
    spec = TaskSpec(
        task_id="task-1",
        source=source,
        model_path=model_path,
        conf=0.4,
        imgsz=320,
        device=device,
    )
    server._current_task = spec.task_id
    monkeypatch.setattr(
        cluster_task_engine,
        "_send_msg",
        lambda _conn, payload, sign=False: messages.append(
            (payload, sign)
        ),
    )

    server._run_inference(spec, object())

    assert engine.loaded == [(model_path, device)]
    expected_kwargs = {
        "conf": 0.4,
        "imgsz": 320,
        "verbose": False,
    }
    if device is not None:
        expected_kwargs["device"] = device
    assert engine.predict_calls[0][1] == expected_kwargs
    assert cv2.sources == [expected_source]
    assert cv2.capture.released is True
    assert engine.released is True
    assert server._current_task is None
    assert stopped == [True]
    assert len(messages) == 1
    payload, signed = messages[0]
    backend_status = payload.pop("backend_status")
    assert signed is True
    assert payload == {
        "type": "result",
        "task_id": "task-1",
        "frame": 1,
        "num_detections": 1,
        "classes": ["part"],
        "fps_hint": 25.0,
    }
    assert backend_status["backend"] == "openvino"
    assert backend_status["admission"] == "emergency"
    assert backend_status["degraded"] is True


def test_cluster_worker_releases_runtime_when_source_open_fails(monkeypatch):
    engine = _Engine()
    cv2 = _CV2()
    cv2.capture.isOpened = lambda: False
    messages = []
    config = {
        "cluster.task_bind_host": "127.0.0.1",
        "cluster.task_port": 59002,
    }
    server = ClusterWorkerServer(
        config=config,
        engine_factory=lambda _config: engine,
        cv2_module=cv2,
    )
    spec = TaskSpec(task_id="task-1", source="camera:0")
    server._current_task = spec.task_id
    monkeypatch.setattr(
        cluster_task_engine,
        "_send_msg",
        lambda _conn, payload, sign=False: messages.append((payload, sign)),
    )

    server._run_inference(spec, object())

    assert cv2.capture.released is True
    assert engine.released is True
    assert messages[0][0]["type"] == "error"
    assert "camera:0" in messages[0][0]["msg"]


def test_cluster_task_defaults_to_backend_policy_selection():
    spec = TaskSpec(task_id="task-1", source="camera:0")

    assert spec.model_path is None
    assert spec.device is None
