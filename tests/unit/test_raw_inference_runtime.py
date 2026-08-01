from __future__ import annotations

from types import SimpleNamespace

import pytest

from yolov8.core.raw_inference_runtime import RawInferenceRuntime


class _Engine:
    def __init__(self, _config) -> None:
        self.model = SimpleNamespace(names={0: "person"})
        self.active_model_path = None
        self.active_backend = None
        self.active_backend_device = None
        self.load_calls: list[str | None] = []
        self.runtime_device_calls: list[str | None] = []
        self.predict_calls: list[tuple[object, dict]] = []
        self.released = False

    def load_model(self, model_path=None, *, runtime_device=None) -> None:
        self.load_calls.append(model_path)
        self.runtime_device_calls.append(runtime_device)
        self.active_model_path = model_path or "policy-model.engine"
        self.active_backend = "tensorrt" if model_path is None else "pytorch"
        self.active_backend_device = (
            runtime_device
            if runtime_device is not None
            else ("cuda:0" if model_path is None else None)
        )

    def predict_raw(self, source=None, **kwargs):
        self.predict_calls.append((source, kwargs))
        return [SimpleNamespace(boxes=[])]

    def release(self) -> None:
        self.released = True


def test_default_load_uses_backend_policy_and_preserves_raw_results() -> None:
    engine = _Engine(None)
    runtime = RawInferenceRuntime(
        {"prediction": {}},
        engine_factory=lambda _config: engine,
    )

    runtime.load()
    results = runtime.predict("image.jpg", conf=0.4)
    callable_results = runtime("callable.jpg", iou=0.5)

    assert engine.load_calls == [None]
    assert runtime.active_model_path == "policy-model.engine"
    assert runtime.active_backend == "tensorrt"
    assert runtime.active_device == "cuda:0"
    assert runtime.names == {0: "person"}
    assert results[0].boxes == []
    assert callable_results[0].boxes == []
    assert engine.predict_calls == [
        ("image.jpg", {"conf": 0.4}),
        ("callable.jpg", {"iou": 0.5}),
    ]

    runtime.release()
    assert engine.released is True


def test_explicit_standard_model_preserves_override() -> None:
    engine = _Engine(None)
    runtime = RawInferenceRuntime(engine_factory=lambda _config: engine)

    runtime.load("custom.pt")

    assert engine.load_calls == ["custom.pt"]
    assert runtime.active_model_path == "custom.pt"
    assert runtime.active_backend == "pytorch"
    runtime.release()


def test_runtime_device_override_is_forwarded_to_engine() -> None:
    engine = _Engine(None)
    runtime = RawInferenceRuntime(engine_factory=lambda _config: engine)

    runtime.load(device="cuda:1")

    assert engine.load_calls == [None]
    assert engine.runtime_device_calls == ["cuda:1"]
    assert runtime.active_device == "cuda:1"
    runtime.release()


def test_external_family_preserves_specialized_bridge() -> None:
    external_model = SimpleNamespace(
        names={0: "external"},
        predict=lambda source, **kwargs: [(source, kwargs)],
    )
    profile = SimpleNamespace(
        supports_predict=True,
        version="YOLOX",
    )
    runtime = RawInferenceRuntime(
        engine_factory=lambda _config: pytest.fail("engine must not be created"),
        family_loader=lambda model_path: (external_model, profile),
    )

    runtime.load("yolox-s.pt", device="cpu")

    assert runtime.active_model_path == "yolox-s.pt"
    assert runtime.active_backend == "external"
    assert runtime.predict("image.jpg", conf=0.2) == [
        ("image.jpg", {"conf": 0.2, "device": "cpu"})
    ]
    assert runtime.predict("image.jpg", device="cuda:1") == [
        ("image.jpg", {"device": "cuda:1"})
    ]


def test_unsupported_external_family_is_closed_before_rejection() -> None:
    class ExternalModel:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    external_model = ExternalModel()
    runtime = RawInferenceRuntime(
        engine_factory=lambda _config: pytest.fail("engine must not be created"),
        family_loader=lambda _model_path: (
            external_model,
            SimpleNamespace(supports_predict=False, version="YOLOX"),
        ),
    )

    with pytest.raises(RuntimeError, match="does not support prediction"):
        runtime.load("yolox-s.pt")

    assert external_model.closed is True
    assert runtime.model is None


def test_blank_explicit_model_is_rejected() -> None:
    runtime = RawInferenceRuntime()

    with pytest.raises(ValueError, match="non-empty"):
        runtime.load(" ")
    with pytest.raises(ValueError, match="device"):
        runtime.load(device=" ")


def test_failed_engine_load_releases_partial_runtime() -> None:
    class FailingEngine(_Engine):
        def load_model(self, model_path=None) -> None:
            raise RuntimeError("load failed")

    engine = FailingEngine(None)
    runtime = RawInferenceRuntime(engine_factory=lambda _config: engine)

    with pytest.raises(RuntimeError, match="load failed"):
        runtime.load()

    assert engine.released is True
