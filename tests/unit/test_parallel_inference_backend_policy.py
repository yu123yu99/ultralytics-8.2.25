from __future__ import annotations

from types import SimpleNamespace

import pytest

from yolov8.core import predict as predict_module
from yolov8.utils import parallel_inference as parallel_inference_module
from yolov8.utils.parallel_inference import ParallelInference


def test_parallel_inference_uses_policy_default_once_and_releases() -> None:
    state = SimpleNamespace(
        created=0,
        load_calls=[],
        predict_calls=[],
        released=False,
    )

    class FakeRuntime:
        active_device = "cuda:0"

        def __init__(self, config) -> None:
            state.created += 1
            assert config == {"runtime": "test"}

        def load(self, model_path=None, *, device=None) -> None:
            state.load_calls.append((model_path, device))

        def predict(self, source, **kwargs):
            state.predict_calls.append((source, kwargs))
            return [SimpleNamespace(source=source)]

        def release(self) -> None:
            state.released = True

    inference = ParallelInference(
        None,
        num_workers=3,
        config={"runtime": "test"},
        runtime_factory=FakeRuntime,
    )

    results = inference.predict_batch(
        ["a.jpg", "b.jpg", "c.jpg"],
        conf=0.3,
        device="cpu",
    )
    inference.cleanup()

    assert state.created == 1
    assert state.load_calls == [(None, None)]
    assert sorted(source for source, _kwargs in state.predict_calls) == [
        "a.jpg",
        "b.jpg",
        "c.jpg",
    ]
    assert all(
        kwargs["device"] == "cuda:0"
        for _source, kwargs in state.predict_calls
    )
    assert [result.source for result in results] == ["a.jpg", "b.jpg", "c.jpg"]
    assert state.released is True


def test_parallel_inference_preserves_explicit_model_override() -> None:
    state = SimpleNamespace(load_calls=[], released=False)

    class FakeRuntime:
        def __init__(self, _config) -> None:
            pass

        def load(self, model_path=None, *, device=None) -> None:
            state.load_calls.append((model_path, device))

        def predict(self, source, **_kwargs):
            return [SimpleNamespace(source=source)]

        def release(self) -> None:
            state.released = True

    inference = ParallelInference(
        "custom.onnx",
        runtime_factory=FakeRuntime,
    )

    inference.predict_batch(["image.jpg"], device="cpu")
    inference.cleanup()

    assert state.load_calls == [("custom.onnx", "cpu")]
    assert state.released is True


def test_parallel_cleanup_clears_runtime_even_if_release_fails() -> None:
    inference = ParallelInference(
        None,
        runtime_factory=lambda _config: None,
    )
    inference._model = SimpleNamespace(
        release=lambda: (_ for _ in ()).throw(RuntimeError("release failed"))
    )

    with pytest.raises(RuntimeError, match="release failed"):
        inference.cleanup()

    assert inference._model is None


def test_async_predict_propagates_policy_default_and_config(monkeypatch) -> None:
    state = SimpleNamespace(init=None, cleaned=False)
    config = {"runtime": "policy"}

    class FakeParallelInference:
        def __init__(self, **kwargs) -> None:
            state.init = kwargs

        def predict_batch(self, image_paths, **predict_kwargs):
            return [(list(image_paths), predict_kwargs)]

        def cleanup(self) -> None:
            state.cleaned = True

    monkeypatch.setattr(
        parallel_inference_module,
        "ParallelInference",
        FakeParallelInference,
    )
    monkeypatch.setattr(predict_module, "_get_config", lambda: config)

    results = predict_module.async_predict(
        ["image.jpg"],
        model_path=None,
        max_workers=2,
        conf=0.6,
    )

    assert state.init["model_path"] is None
    assert state.init["config"] is config
    assert state.init["num_workers"] == 2
    assert results == [(["image.jpg"], {"conf": 0.6})]
    assert state.cleaned is True


def test_async_predict_empty_input_does_not_create_executor(monkeypatch) -> None:
    monkeypatch.setattr(
        parallel_inference_module,
        "ParallelInference",
        lambda **_kwargs: pytest.fail("executor must not be created"),
    )

    assert predict_module.async_predict([]) == []
