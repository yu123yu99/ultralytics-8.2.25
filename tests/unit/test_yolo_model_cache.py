import gc
import weakref

import pytest

from yolov8.core.inference import inference_engine as engine_module
from yolov8.core.inference.inference_engine import InferenceEngine
from yolov8.utils.inference_worker import (
    InferenceWorkerRetiredError,
    get_active_inference_worker_keys,
    run_on_inference_worker,
)
from yolov8.utils.yolo_model_cache import (
    cache_and_acquire_yolo_model,
    cache_yolo_model,
    clear_cached_yolo_model,
    get_cached_yolo_model,
    get_cached_yolo_model_lease_count,
    get_cached_yolo_model_paths,
    release_cached_yolo_model,
)


class _Config:
    def __init__(self, values=None):
        self.values = dict(values or {})

    def get(self, key, default=None):
        return self.values.get(key, default)


class _Model:
    predictor = None


class _PredictModel(_Model):
    def __init__(self):
        self.calls = []

    def predict(self, source, **kwargs):
        self.calls.append((source, kwargs))
        return []


def test_inference_engine_forwards_rectangular_preprocessing_override():
    model = _PredictModel()
    engine = InferenceEngine(
        _Config(
            {
                "prediction.device": "cpu",
                "inference.model_cache_enabled": False,
                "inference.clear_cuda_cache_on_release": False,
            }
        )
    )
    engine._model = model

    try:
        engine._execute_predict_original("image.jpg", rect=False)
    finally:
        engine.release()

    assert model.calls
    assert model.calls[0][1]["rect"] is False


@pytest.mark.parametrize(
    ("model_path", "expected_preparations"),
    [
        ("model.ONNX", ["preflight", "prepare", "policy"]),
        ("model.pt", ["preflight", "policy"]),
    ],
)
def test_inference_engine_prepares_onnx_runtime_before_model_loading(
    monkeypatch,
    model_path,
    expected_preparations,
):
    events = []
    model = _Model()

    monkeypatch.setattr(
        engine_module,
        "prepare_onnxruntime_cuda_dependencies",
        lambda: events.append("prepare"),
    )
    monkeypatch.setattr(
        engine_module,
        "configure_ultralytics_runtime_policy",
        lambda _config: events.append("policy"),
    )
    monkeypatch.setattr(
        InferenceEngine,
        "_preflight_model_artifact",
        lambda _self, _path: events.append("preflight"),
    )

    def load_yolo_module(**_kwargs):
        events.append("import")

        def create_model(_path):
            events.append("load")
            return model

        return object(), create_model

    monkeypatch.setattr(
        engine_module,
        "load_yolo_module_with_retry",
        load_yolo_module,
    )
    monkeypatch.setattr(
        engine_module,
        "run_on_inference_worker",
        lambda func, *args, **_kwargs: func(*args),
    )
    engine = InferenceEngine(
        _Config(
            {
                "prediction.device": "cpu",
                "inference.model_cache_enabled": False,
                "inference.clear_cuda_cache_on_release": False,
            }
        )
    )

    try:
        engine.load_model(model_path)
        assert events == [*expected_preparations, "import", "load"]
    finally:
        engine.release()


def test_inference_engine_registry_does_not_keep_abandoned_instances_alive():
    engine = InferenceEngine(_Config())
    reference = weakref.ref(engine)

    del engine
    gc.collect()

    assert reference() is None


def test_abandoned_loaded_engine_releases_cache_lease(monkeypatch):
    clear_cached_yolo_model()
    model = _Model()
    model.predictor = object()
    monkeypatch.setattr(
        engine_module,
        "load_yolo_module_with_retry",
        lambda **_kwargs: (object(), lambda _path: model),
    )
    monkeypatch.setattr(
        engine_module,
        "run_on_inference_worker",
        lambda func, *args, **_kwargs: func(*args),
    )
    engine = InferenceEngine(
        _Config(
            {
                "prediction.device": "cpu",
                "inference.model_cache_enabled": True,
                "inference.clear_cuda_cache_on_release": False,
            }
        )
    )
    engine.load_model("abandoned.pt")
    reference = weakref.ref(engine)
    assert get_cached_yolo_model_lease_count("abandoned.pt", namespace="cpu") == 1

    del engine
    gc.collect()

    assert reference() is None
    assert get_cached_yolo_model("abandoned.pt", namespace="cpu") is None
    assert get_cached_yolo_model_lease_count("abandoned.pt", namespace="cpu") == 0
    assert model.predictor is None


def test_yolo_model_cache_evicts_least_recently_used_entry():
    clear_cached_yolo_model()
    first = _Model()
    second = _Model()
    third = _Model()
    try:
        cache_yolo_model("first.pt", first, max_entries=2)
        cache_yolo_model("second.pt", second, max_entries=2)
        assert get_cached_yolo_model("first.pt") is first

        cache_yolo_model("third.pt", third, max_entries=2)

        assert get_cached_yolo_model("first.pt") is first
        assert get_cached_yolo_model("second.pt") is None
        assert get_cached_yolo_model("third.pt") is third
        assert len(get_cached_yolo_model_paths()) == 2
    finally:
        clear_cached_yolo_model()


def test_shared_cached_model_survives_until_final_engine_release(monkeypatch):
    clear_cached_yolo_model()
    config = _Config(
        {
            "prediction.device": "cpu",
            "inference.model_cache_enabled": True,
            "inference.model_cache_max_entries": 2,
            "inference.clear_cuda_cache_on_release": False,
        }
    )
    shared_model = _Model()
    predictor = object()
    shared_model.predictor = predictor
    monkeypatch.setattr(
        engine_module,
        "load_yolo_module_with_retry",
        lambda **_kwargs: (object(), lambda _path: shared_model),
    )
    monkeypatch.setattr(
        engine_module,
        "run_on_inference_worker",
        lambda func, *args, **_kwargs: func(*args),
    )
    first = InferenceEngine(config)
    second = InferenceEngine(config)

    try:
        first.load_model("shared.pt")
        second.load_model("shared.pt")

        assert first.model is second.model is shared_model
        assert get_cached_yolo_model_lease_count("shared.pt", namespace="cpu") == 2

        first.release()

        assert get_cached_yolo_model("shared.pt", namespace="cpu") is shared_model
        assert get_cached_yolo_model_lease_count("shared.pt", namespace="cpu") == 1
        assert second.model.predictor is predictor
        assert first not in InferenceEngine._active_instances

        second.release()

        assert get_cached_yolo_model("shared.pt", namespace="cpu") is None
        assert get_cached_yolo_model_lease_count("shared.pt", namespace="cpu") == 0
        assert shared_model.predictor is None
        assert second not in InferenceEngine._active_instances
    finally:
        first.release()
        second.release()
        clear_cached_yolo_model()


def test_inference_engine_cache_is_partitioned_by_runtime_device(monkeypatch):
    clear_cached_yolo_model()
    created = []

    def create_model(_path):
        model = _Model()
        created.append(model)
        return model

    monkeypatch.setattr(
        engine_module,
        "load_yolo_module_with_retry",
        lambda **_kwargs: (object(), create_model),
    )
    cpu_engine = InferenceEngine(
        _Config(
            {
                "prediction.device": "cpu",
                "inference.model_cache_enabled": True,
                "inference.clear_cuda_cache_on_release": False,
            }
        )
    )
    cuda_engine = InferenceEngine(
        _Config(
            {
                "prediction.device": 0,
                "inference.model_cache_enabled": True,
                "inference.clear_cuda_cache_on_release": False,
            }
        )
    )

    try:
        cpu_engine.load_model("shared.pt")
        cuda_engine.load_model("shared.pt")

        assert len(created) == 2
        assert cpu_engine.model is not cuda_engine.model
        assert cpu_engine._model_runtime_key == "cpu"
        assert cuda_engine._model_runtime_key == "cuda:0"
        assert cpu_engine._model_worker_key != cuda_engine._model_worker_key
        assert get_cached_yolo_model("shared.pt", namespace="cpu") is cpu_engine.model
        assert get_cached_yolo_model("shared.pt", namespace="cuda:0") is cuda_engine.model
    finally:
        cpu_engine.release()
        cuda_engine.release()
        clear_cached_yolo_model()


def test_final_engine_release_retires_lane_against_late_prediction(monkeypatch):
    model = _Model()
    model.predictor = object()
    monkeypatch.setattr(
        engine_module,
        "load_yolo_module_with_retry",
        lambda **_kwargs: (object(), lambda _path: model),
    )
    engine = InferenceEngine(
        _Config(
            {
                "prediction.device": "cpu",
                "inference.model_cache_enabled": False,
                "inference.clear_cuda_cache_on_release": False,
            }
        )
    )
    engine.load_model("released.pt")
    stale_worker_key = engine._model_worker_key
    assert stale_worker_key is not None

    engine.release()

    with pytest.raises(InferenceWorkerRetiredError, match="retired"):
        run_on_inference_worker(lambda: "late", worker_key=stale_worker_key)
    assert str(stale_worker_key) not in get_active_inference_worker_keys()
    assert model.predictor is None


def test_cache_limit_never_evicts_an_active_lease():
    clear_cached_yolo_model()
    leased = _Model()
    disposable = _Model()
    try:
        assert cache_and_acquire_yolo_model("leased.pt", leased, max_entries=1) is leased
        cache_yolo_model("disposable.pt", disposable, max_entries=1)

        assert get_cached_yolo_model("leased.pt") is leased
        assert get_cached_yolo_model("disposable.pt") is None
        assert release_cached_yolo_model("leased.pt", leased) is True
    finally:
        clear_cached_yolo_model()


def test_model_cache_isolates_runtime_device_namespaces():
    clear_cached_yolo_model()
    cpu_model = _Model()
    cuda_model = _Model()
    try:
        cache_and_acquire_yolo_model(
            "shared.pt",
            cpu_model,
            namespace="cpu",
        )
        cache_and_acquire_yolo_model(
            "shared.pt",
            cuda_model,
            namespace="cuda:0",
        )

        assert get_cached_yolo_model("shared.pt", namespace="cpu") is cpu_model
        assert get_cached_yolo_model("shared.pt", namespace="cuda:0") is cuda_model
        assert len(get_cached_yolo_model_paths()) == 2

        clear_cached_yolo_model("shared.pt")

        assert get_cached_yolo_model("shared.pt", namespace="cpu") is None
        assert get_cached_yolo_model("shared.pt", namespace="cuda:0") is None
    finally:
        clear_cached_yolo_model()


def test_inference_engine_load_failure_keeps_previous_model(monkeypatch):
    class _FailingYOLO:
        def __init__(self, _model_path):
            raise RuntimeError("invalid checkpoint")

    engine = InferenceEngine(
        _Config(
            {
                "inference.model_cache_enabled": False,
                "inference.clear_cuda_cache_on_release": False,
            }
        )
    )
    previous_model = _Model()
    engine._model = previous_model
    engine._model_path = "previous.pt"
    monkeypatch.setattr(
        engine_module,
        "load_yolo_module_with_retry",
        lambda **_kwargs: (object(), _FailingYOLO),
    )

    with pytest.raises(RuntimeError, match="invalid checkpoint"):
        engine.load_model("broken.pt")

    assert engine.model is previous_model
    assert engine._model_path == "previous.pt"
    engine.release()
