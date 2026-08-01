import json
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from yolov8.utils.model.model_service import (
    ModelService,
    ModelSlot,
    ModelSlotState,
    get_model_service,
)


def _config(**overrides):
    values = {
        "api.model_service.oom_memory_threshold_gb": 1.0,
        "api.model_service.load_wait_timeout_sec": 0.5,
        "api.model_service.loader_shutdown_timeout_sec": 0.5,
        "api.model_service.warmup_enabled": False,
        "api.model_service.max_name_length": 32,
        "api.model_service.max_tags": 4,
        "api.model_service.max_tag_length": 16,
        "prediction.imgsz": 16,
        "prediction.device": "cpu",
    }
    values.update(overrides)
    return values


class _FakeModel:
    def __init__(self, name="model", *, warmup_error=None):
        self.name = name
        self.close_calls = 0
        self.warmup_calls = 0
        self.warmup_error = warmup_error

    def __call__(self, image, verbose=False):
        self.warmup_calls += 1
        if self.warmup_error is not None:
            raise self.warmup_error

    def close(self):
        self.close_calls += 1


def _wait_until(predicate, timeout=1.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return bool(predicate())


@pytest.fixture(autouse=True)
def _reset_singleton():
    existing = ModelService._instance
    if existing is not None:
        existing.shutdown()
    ModelService._instance = None
    yield
    existing = ModelService._instance
    if existing is not None:
        existing.shutdown()
    ModelService._instance = None


def test_plain_dict_configuration_is_applied():
    service = ModelService(
        cfg=_config(
            **{
                "api.model_service.oom_memory_threshold_gb": 7.0,
                "api.model_service.warmup_enabled": True,
                "prediction.imgsz": 24,
            }
        )
    )

    assert service._oom_threshold_gb == pytest.approx(7.0)
    assert service._enable_warmup is True
    assert service._imgsz == 24
    assert service._device == "cpu"


def test_model_slot_positional_constructor_remains_compatible():
    slot = ModelSlot("default", "model.pt", ModelSlotState.READY)

    assert slot.state is ModelSlotState.READY
    assert slot.generation == 0


@pytest.mark.parametrize(
    ("name", "path", "tags", "error"),
    [
        (123, "model.pt", None, TypeError),
        ("", "model.pt", None, ValueError),
        (" name", "model.pt", None, ValueError),
        ("x" * 33, "model.pt", None, ValueError),
        ("name", "", None, ValueError),
        ("name", object(), None, TypeError),
        ("name", "model.pt", "tag", TypeError),
        ("name", "model.pt", ["a", "b", "c", "d", "e"], ValueError),
        ("name", "model.pt", [1], TypeError),
        ("name", "model.pt", [""], ValueError),
        ("name", "model.pt", ["x" * 17], ValueError),
    ],
)
def test_register_validates_public_inputs(name, path, tags, error):
    service = ModelService(cfg=_config())

    with pytest.raises(error):
        service.register(name, path, tags=tags)


def test_register_copies_tags_and_replacement_releases_old_slot():
    service = ModelService(cfg=_config())
    tags = ["fast"]
    service.register("default", "old.pt", tags=tags)
    old_slot = service._slots["default"]
    old_model = _FakeModel("old")
    old_slot.model = old_model
    old_slot.state = ModelSlotState.READY
    tags.append("mutated")

    service.register("default", "new.pt")

    assert old_model.close_calls == 1
    assert old_slot.model is None
    assert service._slots["default"].model_path == "new.pt"
    assert service._slots["default"].tags == []


def test_preload_loads_registered_model_in_background():
    service = ModelService(cfg=_config())
    model = _FakeModel()
    service._do_load = lambda path: model

    service.register("default", "model.pt", tags=("fast",), preload=True)

    assert _wait_until(lambda: service._slots["default"].state is ModelSlotState.READY)
    assert service._slots["default"].model is model
    assert service._slots["default"].tags == ["fast"]
    assert _wait_until(lambda: service.status()["active_loader_threads"] == 0)


def test_concurrent_get_model_loads_once_and_counts_every_request():
    service = ModelService(cfg=_config())
    service.register("default", "model.pt")
    model = _FakeModel()
    started = threading.Event()
    release = threading.Event()
    load_calls = 0
    load_lock = threading.Lock()

    def load(path):
        nonlocal load_calls
        with load_lock:
            load_calls += 1
        started.set()
        assert release.wait(timeout=1.0)
        return model

    service._do_load = load
    results = []
    errors = []

    def get():
        try:
            results.append(service.get_model("default"))
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=get) for _ in range(5)]
    for thread in threads:
        thread.start()
    assert started.wait(timeout=1.0)
    release.set()
    for thread in threads:
        thread.join(timeout=1.0)

    assert errors == []
    assert results == [model] * 5
    assert load_calls == 1
    assert service._slots["default"].request_count == 5


def test_load_failure_is_reported_and_next_request_retries():
    service = ModelService(cfg=_config())
    service.register("default", "model.pt")
    attempts = 0
    model = _FakeModel()

    def load(path):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("load failed")
        return model

    service._do_load = load

    with pytest.raises(RuntimeError, match="load failed"):
        service.get_model("default")

    assert service._slots["default"].state is ModelSlotState.ERROR
    assert service.get_model("default") is model
    assert attempts == 2


def test_get_model_timeout_does_not_corrupt_late_success():
    service = ModelService(
        cfg=_config(**{"api.model_service.load_wait_timeout_sec": 0.03})
    )
    service.register("default", "model.pt")
    model = _FakeModel()
    release = threading.Event()
    service._do_load = lambda path: (release.wait(timeout=1.0), model)[1]

    with pytest.raises(TimeoutError):
        service.get_model("default")

    release.set()
    assert _wait_until(lambda: service._slots["default"].state is ModelSlotState.READY)
    assert service.get_model("default") is model


def test_reregister_during_load_discards_late_old_model():
    service = ModelService(cfg=_config())
    service.register("default", "old.pt")
    old_model = _FakeModel("old")
    new_model = _FakeModel("new")
    started = threading.Event()
    release = threading.Event()

    def load(path):
        if path == "old.pt":
            started.set()
            assert release.wait(timeout=1.0)
            return old_model
        return new_model

    service._do_load = load
    errors = []

    def get():
        try:
            service.get_model("default")
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=get)
    thread.start()
    assert started.wait(timeout=1.0)
    service.register("default", "new.pt")
    release.set()
    thread.join(timeout=1.0)

    assert _wait_until(lambda: old_model.close_calls == 1)
    assert errors and "replaced" in str(errors[0])
    assert service._slots["default"].model_path == "new.pt"
    assert service._slots["default"].model is None
    assert service.get_model("default") is new_model


def test_unregister_during_load_releases_late_model():
    service = ModelService(cfg=_config())
    service.register("default", "model.pt")
    model = _FakeModel()
    started = threading.Event()
    release = threading.Event()

    def load(path):
        started.set()
        assert release.wait(timeout=1.0)
        return model

    service._do_load = load
    errors = []

    def get():
        try:
            service.get_model("default")
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=get)
    thread.start()
    assert started.wait(timeout=1.0)
    assert service.unregister("default") is True
    assert service.unregister("default") is False
    release.set()
    thread.join(timeout=1.0)

    assert errors and "unregistered" in str(errors[0])
    assert _wait_until(lambda: model.close_calls == 1)


@pytest.mark.parametrize(("warmup_error", "expected_done"), [(None, True), (RuntimeError("bad warmup"), False)])
def test_warmup_result_is_reported_without_rejecting_loaded_model(warmup_error, expected_done):
    service = ModelService(
        cfg=_config(**{"api.model_service.warmup_enabled": True})
    )
    service.register("default", "model.pt")
    model = _FakeModel(warmup_error=warmup_error)
    service._do_load = lambda path: model

    assert service.get_model("default") is model

    slot = service._slots["default"]
    assert slot.state is ModelSlotState.READY
    assert slot.warmup_done is expected_done
    assert slot.warmup_error == (None if expected_done else "bad warmup")
    assert model.warmup_calls == 1


def test_hot_swap_success_is_atomic_and_releases_old_model():
    service = ModelService(cfg=_config())
    service.register("default", "old.pt")
    old_model = _FakeModel("old")
    new_model = _FakeModel("new")
    slot = service._slots["default"]
    slot.model = old_model
    slot.state = ModelSlotState.READY
    service._do_load = lambda path: new_model

    service.hot_swap("default", "new.pt")

    assert slot.state is ModelSlotState.READY
    assert slot.model is new_model
    assert slot.model_path == "new.pt"
    assert old_model.close_calls == 1
    assert service.get_model("default") is new_model


def test_hot_swap_failure_restores_live_old_model():
    service = ModelService(cfg=_config())
    service.register("default", "old.pt")
    old_model = _FakeModel("old")
    slot = service._slots["default"]
    slot.model = old_model
    slot.state = ModelSlotState.READY
    service._do_load = lambda path: (_ for _ in ()).throw(RuntimeError("swap load failed"))

    with pytest.raises(RuntimeError) as error:
        service.hot_swap("default", "new.pt")

    assert isinstance(error.value.__cause__, RuntimeError)
    assert slot.state is ModelSlotState.READY
    assert slot.model is old_model
    assert slot.model_path == "old.pt"
    assert "swap load failed" in slot.error_message
    assert old_model.close_calls == 0


def test_hot_swap_timeout_restores_old_model_and_releases_late_new_model():
    service = ModelService(
        cfg=_config(**{"api.model_service.load_wait_timeout_sec": 0.03})
    )
    service.register("default", "old.pt")
    old_model = _FakeModel("old")
    new_model = _FakeModel("new")
    slot = service._slots["default"]
    slot.model = old_model
    slot.state = ModelSlotState.READY
    release = threading.Event()
    service._do_load = lambda path: (release.wait(timeout=1.0), new_model)[1]

    with pytest.raises(TimeoutError):
        service.hot_swap("default", "new.pt")

    assert slot.state is ModelSlotState.READY
    assert slot.model is old_model
    assert slot.model_path == "old.pt"
    release.set()
    assert _wait_until(lambda: new_model.close_calls == 1)
    assert old_model.close_calls == 0


def test_hot_swap_rejects_unknown_and_busy_slots():
    service = ModelService(cfg=_config())
    with pytest.raises(ValueError):
        service.hot_swap("missing", "new.pt")

    service.register("default", "old.pt")
    service._slots["default"].state = ModelSlotState.LOADING
    with pytest.raises(RuntimeError, match="busy"):
        service.hot_swap("default", "new.pt")


def test_loader_thread_start_failure_sets_slot_error(monkeypatch):
    service = ModelService(cfg=_config())
    service.register("default", "model.pt")

    monkeypatch.setattr(threading.Thread, "start", lambda self: (_ for _ in ()).throw(RuntimeError("no thread")))

    with pytest.raises(RuntimeError, match="no thread"):
        service.get_model("default")

    slot = service._slots["default"]
    assert slot.state is ModelSlotState.ERROR
    assert "unable to start" in slot.error_message
    assert service._loader_threads == set()


def test_get_model_reports_empty_unknown_and_invalid_ready_slots():
    service = ModelService(cfg=_config())
    with pytest.raises(RuntimeError, match="no model slots"):
        service.get_model()
    with pytest.raises(ValueError, match="unknown"):
        service.get_model("missing")

    service.register("default", "model.pt")
    service._slots["default"].state = ModelSlotState.READY
    with pytest.raises(RuntimeError, match="without a model"):
        service.get_model("default")


def test_synchronous_load_slot_handles_success_failure_and_skip():
    service = ModelService(cfg=_config())
    service.register("default", "model.pt")
    model = _FakeModel()
    service._do_load = lambda path: model

    service._load_slot("default")
    service._load_slot("default")

    assert service._slots["default"].model is model
    assert service._slots["default"].state is ModelSlotState.READY

    service.register("failed", "failed.pt")
    service._do_load = lambda path: (_ for _ in ()).throw(RuntimeError("sync failure"))
    service._load_slot("failed")
    assert service._slots["failed"].state is ModelSlotState.ERROR
    assert "sync failure" in service._slots["failed"].error_message


def test_oom_evicts_oldest_slot_and_resets_runtime_metadata():
    service = ModelService(cfg=_config(**{"prediction.device": "cuda:0"}))
    first = _FakeModel("first")
    second = _FakeModel("second")
    service.register("first", "first.pt")
    service.register("second", "second.pt")
    first_slot = service._slots["first"]
    second_slot = service._slots["second"]
    first_slot.model = first
    first_slot.state = ModelSlotState.READY
    first_slot.last_used_at = 1.0
    first_slot.warmup_done = True
    second_slot.model = second
    second_slot.state = ModelSlotState.READY
    second_slot.last_used_at = 2.0
    availability = iter([0.0, 0.0, 2.0])
    service._get_available_gpu_memory_gb = lambda: next(availability)

    assert service.check_and_evict_oom() == 1

    assert first_slot.state is ModelSlotState.EMPTY
    assert first_slot.model is None
    assert first_slot.last_used_at is None
    assert first_slot.warmup_done is False
    assert first.close_calls == 1
    assert second_slot.model is second


def test_oom_noops_with_enough_memory_and_skips_replaced_candidate():
    service = ModelService(cfg=_config(**{"prediction.device": "cuda:0"}))
    service.register("default", "old.pt")
    old = _FakeModel("old")
    slot = service._slots["default"]
    slot.model = old
    slot.state = ModelSlotState.READY
    service._get_available_gpu_memory_gb = lambda: 2.0
    assert service.check_and_evict_oom() == 0

    calls = 0

    def available():
        nonlocal calls
        calls += 1
        if calls == 2:
            service.register("default", "new.pt")
        return 0.0

    service._get_available_gpu_memory_gb = available
    assert service.check_and_evict_oom() == 0
    assert service._slots["default"].model_path == "new.pt"
    assert old.close_calls == 1


def test_oom_eviction_is_disabled_for_cpu_models():
    service = ModelService(cfg=_config())
    service.register("default", "model.pt")
    model = _FakeModel()
    slot = service._slots["default"]
    slot.model = model
    slot.state = ModelSlotState.READY
    service._get_available_gpu_memory_gb = lambda: 0.0

    assert service.check_and_evict_oom() == 0
    assert slot.model is model
    assert model.close_calls == 0


def test_status_and_default_selection_prefer_ready_slot():
    service = ModelService(cfg=_config(**{"prediction.device": "cuda:0"}))
    service.register("loading", "loading.pt")
    service.register("ready", "ready.pt")
    model = _FakeModel()
    ready = service._slots["ready"]
    ready.model = model
    ready.state = ModelSlotState.READY
    ready.mark_used()
    service._get_available_gpu_memory_gb = lambda: 3.0

    assert service.get_model() is model
    status = service.status()

    assert status["closed"] is False
    assert status["device"] == "cuda:0"
    assert status["gpu_available_gb"] == pytest.approx(3.0)
    assert status["registered_slots"] == 2
    assert status["slots"]["ready"]["request_count"] == 2
    assert status["slots"]["ready"]["generation"] > 0


def test_status_is_strict_json_serializable_on_cpu():
    service = ModelService(cfg=_config())

    status = service.status()

    assert status["gpu_available_gb"] is None
    assert json.loads(json.dumps(status, allow_nan=False)) == status


def test_shutdown_releases_models_resets_singleton_and_is_idempotent():
    service = ModelService.get_instance(cfg=_config())
    service.register("default", "model.pt")
    model = _FakeModel()
    slot = service._slots["default"]
    slot.model = model
    slot.state = ModelSlotState.READY

    assert service.shutdown() is True
    assert service.shutdown() is True
    assert model.close_calls == 1
    assert ModelService._instance is None
    assert service.status()["closed"] is True

    replacement = get_model_service(cfg=_config())
    assert replacement is not service


def test_existing_instance_lookup_never_creates_a_service():
    assert ModelService.get_existing_instance() is None

    service = ModelService.get_instance(cfg=_config())

    assert ModelService.get_existing_instance() is service
    service.shutdown()
    assert ModelService.get_existing_instance() is None


def test_shutdown_unblocks_waiters_and_late_loader_is_released():
    service = ModelService(cfg=_config())
    service.register("default", "model.pt")
    model = _FakeModel()
    started = threading.Event()
    release = threading.Event()

    def load(path):
        started.set()
        assert release.wait(timeout=1.0)
        return model

    service._do_load = load
    errors = []

    def get():
        try:
            service.get_model("default")
        except Exception as exc:
            errors.append(exc)

    waiter = threading.Thread(target=get)
    waiter.start()
    assert started.wait(timeout=1.0)
    assert service.shutdown() is False
    waiter.join(timeout=1.0)
    assert errors and "closed" in str(errors[0])

    release.set()
    assert _wait_until(lambda: model.close_calls == 1)


def test_closed_service_rejects_register_get_and_context_entry():
    service = ModelService(cfg=_config())
    service.shutdown()

    with pytest.raises(RuntimeError, match="closed"):
        service.register("default", "model.pt")
    with pytest.raises(RuntimeError, match="closed"):
        service.get_model()
    with pytest.raises(RuntimeError, match="closed"):
        service.__enter__()


def test_context_manager_shuts_service_down():
    service = ModelService(cfg=_config())

    with service as entered:
        assert entered is service

    assert service.status()["closed"] is True


def test_singleton_reuses_live_instance():
    first = get_model_service(cfg=_config())
    second = get_model_service(cfg=_config(**{"api.model_service.oom_memory_threshold_gb": 9.0}))

    assert second is first
    assert second._oom_threshold_gb == pytest.approx(1.0)


def test_default_loader_forwards_resolved_device_to_runtime(tmp_path):
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"fixture")

    class Runtime:
        def __init__(self):
            self.load_calls = []
            self.close_calls = 0

        def load(self, path, *, device=None):
            self.load_calls.append((path, device))

        def close(self):
            self.close_calls += 1

    runtime = Runtime()
    config = _config()
    service = ModelService(
        cfg=config,
        runtime_factory=lambda runtime_config: (
            runtime
            if runtime_config is config
            else pytest.fail("unexpected runtime config")
        ),
    )

    loaded = service._do_load(str(model_path))

    assert loaded is runtime
    assert runtime.load_calls == [(str(model_path), "cpu")]

    with pytest.raises(FileNotFoundError):
        service._do_load(str(tmp_path / "missing.pt"))


def test_default_loader_releases_runtime_when_load_fails(tmp_path):
    model_path = tmp_path / "model.pt"
    model_path.write_bytes(b"fixture")

    class FailingRuntime:
        def __init__(self):
            self.close_calls = 0

        def load(self, _path, *, device=None):
            raise RuntimeError(f"load failed on {device}")

        def close(self):
            self.close_calls += 1

        release = close

    runtime = FailingRuntime()
    service = ModelService(
        cfg=_config(),
        runtime_factory=lambda _config: runtime,
    )

    with pytest.raises(RuntimeError, match="load failed on cpu"):
        service._do_load(str(model_path))

    assert runtime.close_calls == 1


def test_cuda_helpers_and_auto_device_resolution(monkeypatch):
    state = {"emptied": 0}
    fake_cuda = SimpleNamespace(
        is_available=lambda: True,
        empty_cache=lambda: state.__setitem__("emptied", state["emptied"] + 1),
        mem_get_info=lambda index: (2 * 1024**3, 4 * 1024**3),
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=fake_cuda))

    assert ModelService._resolve_device("auto") == "cuda:0"
    assert ModelService._resolve_device("cpu") == "cpu"
    assert ModelService._resolve_device(" 1 ") == "cuda:1"
    with pytest.raises(ValueError, match="must not be empty"):
        ModelService._resolve_device(" ")
    assert ModelService._get_available_gpu_memory_gb() == pytest.approx(2.0)
    ModelService._try_empty_gpu_cache()
    assert state["emptied"] == 1


def test_cuda_helper_failures_are_contained(monkeypatch):
    fake_cuda = SimpleNamespace(
        is_available=lambda: True,
        empty_cache=lambda: (_ for _ in ()).throw(RuntimeError("empty failed")),
        mem_get_info=lambda index: (_ for _ in ()).throw(RuntimeError("query failed")),
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=fake_cuda))

    ModelService._try_empty_gpu_cache()

    assert ModelService._get_available_gpu_memory_gb() == float("inf")


def test_release_model_contains_close_errors_and_avoids_duplicate_target():
    class BrokenModel:
        def __init__(self):
            self.model = self
            self.calls = 0

        def close(self):
            self.calls += 1
            raise RuntimeError("close failed")

    model = BrokenModel()

    ModelService._release_model(model)

    assert model.calls == 1


def test_release_model_delegates_resource_ownership_to_outer_runtime():
    class InnerModel:
        def __init__(self):
            self.close_calls = 0

        def close(self):
            self.close_calls += 1

    class Runtime:
        def __init__(self, inner):
            self.model = inner
            self.close_calls = 0

        def close(self):
            self.close_calls += 1

    inner = InnerModel()
    runtime = Runtime(inner)

    ModelService._release_model(runtime)

    assert runtime.close_calls == 1
    assert inner.close_calls == 0
