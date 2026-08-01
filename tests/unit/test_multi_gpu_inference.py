from __future__ import annotations

import builtins
import importlib.util
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from yolov8.utils.multi_gpu_inference import (
    EnhancedMultiGPUInference,
    GPUStatus,
    InferenceTask,
    create_multi_gpu_inference,
)
from yolov8.utils.multi_gpu_inference_config import (
    MultiGPUInferenceSettings,
    canonicalize_load_balancing,
    load_multi_gpu_inference_settings,
)


ROOT = Path(__file__).resolve().parents[2]
CANONICAL_CONFIGS = (
    ROOT / "config.yaml",
    ROOT / "config.example.yaml",
    ROOT / "config.yaml.stable",
    ROOT / "yolov8" / "config.yaml",
    ROOT / "yolov8" / "config" / "default_config.yaml",
)


class FlatConfig:
    def __init__(self, values: dict[str, object]) -> None:
        self.values = values

    def get(self, key: str, default=None):
        return self.values.get(key, default)


class KeywordConfig(FlatConfig):
    def get(self, key: str, *, default=None):
        return self.values.get(key, default)


class FakeCuda:
    def __init__(self, count: int = 2) -> None:
        self.count = count
        self.available = True
        self.memory = 256 * 1024**2

    def is_available(self) -> bool:
        return self.available

    def device_count(self) -> int:
        return self.count

    def get_device_properties(self, _gpu_id: int):
        return SimpleNamespace(total_memory=8 * 1024**3)

    def memory_allocated(self, _gpu_id: int) -> int:
        return self.memory


class FakeModel:
    def __init__(self, behavior) -> None:
        self.behavior = behavior
        self.device = None
        self.calls: list[dict] = []

    def to(self, device: str):
        self.device = device
        return self

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        return self.behavior(self, kwargs)


def config_values(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "multi_gpu_inference.load_balancing": "performance_based",
        "multi_gpu_inference.enable_failover": False,
        "multi_gpu_inference.health_check_interval_seconds": 0.2,
        "multi_gpu_inference.prediction_timeout_seconds": 0.5,
        "multi_gpu_inference.worker_queue_timeout_seconds": 0.01,
        "multi_gpu_inference.shutdown_timeout_seconds": 0.5,
        "multi_gpu_inference.max_retries": 1,
        "multi_gpu_inference.gpu_error_threshold": 2,
        "multi_gpu_inference.default_confidence": 0.25,
        "multi_gpu_inference.default_iou": 0.45,
    }
    values.update(overrides)
    return values


def settings(**overrides: object) -> MultiGPUInferenceSettings:
    return MultiGPUInferenceSettings.from_config(FlatConfig(config_values(**overrides)))


def make_manager(
    monkeypatch,
    behavior,
    *,
    gpu_count: int = 2,
    manager_settings: MultiGPUInferenceSettings | None = None,
    **kwargs,
):
    cuda = FakeCuda(gpu_count)
    monkeypatch.setattr("yolov8.utils.multi_gpu_inference.TORCH_AVAILABLE", True)
    monkeypatch.setattr(
        "yolov8.utils.multi_gpu_inference.torch",
        SimpleNamespace(cuda=cuda),
    )
    models: list[FakeModel] = []

    def factory(_model_path: str) -> FakeModel:
        model = FakeModel(behavior)
        models.append(model)
        return model

    manager = EnhancedMultiGPUInference(
        "model.pt",
        settings=manager_settings or settings(),
        model_factory=factory,
        **kwargs,
    )
    return manager, models, cuda


def wait_until(predicate, timeout: float = 1.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return bool(predicate())


def test_canonical_configs_share_multi_gpu_inference_contract() -> None:
    sections = []
    for path in CANONICAL_CONFIGS:
        data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        sections.append(data["multi_gpu_inference"])
    assert all(section == sections[0] for section in sections[1:])


def test_module_import_defensively_handles_missing_optional_runtimes(monkeypatch) -> None:
    module_name = "_multi_gpu_inference_without_optional_runtimes"
    module_path = ROOT / "yolov8" / "utils" / "multi_gpu_inference.py"
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name in {"torch", "ultralytics"}:
            raise ImportError(f"blocked {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
        assert module.TORCH_AVAILABLE is False
    finally:
        sys.modules.pop(module_name, None)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("multi_gpu_inference.load_balancing", "unknown"),
        ("multi_gpu_inference.load_balancing", ""),
        ("multi_gpu_inference.enable_failover", 1),
        ("multi_gpu_inference.health_check_interval_seconds", 0),
        ("multi_gpu_inference.prediction_timeout_seconds", float("inf")),
        ("multi_gpu_inference.worker_queue_timeout_seconds", "1"),
        ("multi_gpu_inference.shutdown_timeout_seconds", -1),
        ("multi_gpu_inference.max_retries", -1),
        ("multi_gpu_inference.gpu_error_threshold", 0),
        ("multi_gpu_inference.default_confidence", 1.1),
        ("multi_gpu_inference.default_iou", True),
    ],
)
def test_settings_reject_invalid_values(key: str, value: object) -> None:
    with pytest.raises(ValueError):
        MultiGPUInferenceSettings.from_config(
            FlatConfig(config_values(**{key: value}))
        )


def test_settings_require_all_values_support_alias_and_default_loader(monkeypatch) -> None:
    values = config_values(**{"multi_gpu_inference.load_balancing": "performance"})
    assert MultiGPUInferenceSettings.from_config(KeywordConfig(values)).load_balancing == "performance_based"
    assert canonicalize_load_balancing(" round_robin ") == "round_robin"
    del values["multi_gpu_inference.max_retries"]
    with pytest.raises(KeyError, match="max_retries"):
        MultiGPUInferenceSettings.from_config(FlatConfig(values))

    monkeypatch.setattr(
        "yolov8.utils.common.env_config.get_config_manager",
        lambda: FlatConfig(config_values()),
    )
    assert load_multi_gpu_inference_settings().default_iou == pytest.approx(0.45)


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"model_path": ""}, ValueError),
        ({"model_path": "model.pt", "num_gpus": 0}, ValueError),
        ({"model_path": "model.pt", "enable_failover": "yes"}, ValueError),
        ({"model_path": "model.pt", "health_check_interval": 0}, ValueError),
        ({"model_path": "model.pt", "health_check_interval": "1"}, ValueError),
        ({"model_path": "model.pt", "load_balancing": "random"}, ValueError),
    ],
)
def test_manager_validates_constructor_arguments(monkeypatch, kwargs, error) -> None:
    monkeypatch.setattr("yolov8.utils.multi_gpu_inference.TORCH_AVAILABLE", False)
    with pytest.raises(error):
        EnhancedMultiGPUInference(
            settings=settings(),
            model_factory=Mock(),
            **kwargs,
        )


def test_manager_reports_missing_cuda_and_all_worker_initialization_failures(monkeypatch) -> None:
    logger = Mock()
    monkeypatch.setattr("yolov8.utils.multi_gpu_inference.TORCH_AVAILABLE", False)
    with pytest.raises(RuntimeError, match="未检测到"):
        EnhancedMultiGPUInference("model.pt", settings=settings(), logger=logger)
    logger.warning.assert_called()

    cuda = FakeCuda(1)
    cuda.available = False
    monkeypatch.setattr("yolov8.utils.multi_gpu_inference.TORCH_AVAILABLE", True)
    monkeypatch.setattr(
        "yolov8.utils.multi_gpu_inference.torch",
        SimpleNamespace(cuda=cuda),
    )
    with pytest.raises(RuntimeError, match="未检测到"):
        EnhancedMultiGPUInference("model.pt", settings=settings(), logger=logger)

    cuda = FakeCuda(1)
    monkeypatch.setattr("yolov8.utils.multi_gpu_inference.TORCH_AVAILABLE", True)
    monkeypatch.setattr(
        "yolov8.utils.multi_gpu_inference.torch",
        SimpleNamespace(cuda=cuda),
    )
    with pytest.raises(RuntimeError, match="初始化失败"):
        EnhancedMultiGPUInference(
            "model.pt",
            settings=settings(),
            model_factory=Mock(side_effect=RuntimeError("load failed")),
        )


def test_predict_success_forwards_arguments_callback_and_cleans_task_state(monkeypatch) -> None:
    callback = Mock()
    manager, models, _cuda = make_manager(
        monkeypatch,
        lambda model, kwargs: {"device": model.device, "source": kwargs["source"]},
        gpu_count=1,
    )
    try:
        result = manager.predict(
            "image.jpg",
            conf=0.4,
            iou=0.6,
            callback=callback,
            imgsz=320,
        )
        assert result == {"device": "cuda:0", "source": "image.jpg"}
        callback.assert_called_once_with(result)
        assert models[0].calls == [
            {
                "source": "image.jpg",
                "conf": 0.4,
                "iou": 0.6,
                "device": "cuda:0",
                "verbose": False,
                "imgsz": 320,
            }
        ]
        stats = manager.get_statistics()
        assert stats["successful_inferences"] == 1
        assert stats["failed_inferences"] == 0
        assert stats["pending_tasks"] == 0
        assert manager.completed_tasks == {}
    finally:
        manager.cleanup()


def test_prediction_validation_and_closed_manager(monkeypatch) -> None:
    manager, _models, _cuda = make_manager(
        monkeypatch,
        lambda _model, _kwargs: [],
        gpu_count=1,
    )
    with pytest.raises(ValueError, match="source"):
        manager.predict("")
    with pytest.raises(ValueError, match="conf"):
        manager.predict("x", conf=2)
    with pytest.raises(ValueError, match="conf"):
        manager.predict("x", conf="0.5")
    with pytest.raises(ValueError, match="iou"):
        manager.predict("x", iou=float("nan"))
    with pytest.raises(TypeError, match="callback"):
        manager.predict("x", callback="bad")
    with pytest.raises(ValueError, match="reserved"):
        manager.predict("x", device="cpu")
    with pytest.raises(TypeError, match="list"):
        manager.predict_batch(("x",))
    assert manager.predict_batch([]) == []
    manager.cleanup()
    manager.cleanup()
    with pytest.raises(RuntimeError, match="closed"):
        manager.predict("x")


def test_failed_inference_fails_over_to_another_gpu_without_waiting_for_timeout(monkeypatch) -> None:
    def behavior(model, kwargs):
        if model.device == "cuda:0":
            raise RuntimeError("device failure")
        return [model.device, kwargs["source"]]

    manager, models, _cuda = make_manager(
        monkeypatch,
        behavior,
        manager_settings=settings(
            **{
                "multi_gpu_inference.enable_failover": True,
                "multi_gpu_inference.max_retries": 1,
            }
        ),
    )
    try:
        result = manager.predict("image.jpg")
        assert result == ["cuda:1", "image.jpg"]
        assert len(models[0].calls) == 1
        assert len(models[1].calls) == 1
        stats = manager.get_statistics()
        assert stats["failover_count"] == 1
        assert stats["successful_inferences"] == 1
        assert stats["failed_inferences"] == 0
    finally:
        manager.cleanup()


def test_exhausted_retries_complete_failure_without_timeout(monkeypatch) -> None:
    manager, models, _cuda = make_manager(
        monkeypatch,
        lambda _model, _kwargs: (_ for _ in ()).throw(RuntimeError("failed")),
        gpu_count=1,
        manager_settings=settings(
            **{
                "multi_gpu_inference.enable_failover": True,
                "multi_gpu_inference.max_retries": 1,
            }
        ),
    )
    started = time.monotonic()
    try:
        assert manager.predict("image.jpg") is None
        assert time.monotonic() - started < 0.4
        assert len(models[0].calls) == 2
        stats = manager.get_statistics()
        assert stats["failed_inferences"] == 1
        assert stats["pending_tasks"] == 0
    finally:
        manager.cleanup()


def test_prediction_timeout_cancels_and_removes_task(monkeypatch) -> None:
    release = threading.Event()

    def behavior(_model, _kwargs):
        release.wait(timeout=0.3)
        return ["late"]

    manager, _models, _cuda = make_manager(
        monkeypatch,
        behavior,
        gpu_count=1,
        manager_settings=settings(
            **{
                "multi_gpu_inference.prediction_timeout_seconds": 0.03,
            }
        ),
    )
    assert manager.predict("image.jpg") is None
    assert manager.get_statistics()["pending_tasks"] == 0
    assert manager.get_statistics()["failed_inferences"] == 1
    release.set()
    manager.cleanup()


def test_predict_batch_executes_on_two_workers_concurrently_and_preserves_order(monkeypatch) -> None:
    barrier = threading.Barrier(2)

    def behavior(model, kwargs):
        barrier.wait(timeout=0.4)
        return f"{kwargs['source']}@{model.device}"

    manager, _models, _cuda = make_manager(
        monkeypatch,
        behavior,
        manager_settings=settings(
            **{"multi_gpu_inference.load_balancing": "round_robin"}
        ),
    )
    try:
        results = manager.predict_batch(["a.jpg", "b.jpg"])
        assert [result.split("@")[0] for result in results] == ["a.jpg", "b.jpg"]
        assert {result.split("@")[1] for result in results} == {"cuda:0", "cuda:1"}
    finally:
        manager.cleanup()


def test_callback_failure_is_isolated_and_health_status_is_updated(monkeypatch) -> None:
    logger = Mock()
    manager, _models, cuda = make_manager(
        monkeypatch,
        lambda _model, _kwargs: ["ok"],
        logger=logger,
    )
    try:
        assert manager.predict("x", callback=Mock(side_effect=RuntimeError("bad callback"))) == ["ok"]
        logger.warning.assert_called()

        manager.gpu_workers[0].error_count = manager.settings.gpu_error_threshold
        manager._check_gpu_health()
        assert manager.gpu_workers[0].status == GPUStatus.ERROR
        assert manager.gpu_workers[1].status == GPUStatus.AVAILABLE
        assert manager.load_balancer.gpu_load_history

        cuda.available = False
        manager._check_gpu_health()
        assert all(
            worker.status == GPUStatus.OFFLINE
            for worker in manager.gpu_workers.values()
        )
    finally:
        manager.cleanup()


def test_worker_queue_and_scheduler_edge_paths_are_completed(monkeypatch) -> None:
    logger = Mock()
    manager, _models, _cuda = make_manager(
        monkeypatch,
        lambda _model, _kwargs: ["ok"],
        gpu_count=2,
        logger=logger,
    )
    try:
        time.sleep(manager.settings.worker_queue_timeout_seconds * 2)
        worker = manager.gpu_workers[0]

        cancelled = InferenceTask(
            task_id="cancelled",
            source="x",
            conf=0.25,
            iou=0.45,
            callback=None,
            kwargs={},
            max_retries=0,
            cancelled=True,
        )
        worker.task_queue.put(cancelled)
        worker.task_queue.join()

        failing = InferenceTask(
            task_id="outer-error",
            source="x",
            conf=0.25,
            iou=0.45,
            callback=None,
            kwargs={},
            max_retries=0,
        )
        manager._run_task = Mock(side_effect=RuntimeError("worker failed"))
        worker.task_queue.put(failing)
        assert failing.completion_event.wait(timeout=1.0)
        logger.exception.assert_called()

        manager._handle_failed_attempt(worker, None, "ignored")
        assert manager._select_worker([]) is None
        manager.load_balancing = "least_loaded"
        selected = manager._select_worker(manager._available_workers())
        assert selected is not None

        manager.running = False
        assert manager._schedule_task(cancelled) is False
        manager.running = True
        for item in manager.gpu_workers.values():
            item.status = GPUStatus.OFFLINE
        assert manager.predict("unroutable.jpg") is None
        assert manager.get_statistics()["failed_inferences"] >= 2
    finally:
        manager.cleanup()


def test_health_loop_and_health_probe_failures_are_isolated(monkeypatch) -> None:
    logger = Mock()
    manager, _models, cuda = make_manager(
        monkeypatch,
        lambda _model, _kwargs: ["ok"],
        gpu_count=1,
        logger=logger,
        manager_settings=settings(
            **{
                "multi_gpu_inference.enable_failover": True,
                "multi_gpu_inference.health_check_interval_seconds": 0.01,
            }
        ),
    )
    try:
        manager._check_gpu_health = Mock(side_effect=RuntimeError("probe failed"))
        assert wait_until(lambda: logger.error.called)

        monkeypatch.setattr("yolov8.utils.multi_gpu_inference.TORCH_AVAILABLE", False)
        manager._check_gpu_health = EnhancedMultiGPUInference._check_gpu_health.__get__(manager)
        manager._check_gpu_health()

        monkeypatch.setattr("yolov8.utils.multi_gpu_inference.TORCH_AVAILABLE", True)
        cuda.get_device_properties = Mock(side_effect=RuntimeError("properties failed"))
        manager._check_gpu_health()
        assert manager.gpu_workers[0].status == GPUStatus.ERROR
        assert logger.warning.called
    finally:
        manager.cleanup()


def test_cleanup_during_inference_unblocks_caller_and_can_finish_reaping(monkeypatch) -> None:
    entered = threading.Event()
    release = threading.Event()

    def behavior(_model, _kwargs):
        entered.set()
        release.wait(timeout=1.0)
        return ["late"]

    manager, _models, _cuda = make_manager(
        monkeypatch,
        behavior,
        gpu_count=1,
        manager_settings=settings(
            **{
                "multi_gpu_inference.prediction_timeout_seconds": 1.0,
                "multi_gpu_inference.shutdown_timeout_seconds": 0.02,
            }
        ),
    )
    result: list[object] = []
    caller = threading.Thread(target=lambda: result.append(manager.predict("x")))
    caller.start()
    assert entered.wait(timeout=1.0)

    manager.cleanup()
    caller.join(timeout=1.0)
    assert result == [None]
    assert manager.get_statistics()["failed_inferences"] == 1
    assert manager.gpu_workers[0].status == GPUStatus.OFFLINE
    assert manager.gpu_workers[0].model is not None

    release.set()
    assert wait_until(lambda: not manager.gpu_workers[0].thread.is_alive())
    manager.cleanup()
    assert manager.gpu_workers[0].status == GPUStatus.OFFLINE
    assert manager.gpu_workers[0].model is None


def test_factory_context_manager_and_default_model_factory_contract(monkeypatch) -> None:
    manager, _models, _cuda = make_manager(
        monkeypatch,
        lambda _model, _kwargs: ["ok"],
        gpu_count=2,
    )
    manager.cleanup()

    runtimes = []

    class FakeRuntime:
        def __init__(self, config) -> None:
            self.config = config
            self.active_model_path = None
            self.loaded_paths = []
            self.loaded_devices = []
            self.closed = False

        def load(self, model_path, *, device=None) -> None:
            self.loaded_paths.append(model_path)
            self.loaded_devices.append(device)
            self.active_model_path = model_path or "policy.pt"

        def predict(self, **_kwargs):
            return []

        def release(self) -> None:
            self.closed = True

        close = release

    def runtime_factory(config):
        runtime = FakeRuntime(config)
        runtimes.append(runtime)
        return runtime

    direct = EnhancedMultiGPUInference._default_model_factory(
        None,
        runtime_factory=runtime_factory,
    )
    assert direct.loaded_paths == [None]
    direct.close()

    created = create_multi_gpu_inference(
        None,
        num_gpus=2,
        enable_failover=False,
        settings=settings(),
        runtime_factory=runtime_factory,
    )
    with created as entered:
        assert entered is created
        assert created.get_statistics()["running"] is True
        assert created.model_path == "policy.pt"
        assert [runtime.loaded_devices for runtime in runtimes] == [
            [None],
            ["cuda:0"],
            ["cuda:1"],
        ]
    assert created.get_statistics()["running"] is False
    assert all(
        worker.thread is not None and not worker.thread.is_alive()
        for worker in created.gpu_workers.values()
    )
    assert all(runtime.closed for runtime in runtimes)
