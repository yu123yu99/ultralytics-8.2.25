from __future__ import annotations

import builtins
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from yolov8.core import batch_optimizer_helper
from yolov8.utils.model import batch_optimizer as batch_module
from yolov8.utils.model.batch_optimizer import BatchConfig, BatchOptimizer
from yolov8.utils.model import batch_optimizer_config as config_module
from yolov8.utils.model.batch_optimizer_config import CONFIG_PREFIX


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILES = (
    "config.yaml",
    "config.example.yaml",
    "config.yaml.stable",
    "yolov8/config.yaml",
    "yolov8/config/default_config.yaml",
)


class FakeConfig:
    def __init__(self, values=None):
        self.values = values or {}

    def get(self, key, default=None):
        return self.values.get(key, default)


class KeywordDefaultConfig(FakeConfig):
    def get(self, key, *, default=None):
        return self.values.get(key, default)


class TestLogger:
    def __init__(self):
        self.info_messages = []
        self.warning_messages = []
        self.debug_messages = []

    @staticmethod
    def _format(message, args):
        return str(message) % args if args else str(message)

    def info(self, message, *args, **_kwargs):
        self.info_messages.append(self._format(message, args))

    def warning(self, message, *args, **_kwargs):
        self.warning_messages.append(self._format(message, args))

    def debug(self, message, *args, **_kwargs):
        self.debug_messages.append(self._format(message, args))


class SequenceClock:
    def __init__(self, values):
        self.values = iter(values)

    def __call__(self):
        return next(self.values)


def _config(**overrides) -> BatchConfig:
    values = {
        "enabled": True,
        "initial_batch_size": 4,
        "min_batch_size": 1,
        "max_batch_size": 16,
        "memory_threshold": 0.9,
        "auto_adjust": True,
        "warmup_iterations": 1,
        "benchmark_iterations": 2,
        "history_size": 4,
        "growth_factor": 1.5,
        "shrink_factor": 0.5,
        "oom_shrink_factor": 0.5,
        "stability_window": 3,
        "throughput_tolerance": 0.1,
        "search_max_iterations": 5,
    }
    values.update(overrides)
    return BatchConfig(**values)


def _flat_config(**overrides):
    values = {
        f"{CONFIG_PREFIX}.enabled": True,
        f"{CONFIG_PREFIX}.initial_batch_size": 4,
        f"{CONFIG_PREFIX}.min_batch_size": 1,
        f"{CONFIG_PREFIX}.max_batch_size": 16,
        f"{CONFIG_PREFIX}.memory_threshold": 0.9,
        f"{CONFIG_PREFIX}.auto_adjust": True,
        f"{CONFIG_PREFIX}.warmup_iterations": 1,
        f"{CONFIG_PREFIX}.benchmark_iterations": 2,
        f"{CONFIG_PREFIX}.history_size": 4,
        f"{CONFIG_PREFIX}.growth_factor": 1.5,
        f"{CONFIG_PREFIX}.shrink_factor": 0.5,
        f"{CONFIG_PREFIX}.oom_shrink_factor": 0.5,
        f"{CONFIG_PREFIX}.stability_window": 3,
        f"{CONFIG_PREFIX}.throughput_tolerance": 0.1,
        f"{CONFIG_PREFIX}.search_max_iterations": 5,
    }
    values.update(overrides)
    return values


def test_batch_optimizer_config_is_synchronized() -> None:
    sections = []
    for relative_path in CONFIG_FILES:
        document = yaml.safe_load(
            (PROJECT_ROOT / relative_path).read_text(encoding="utf-8")
        )
        sections.append(document["prediction"]["batch_optimization"])

    assert sections == [sections[0]] * len(sections)
    assert sections[0]["enabled"] is False
    assert BatchConfig.from_config(
        FakeConfig(_flat_config())
    ) == _config()


def test_batch_config_supports_keyword_only_config_and_defaults() -> None:
    configured = BatchConfig.from_config(
        KeywordDefaultConfig(_flat_config())
    )
    legacy = BatchConfig.from_config(FakeConfig())

    assert configured == _config()
    assert legacy == BatchConfig()


@pytest.mark.parametrize("config", [None, object()])
def test_batch_config_requires_get(config) -> None:
    with pytest.raises(TypeError, match="必须提供 get"):
        BatchConfig.from_config(config)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("enabled", "sometimes"),
        ("auto_adjust", None),
        ("initial_batch_size", True),
        ("min_batch_size", "bad"),
        ("max_batch_size", 1.5),
        ("warmup_iterations", -1),
        ("benchmark_iterations", 0),
        ("history_size", 0),
        ("stability_window", 1),
        ("search_max_iterations", 0),
        ("memory_threshold", True),
        ("memory_threshold", float("nan")),
        ("memory_threshold", 0),
        ("memory_threshold", 1.1),
        ("growth_factor", 1),
        ("shrink_factor", 0),
        ("oom_shrink_factor", 1.1),
        ("throughput_tolerance", -0.1),
        ("throughput_tolerance", 1.1),
    ],
)
def test_batch_config_rejects_invalid_config_values(key, value) -> None:
    with pytest.raises(ValueError, match=key):
        BatchConfig.from_config(
            FakeConfig(
                _flat_config(
                    **{f"{CONFIG_PREFIX}.{key}": value}
                )
            )
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"enabled": 1},
        {"auto_adjust": "true"},
        {"initial_batch_size": 0},
        {"warmup_iterations": -1},
        {"memory_threshold": 0},
        {"growth_factor": float("inf")},
        {"throughput_tolerance": True},
        {
            "min_batch_size": 4,
            "initial_batch_size": 2,
            "max_batch_size": 8,
        },
        {"history_size": 2, "stability_window": 3},
    ],
)
def test_batch_config_dataclass_validates_direct_construction(overrides) -> None:
    with pytest.raises(ValueError):
        _config(**overrides)


def test_batch_config_accepts_string_and_integer_boolean_values() -> None:
    config = BatchConfig.from_config(
        FakeConfig(
            _flat_config(
                **{
                    f"{CONFIG_PREFIX}.enabled": "yes",
                    f"{CONFIG_PREFIX}.auto_adjust": 0,
                }
            )
        )
    )

    assert config.enabled is True
    assert config.auto_adjust is False


def test_batch_config_accepts_false_string_boolean() -> None:
    config = BatchConfig.from_config(
        FakeConfig(
            _flat_config(
                **{f"{CONFIG_PREFIX}.enabled": "off"}
            )
        )
    )

    assert config.enabled is False


def test_float_parser_rejects_text_and_supports_unbounded_value() -> None:
    with pytest.raises(ValueError, match="metric"):
        config_module._as_float("invalid", "metric")

    assert config_module._as_float(2, "metric") == 2.0


def test_optimizer_default_device_uses_runtime_availability(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        batch_module.torch.cuda,
        "is_available",
        lambda: False,
    )

    optimizer = BatchOptimizer(config=_config())

    assert optimizer.device.type == "cpu"
    assert not optimizer._uses_cuda


def test_optimizer_preserves_explicit_device() -> None:
    device = torch.device("cpu")
    optimizer = BatchOptimizer(device=device, config=_config())

    assert optimizer.device is device


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("CUDA out of memory", True),
        ("cuda OUT OF MEMORY while allocating", True),
        ("other runtime failure", False),
    ],
)
def test_oom_error_detection(message, expected) -> None:
    assert BatchOptimizer._is_oom_error(RuntimeError(message)) is expected


def test_clear_cuda_cache_handles_cpu_and_cuda(
    monkeypatch,
) -> None:
    calls = []
    monkeypatch.setattr(batch_module.gc, "collect", lambda: calls.append("gc"))
    monkeypatch.setattr(
        batch_module.torch.cuda,
        "empty_cache",
        lambda: calls.append("cuda"),
    )
    monkeypatch.setattr(
        batch_module.torch.cuda,
        "is_available",
        lambda: False,
    )
    BatchOptimizer(torch.device("cpu"), _config())._clear_cuda_cache()
    assert calls == ["gc"]

    monkeypatch.setattr(
        batch_module.torch.cuda,
        "is_available",
        lambda: True,
    )
    BatchOptimizer(torch.device("cuda"), _config())._clear_cuda_cache()
    assert calls == ["gc", "cuda", "gc"]


def test_memory_usage_ratio_success_zero_total_and_failure(
    monkeypatch,
) -> None:
    optimizer = BatchOptimizer(torch.device("cuda"), _config())
    monkeypatch.setattr(
        batch_module.torch.cuda,
        "is_available",
        lambda: True,
    )
    monkeypatch.setattr(
        batch_module.torch.cuda,
        "memory_allocated",
        lambda _device: 25,
    )
    monkeypatch.setattr(
        batch_module.torch.cuda,
        "get_device_properties",
        lambda _device: SimpleNamespace(total_memory=100),
    )
    assert optimizer._memory_usage_ratio() == 0.25

    monkeypatch.setattr(
        batch_module.torch.cuda,
        "get_device_properties",
        lambda _device: SimpleNamespace(total_memory=0),
    )
    assert optimizer._memory_usage_ratio() == 0.0

    monkeypatch.setattr(
        batch_module.torch.cuda,
        "memory_allocated",
        lambda _device: (_ for _ in ()).throw(RuntimeError("probe")),
    )
    assert optimizer._memory_usage_ratio() == 0.0


def test_memory_usage_ratio_is_zero_on_cpu() -> None:
    optimizer = BatchOptimizer(torch.device("cpu"), _config())

    assert optimizer._memory_usage_ratio() == 0.0


def test_prepare_batch_input_tensor_shapes_and_plain_values() -> None:
    scalar = torch.tensor(2)
    already_batched = torch.ones(1, 3, 2, 2)
    sample = torch.ones(3, 2, 2)

    assert BatchOptimizer._prepare_batch_input(scalar, 4).shape == (4,)
    assert BatchOptimizer._prepare_batch_input(
        already_batched, 4
    ).shape == (4, 3, 2, 2)
    assert BatchOptimizer._prepare_batch_input(
        sample, 4
    ).shape == (4, 3, 2, 2)
    value = object()
    assert BatchOptimizer._prepare_batch_input(value, 2) == [value, value]


def test_invoke_model_supports_predict_callable_and_rejects_invalid() -> None:
    class Predictor:
        def predict(self, batch):
            return ("predict", batch)

    assert BatchOptimizer._invoke_model(Predictor(), [1]) == (
        "predict",
        [1],
    )
    assert BatchOptimizer._invoke_model(
        lambda batch: ("call", batch),
        [1],
    ) == ("call", [1])
    with pytest.raises(TypeError, match="必须可调用"):
        BatchOptimizer._invoke_model(object(), [1])


def test_optimal_batch_search_selects_best_and_resets_iterations(
    monkeypatch,
) -> None:
    optimizer = BatchOptimizer(torch.device("cpu"), _config(max_batch_size=8))
    throughputs = {1: 10.0, 2: 25.0, 4: 20.0, 8: 18.0}
    monkeypatch.setattr(
        optimizer,
        "_test_batch_size",
        lambda _model, _sample, size: throughputs[size],
    )
    monkeypatch.setattr(optimizer, "_clear_cuda_cache", lambda: None)

    assert optimizer.get_optimal_batch_size(object(), object()) == 2
    assert optimizer.iteration_count == 4
    assert optimizer.get_optimal_batch_size(
        object(),
        object(),
        max_iterations=2,
    ) == 2
    assert optimizer.iteration_count == 2


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_optimal_batch_search_rejects_invalid_limit(limit) -> None:
    optimizer = BatchOptimizer(torch.device("cpu"), _config())

    with pytest.raises(ValueError, match="max_iterations"):
        optimizer.get_optimal_batch_size(object(), object(), limit)


def test_optimal_batch_search_stops_at_memory_threshold(
    monkeypatch,
) -> None:
    optimizer = BatchOptimizer(torch.device("cpu"), _config())
    monkeypatch.setattr(
        optimizer,
        "_test_batch_size",
        lambda *_args: 10.0,
    )
    monkeypatch.setattr(
        optimizer,
        "_memory_usage_ratio",
        lambda: 0.95,
    )
    monkeypatch.setattr(optimizer, "_clear_cuda_cache", lambda: None)

    assert optimizer.get_optimal_batch_size(object(), object()) == 1
    assert optimizer.iteration_count == 1


def test_optimal_batch_search_handles_oom_and_propagates_other_errors(
    monkeypatch,
) -> None:
    optimizer = BatchOptimizer(torch.device("cpu"), _config())
    clears = []
    monkeypatch.setattr(
        optimizer,
        "_clear_cuda_cache",
        lambda: clears.append(True),
    )
    monkeypatch.setattr(
        optimizer,
        "_test_batch_size",
        lambda *_args: (_ for _ in ()).throw(
            RuntimeError("CUDA out of memory")
        ),
    )

    assert optimizer.get_optimal_batch_size(object(), object()) == 1
    assert len(clears) == 2

    monkeypatch.setattr(
        optimizer,
        "_test_batch_size",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("backend")),
    )
    with pytest.raises(RuntimeError, match="backend"):
        optimizer.get_optimal_batch_size(object(), object())


def test_test_batch_size_runs_warmup_and_benchmark() -> None:
    calls = []

    class Model:
        def predict(self, batch):
            calls.append(tuple(batch))

    optimizer = BatchOptimizer(
        torch.device("cpu"),
        _config(),
        clock=SequenceClock([10.0, 12.0]),
    )

    throughput = optimizer._test_batch_size(Model(), "sample", 3)

    assert throughput == 3.0
    assert len(calls) == 3
    assert all(len(batch) == 3 for batch in calls)


def test_test_batch_size_returns_zero_for_model_or_clock_failure() -> None:
    class FailingModel:
        def __call__(self, _batch):
            raise ValueError("inference failed")

    optimizer = BatchOptimizer(
        torch.device("cpu"),
        _config(),
        clock=SequenceClock([1.0, 1.0]),
    )

    assert optimizer._test_batch_size(FailingModel(), "sample", 2) == 0.0

    successful = BatchOptimizer(
        torch.device("cpu"),
        _config(),
        clock=SequenceClock([1.0, float("inf")]),
    )
    assert successful._test_batch_size(lambda _batch: None, "x", 1) == 0.0


def test_test_batch_size_synchronizes_cuda(
    monkeypatch,
) -> None:
    calls = []
    monkeypatch.setattr(
        batch_module.torch.cuda,
        "is_available",
        lambda: True,
    )
    monkeypatch.setattr(
        batch_module.torch.cuda,
        "synchronize",
        lambda device: calls.append(device),
    )
    optimizer = BatchOptimizer(
        torch.device("cuda"),
        _config(),
        clock=SequenceClock([1.0, 2.0]),
    )

    optimizer._test_batch_size(lambda _batch: None, "x", 1)

    assert calls == [optimizer.device, optimizer.device]


def test_test_batch_size_skips_cuda_synchronization_on_cpu(
    monkeypatch,
) -> None:
    calls = []
    monkeypatch.setattr(
        BatchOptimizer,
        "_uses_cuda",
        property(lambda _self: False),
    )
    monkeypatch.setattr(
        batch_module.torch.cuda,
        "synchronize",
        lambda device: calls.append(device),
    )
    optimizer = BatchOptimizer(
        torch.device("cpu"),
        _config(),
        clock=SequenceClock([1.0, 2.0]),
    )

    assert optimizer._test_batch_size(lambda _batch: None, "x", 1) > 0
    assert calls == []


@pytest.mark.parametrize(
    ("value", "maximum"),
    [
        (True, None),
        ("bad", None),
        (float("nan"), None),
        (-1, None),
        (2, 1),
    ],
)
def test_validated_metric_rejects_invalid_values(value, maximum) -> None:
    with pytest.raises(ValueError):
        BatchOptimizer._validated_metric(
            value,
            "metric",
            maximum=maximum,
        )


def test_validated_metric_accepts_numeric_string() -> None:
    assert BatchOptimizer._validated_metric("0.5", "metric", maximum=1) == 0.5


def test_history_is_bounded() -> None:
    optimizer = BatchOptimizer(torch.device("cpu"), _config(history_size=3))

    for value in range(5):
        optimizer._append_history(value / 10, float(value))

    assert optimizer.memory_history == [0.2, 0.3, 0.4]
    assert optimizer.performance_history == [2.0, 3.0, 4.0]


def test_dynamic_adjustment_disabled_and_high_memory_shrink() -> None:
    disabled = BatchOptimizer(
        torch.device("cpu"),
        _config(auto_adjust=False),
    )
    assert disabled.adjust_batch_size_dynamically(2, -1) == 4

    optimizer = BatchOptimizer(torch.device("cpu"), _config())
    assert optimizer.adjust_batch_size_dynamically(0.95, 10) == 2
    optimizer.current_batch_size = 1
    assert optimizer.adjust_batch_size_dynamically(0.95, 10) == 1


def test_dynamic_adjustment_grows_only_for_stable_positive_throughput() -> None:
    optimizer = BatchOptimizer(
        torch.device("cpu"),
        _config(initial_batch_size=1),
    )

    assert optimizer.adjust_batch_size_dynamically(0.1, 10) == 1
    assert optimizer.adjust_batch_size_dynamically(0.1, 10.5) == 1
    assert optimizer.adjust_batch_size_dynamically(0.1, 9.5) == 2

    optimizer.current_batch_size = optimizer.config.max_batch_size
    assert (
        optimizer.adjust_batch_size_dynamically(0.1, 10)
        == optimizer.config.max_batch_size
    )


def test_dynamic_adjustment_does_not_grow_zero_or_unstable_history() -> None:
    zero = BatchOptimizer(
        torch.device("cpu"),
        _config(initial_batch_size=2),
    )
    for _ in range(3):
        zero.adjust_batch_size_dynamically(0.1, 0)
    assert zero.current_batch_size == 2

    unstable = BatchOptimizer(
        torch.device("cpu"),
        _config(initial_batch_size=2),
    )
    for throughput in (10, 20, 10):
        unstable.adjust_batch_size_dynamically(0.1, throughput)
    assert unstable.current_batch_size == 2


@pytest.mark.parametrize(
    ("memory", "throughput"),
    [
        (-1, 1),
        (1.1, 1),
        (0.5, float("nan")),
    ],
)
def test_dynamic_adjustment_rejects_invalid_metrics(
    memory, throughput
) -> None:
    optimizer = BatchOptimizer(torch.device("cpu"), _config())

    with pytest.raises(ValueError):
        optimizer.adjust_batch_size_dynamically(memory, throughput)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ([1, 2], [1, 2]),
        ((1, 2), [1, 2]),
        (1, [1]),
    ],
)
def test_normalized_results(value, expected) -> None:
    assert BatchOptimizer._normalized_results(value) == expected


@pytest.mark.parametrize("batch_size", [0, -1, True, 1.5])
def test_batch_processing_rejects_invalid_batch_size(batch_size) -> None:
    optimizer = BatchOptimizer(torch.device("cpu"), _config())

    with pytest.raises(ValueError, match="batch_size"):
        optimizer.optimize_batch_processing(
            [1],
            lambda batch: batch,
            batch_size=batch_size,
        )


def test_batch_processing_requires_callable() -> None:
    optimizer = BatchOptimizer(torch.device("cpu"), _config())

    with pytest.raises(TypeError, match="process_func"):
        optimizer.optimize_batch_processing([1], None)


def test_batch_processing_processes_every_item_once_and_clamps_size() -> None:
    optimizer = BatchOptimizer(torch.device("cpu"), _config())
    batches = []

    def process(batch):
        batches.append(batch)
        return tuple(value * 10 for value in batch)

    results = optimizer.optimize_batch_processing(
        list(range(7)),
        process,
        batch_size=100,
    )

    assert results == [value * 10 for value in range(7)]
    assert batches == [list(range(7))]
    assert optimizer.optimize_batch_processing([], process) == []


def test_batch_processing_oom_retries_without_dropping_items(
    monkeypatch,
) -> None:
    optimizer = BatchOptimizer(torch.device("cpu"), _config())
    attempts = []
    monkeypatch.setattr(optimizer, "_clear_cuda_cache", lambda: None)

    def process(batch):
        attempts.append(batch.copy())
        if len(batch) > 2:
            raise RuntimeError("CUDA out of memory")
        return batch

    results = optimizer.optimize_batch_processing(
        list(range(7)),
        process,
        batch_size=4,
    )

    assert results == list(range(7))
    assert attempts[0] == [0, 1, 2, 3]
    assert attempts[1:] == [[0, 1], [2, 3], [4, 5], [6]]
    assert optimizer.current_batch_size == 2


def test_batch_processing_oom_at_minimum_raises(
    monkeypatch,
) -> None:
    optimizer = BatchOptimizer(torch.device("cpu"), _config())
    monkeypatch.setattr(optimizer, "_clear_cuda_cache", lambda: None)

    with pytest.raises(RuntimeError, match="最小批量"):
        optimizer.optimize_batch_processing(
            [1],
            lambda _batch: (_ for _ in ()).throw(
                RuntimeError("out of memory")
            ),
            batch_size=1,
        )


def test_batch_processing_propagates_non_oom_runtime_error() -> None:
    optimizer = BatchOptimizer(torch.device("cpu"), _config())

    with pytest.raises(RuntimeError, match="backend"):
        optimizer.optimize_batch_processing(
            [1],
            lambda _batch: (_ for _ in ()).throw(
                RuntimeError("backend")
            ),
        )


def test_batch_processing_uses_dynamic_cuda_adjustment(
    monkeypatch,
) -> None:
    config = _config(
        initial_batch_size=2,
        max_batch_size=4,
        stability_window=2,
    )
    optimizer = BatchOptimizer(
        torch.device("cuda"),
        config,
        clock=SequenceClock([0.0, 1.0, 1.0, 2.0]),
    )
    monkeypatch.setattr(
        batch_module.torch.cuda,
        "is_available",
        lambda: True,
    )
    monkeypatch.setattr(
        optimizer,
        "_memory_usage_ratio",
        lambda: 0.1,
    )
    batches = []

    results = optimizer.optimize_batch_processing(
        [1, 2, 3, 4],
        lambda batch: batches.append(batch.copy()) or batch,
    )

    assert results == [1, 2, 3, 4]
    assert batches == [[1, 2], [3, 4]]
    assert optimizer.current_batch_size == 3


def test_memory_stats_cpu_cuda_success_zero_total_and_failure(
    monkeypatch,
) -> None:
    cpu = BatchOptimizer(torch.device("cpu"), _config())
    assert cpu.get_memory_stats() == {}

    optimizer = BatchOptimizer(torch.device("cuda"), _config())
    monkeypatch.setattr(
        batch_module.torch.cuda,
        "is_available",
        lambda: True,
    )
    gib = 1024**3
    monkeypatch.setattr(
        batch_module.torch.cuda,
        "memory_allocated",
        lambda _device: gib,
    )
    monkeypatch.setattr(
        batch_module.torch.cuda,
        "memory_reserved",
        lambda _device: 2 * gib,
    )
    monkeypatch.setattr(
        batch_module.torch.cuda,
        "max_memory_allocated",
        lambda _device: 3 * gib,
    )
    monkeypatch.setattr(
        batch_module.torch.cuda,
        "get_device_properties",
        lambda _device: SimpleNamespace(total_memory=4 * gib),
    )

    assert optimizer.get_memory_stats() == {
        "allocated": 1.0,
        "reserved": 2.0,
        "max_allocated": 3.0,
        "total": 4.0,
        "usage_ratio": 0.25,
    }

    monkeypatch.setattr(
        batch_module.torch.cuda,
        "get_device_properties",
        lambda _device: SimpleNamespace(total_memory=0),
    )
    assert optimizer.get_memory_stats()["usage_ratio"] == 0.0

    monkeypatch.setattr(
        batch_module.torch.cuda,
        "memory_allocated",
        lambda _device: (_ for _ in ()).throw(RuntimeError("probe")),
    )
    assert optimizer.get_memory_stats() == {}


def test_reset_restores_state_and_clears_cache(
    monkeypatch,
) -> None:
    optimizer = BatchOptimizer(torch.device("cpu"), _config())
    optimizer.current_batch_size = 1
    optimizer.performance_history.append(1)
    optimizer.memory_history.append(1)
    optimizer.iteration_count = 3
    calls = []
    monkeypatch.setattr(
        optimizer,
        "_clear_cuda_cache",
        lambda: calls.append(True),
    )

    optimizer.reset()

    assert optimizer.current_batch_size == 4
    assert optimizer.performance_history == []
    assert optimizer.memory_history == []
    assert optimizer.iteration_count == 0
    assert calls == [True]


def test_helper_uses_canonical_implementation_and_disabled_default() -> None:
    assert batch_optimizer_helper.BatchOptimizer is BatchOptimizer
    assert batch_optimizer_helper.BatchConfig is BatchConfig
    assert (
        batch_optimizer_helper.init_batch_optimizer(
            FakeConfig(),
            "cuda",
        )
        is None
    )


@pytest.mark.parametrize("device", ["cpu", " CPU ", torch.device("cpu")])
def test_helper_skips_cpu_device(device) -> None:
    config = FakeConfig(_flat_config())

    assert (
        batch_optimizer_helper.init_batch_optimizer(
            config,
            device,
        )
        is None
    )


def test_helper_creates_optimizer_for_enabled_cuda() -> None:
    config = FakeConfig(_flat_config())

    optimizer = batch_optimizer_helper.init_batch_optimizer(
        config,
        "cuda:0",
    )

    assert isinstance(optimizer, BatchOptimizer)
    assert optimizer.device == torch.device("cuda:0")
    assert optimizer.config == _config()


def test_helper_preserves_falsey_logger_and_handles_invalid_config() -> None:
    class FalseyLogger(TestLogger):
        def __bool__(self):
            return False

    logger = FalseyLogger()
    config = FakeConfig(
        _flat_config(
            **{f"{CONFIG_PREFIX}.max_batch_size": 0}
        )
    )

    assert (
        batch_optimizer_helper.init_batch_optimizer(
            config,
            "cuda",
            logger,
        )
        is None
    )
    assert logger.warning_messages


def test_helper_handles_missing_runtime_dependencies(monkeypatch) -> None:
    config = FakeConfig(_flat_config())
    monkeypatch.setattr(batch_optimizer_helper, "torch", None)

    assert (
        batch_optimizer_helper.init_batch_optimizer(config, "cuda")
        is None
    )

    monkeypatch.setattr(batch_optimizer_helper, "torch", torch)
    monkeypatch.setattr(batch_optimizer_helper, "BatchOptimizer", None)
    assert (
        batch_optimizer_helper.init_batch_optimizer(config, "cuda")
        is None
    )

    monkeypatch.setattr(batch_optimizer_helper, "BatchConfig", None)
    assert (
        batch_optimizer_helper.init_batch_optimizer(config, "cuda")
        is None
    )


def test_experimental_helper_reexports_canonical_api() -> None:
    from yolov8.core.experimental import batch_optimizer_helper as legacy

    assert legacy.init_batch_optimizer is batch_optimizer_helper.init_batch_optimizer
    assert legacy.BatchOptimizer is batch_optimizer_helper.BatchOptimizer


def test_helper_module_import_fallbacks(
    monkeypatch,
) -> None:
    helper_path = (
        PROJECT_ROOT
        / "yolov8"
        / "core"
        / "batch_optimizer_helper.py"
    )
    original_import = builtins.__import__

    def failing_import(name, *args, **kwargs):
        if name in {
            "torch",
            "yolov8.utils.model.batch_optimizer",
        }:
            raise ImportError(f"missing {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", failing_import)
    from yolov8.utils.common import standardized_logger

    monkeypatch.setattr(
        standardized_logger,
        "get_logger",
        lambda _name: (_ for _ in ()).throw(RuntimeError("logger")),
    )

    namespace = runpy.run_path(str(helper_path))

    assert namespace["torch"] is None
    assert namespace["BatchOptimizer"] is None
    assert namespace["BatchConfig"] is None
