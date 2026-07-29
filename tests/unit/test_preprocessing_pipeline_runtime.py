from __future__ import annotations

import json
import os
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from yolov8.utils.data import preprocessing_pipeline_config as config_module
from yolov8.utils.common.filesystem_retry import load_filesystem_retry_settings
from yolov8.utils.data.preprocessing_cache import PreprocessingCache
from yolov8.utils.data.preprocessing_operations import (
    BuiltinPreprocessingOperations,
    _cast_like,
    _finite_float,
    _positive_integer,
    _vector,
)
from yolov8.utils.data.preprocessing_pipeline import (
    PreprocessingPipeline,
    PreprocessingStep,
    create_preprocessing_pipeline,
)
from yolov8.utils.data.preprocessing_pipeline_config import (
    PreprocessingPipelineSettings,
)


@pytest.fixture
def settings() -> PreprocessingPipelineSettings:
    return PreprocessingPipelineSettings.from_config()


@pytest.fixture
def logger() -> Mock:
    return Mock()


@pytest.fixture
def operations(
    settings: PreprocessingPipelineSettings,
) -> BuiltinPreprocessingOperations:
    return BuiltinPreprocessingOperations(settings)


def _full_config() -> dict:
    return {
        "data_pipeline": {
            "preprocessing_pipeline": {
                "cache_directory": "temp/test-cache",
                "cache_ttl_seconds": 60,
                "max_cache_entries": 4,
                "max_cache_bytes": 4096,
                "cleanup_interval_writes": 2,
                "max_steps": 8,
                "resize_width": 8,
                "resize_height": 6,
                "resize_interpolation": "nearest",
                "normalize_mean": [0.5, 0.5, 0.5],
                "normalize_std": [0.25, 0.25, 0.25],
                "normalize_scale": 255,
                "blur_kernel_size": 3,
                "sharpen_kernel": [[0, -1, 0], [-1, 5, -1], [0, -1, 0]],
                "brightness_factor": 1.1,
                "brightness_offset_scale": 100,
                "contrast_factor": 1.2,
                "rotation_angle_degrees": 45,
                "rotation_scale": 1,
            }
        }
    }


def _cache(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
    logger: Mock,
    *,
    enabled: bool = True,
) -> PreprocessingCache:
    return PreprocessingCache(
        tmp_path / "cache",
        enabled,
        settings,
        load_filesystem_retry_settings(),
        logger,
    )


def _pipeline(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
    logger: Mock | None = None,
    *,
    enabled: bool = True,
) -> PreprocessingPipeline:
    return PreprocessingPipeline(
        enable_cache=enabled,
        cache_dir=str(tmp_path / "cache"),
        logger=logger,
        settings=settings,
    )


class _PositionalConfig:
    def __init__(self, values: dict[str, object]) -> None:
        self.values = values

    def get(self, key, fallback):
        return self.values.get(key, fallback)


class _FalseyLogger:
    def __bool__(self) -> bool:
        return False

    def debug(self, *args, **kwargs) -> None:
        return None

    def info(self, *args, **kwargs) -> None:
        return None

    def warning(self, *args, **kwargs) -> None:
        return None

    def exception(self, *args, **kwargs) -> None:
        return None


def test_config_read_and_required_helpers() -> None:
    missing = config_module._MISSING
    data = {"a": {"b": 1}, "direct.key": 2}
    assert config_module._read(data, "a.b") == 1
    assert config_module._read(data, "direct.key") == 2
    assert config_module._read(data, "a.missing") is missing
    assert config_module._read(object(), "key") is missing
    assert config_module._read(_PositionalConfig({"key": 3}), "key") == 3
    assert config_module._required({"key": 4}, {}, "key") == 4
    assert config_module._required({}, {"key": 5}, "key") == 5
    with pytest.raises(KeyError, match="Missing required"):
        config_module._required({}, {}, "key")


@pytest.mark.parametrize("value", [True, 0, -1, 1.5, float("inf"), object()])
def test_config_positive_integer_rejects_invalid_values(value) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        config_module._positive_integer(value, "limit")
    assert config_module._positive_integer("2", "limit") == 2


def test_config_scalar_vector_kernel_and_path_validation() -> None:
    assert config_module._odd_integer(3, "kernel") == 3
    with pytest.raises(ValueError, match="odd"):
        config_module._odd_integer(2, "kernel")
    assert config_module._finite_float("1.5", "number") == 1.5
    assert config_module._finite_float(1, "number", positive=True) == 1.0
    for invalid in (True, object(), float("nan")):
        with pytest.raises(ValueError, match="finite"):
            config_module._finite_float(invalid, "number")
    with pytest.raises(ValueError, match="positive"):
        config_module._finite_float(0, "number", positive=True)
    assert config_module._nonnegative_float(0, "number") == 0
    with pytest.raises(ValueError, match="non-negative"):
        config_module._nonnegative_float(-1, "number")
    assert config_module._number_vector([1, 2], "vector") == (1.0, 2.0)
    for invalid in ("1", [], [object()]):
        with pytest.raises(ValueError):
            config_module._number_vector(invalid, "vector")
    assert config_module._kernel([[1]], "kernel") == ((1.0,),)
    for invalid in ("x", [], [[1, 2], [3, 4]], [[1], [2], [3]]):
        with pytest.raises(ValueError):
            config_module._kernel(invalid, "kernel")
    assert config_module._path_text(" cache ", "path") == "cache"
    for invalid in ("", "bad\npath", 1):
        with pytest.raises(ValueError):
            config_module._path_text(invalid, "path")
    assert config_module._interpolation(" LINEAR ", "method") == "linear"
    with pytest.raises(ValueError, match="must be one"):
        config_module._interpolation("unknown", "method")


def test_settings_load_complete_mapping_and_reject_zero_std() -> None:
    loaded = PreprocessingPipelineSettings.from_config(_full_config())
    assert loaded.cache_directory == "temp/test-cache"
    assert loaded.resize_interpolation == "nearest"
    assert loaded.sharpen_kernel[1][1] == 5
    invalid = _full_config()
    invalid["data_pipeline"]["preprocessing_pipeline"]["normalize_std"] = [1, 0, 1]
    with pytest.raises(ValueError, match="must not contain zero"):
        PreprocessingPipelineSettings.from_config(invalid)


@pytest.mark.parametrize("value", [True, 0, -1, 1.5, float("inf"), object()])
def test_operation_positive_integer_rejects_invalid_values(value) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        _positive_integer(value, "size")
    assert _positive_integer(3, "size", odd=True) == 3
    with pytest.raises(ValueError, match="odd"):
        _positive_integer(2, "size", odd=True)


def test_operation_float_vector_and_cast_helpers() -> None:
    assert _finite_float("2", "factor") == 2
    assert _finite_float(1, "factor", positive=True) == 1
    assert _finite_float(0, "factor", nonnegative=True) == 0
    for invalid in (True, object(), float("nan")):
        with pytest.raises(ValueError):
            _finite_float(invalid, "factor")
    with pytest.raises(ValueError, match="positive"):
        _finite_float(0, "factor", positive=True)
    with pytest.raises(ValueError, match="non-negative"):
        _finite_float(-1, "factor", nonnegative=True)

    assert _vector([1], 3, "mean").shape == (1, 1, 1)
    assert _vector([1, 2, 3], 3, "mean").shape == (1, 1, 3)
    assert _vector([1], 1, "mean").shape == (1,)
    for invalid in ("1", [1, 2], [float("nan")], [object()]):
        with pytest.raises(ValueError):
            _vector(invalid, 3, "mean")

    image = np.array([[0, 255]], dtype=np.uint8)
    assert np.array_equal(
        _cast_like(np.array([[-1, 300]], dtype=np.float32), image),
        image,
    )
    float_image = np.ones((1, 1), dtype=np.float32)
    assert _cast_like(np.array([[2.5]]), float_image).dtype == np.float32


def test_builtin_function_registry_and_resize(
    operations: BuiltinPreprocessingOperations,
) -> None:
    assert set(operations.functions()) == {
        "resize",
        "normalize",
        "grayscale",
        "blur",
        "sharpen",
        "brightness",
        "contrast",
        "crop",
        "flip",
        "rotate",
    }
    image = np.zeros((3, 4, 3), dtype=np.uint8)
    assert operations.resize(image).shape == (
        operations.settings.resize_height,
        operations.settings.resize_width,
        3,
    )
    assert operations.resize(
        image,
        width=2,
        height=5,
        interpolation="nearest",
    ).shape == (5, 2, 3)
    with pytest.raises(ValueError, match="unsupported"):
        operations.resize(image, interpolation="bad")
    with pytest.raises(ValueError):
        operations.resize(image, width=0)


def test_normalize_returns_float_without_uint8_wraparound(
    operations: BuiltinPreprocessingOperations,
) -> None:
    image = np.full((2, 2, 3), 255, dtype=np.uint8)
    normalized = operations.normalize(image, mean=[0.5], std=[0.5])
    assert normalized.dtype == np.float32
    assert np.allclose(normalized, 1.0)
    grayscale = operations.normalize(
        np.full((2, 2), 127.5, dtype=np.float32),
        mean=[0.5],
        std=[0.5],
    )
    assert np.allclose(grayscale, 0.0)
    with pytest.raises(ValueError, match="zero"):
        operations.normalize(image, std=[0])
    with pytest.raises(ValueError):
        operations.normalize(image, mean=[1, 2])
    with pytest.raises(ValueError):
        operations.normalize(image, scale=0)


def test_grayscale_supports_known_channel_layouts(
    operations: BuiltinPreprocessingOperations,
) -> None:
    two_dimensional = np.arange(4, dtype=np.uint8).reshape(2, 2)
    assert np.array_equal(operations.grayscale(two_dimensional), two_dimensional)
    assert operations.grayscale(np.zeros((2, 2, 1), dtype=np.uint8)).shape == (2, 2)
    assert operations.grayscale(np.zeros((2, 2, 3), dtype=np.uint8)).shape == (2, 2)
    assert operations.grayscale(np.zeros((2, 2, 4), dtype=np.uint8)).shape == (2, 2)
    with pytest.raises(ValueError, match="channel count"):
        operations.grayscale(np.zeros((2, 2, 2), dtype=np.uint8))


def test_blur_sharpen_brightness_and_contrast(
    operations: BuiltinPreprocessingOperations,
) -> None:
    image = np.full((5, 5, 3), 100, dtype=np.uint8)
    assert operations.blur(image, kernel_size=3).shape == image.shape
    with pytest.raises(ValueError, match="odd"):
        operations.blur(image, kernel_size=2)
    assert operations.sharpen(image).shape == image.shape
    with pytest.raises(ValueError, match="odd square"):
        operations.sharpen(image, kernel=[[1, 2], [3, 4]])
    with pytest.raises(ValueError, match="finite"):
        operations.sharpen(image, kernel=[[float("nan")]])

    darker = operations.adjust_brightness(image, factor=0)
    brighter = operations.adjust_brightness(image, factor=2)
    assert darker.min() == 0
    assert brighter.min() == 200
    assert operations.adjust_contrast(image, factor=2).min() == 200
    with pytest.raises(ValueError):
        operations.adjust_brightness(image, factor=-1)
    with pytest.raises(ValueError):
        operations.adjust_contrast(image, factor=-1)


def test_crop_flip_and_rotate_boundaries(
    operations: BuiltinPreprocessingOperations,
) -> None:
    image = np.arange(4 * 5, dtype=np.uint8).reshape(4, 5)
    assert operations.crop(image, x=1, y=1).shape == (3, 4)
    assert operations.crop(image, x=1, y=1, width=2, height=2).shape == (2, 2)
    for kwargs in (
        {"x": True},
        {"x": 1.5},
        {"x": -1},
        {"x": 5},
        {"width": 0},
        {"x": 4, "width": 2},
    ):
        with pytest.raises(ValueError):
            operations.crop(image, **kwargs)
    assert np.array_equal(
        operations.flip(image, "horizontal"),
        cv2.flip(image, 1),
    )
    assert np.array_equal(operations.flip(image, "vertical"), cv2.flip(image, 0))
    assert np.array_equal(operations.flip(image, "both"), cv2.flip(image, -1))
    with pytest.raises(ValueError, match="direction"):
        operations.flip(image, "diagonal")
    assert operations.rotate(image).shape == image.shape
    assert operations.rotate(image, angle=0, scale=1).shape == image.shape
    with pytest.raises(ValueError):
        operations.rotate(image, angle=float("nan"))
    with pytest.raises(ValueError):
        operations.rotate(image, scale=0)


def test_disabled_cache_has_no_side_effects(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
    logger: Mock,
) -> None:
    cache = _cache(tmp_path, settings, logger, enabled=False)
    image = np.ones((2, 2), dtype=np.uint8)
    assert cache.get("key") is None
    assert cache.save("key", image) is False
    assert cache.prune() == 0
    assert cache.clear() == 0
    assert not cache.directory.exists()
    assert cache.get_statistics()["cache_misses"] == 0


def test_cache_round_trip_miss_hit_and_reset(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
    logger: Mock,
) -> None:
    cache = _cache(tmp_path, settings, logger)
    image = np.arange(4, dtype=np.uint8).reshape(2, 2)
    assert cache.get("key") is None
    assert cache.save("key", image)
    assert np.array_equal(cache.get("key"), image)
    stats = cache.get_statistics()
    assert stats["cache_misses"] == 1
    assert stats["cache_hits"] == 1
    assert stats["cache_writes"] == 1
    cache.reset_statistics()
    assert all(value == 0 for value in cache.get_statistics().values())


def test_cache_automatic_prune_runs_at_configured_interval(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
    logger: Mock,
    monkeypatch,
) -> None:
    cache = _cache(
        tmp_path,
        replace(settings, cleanup_interval_writes=1),
        logger,
    )
    prune = Mock(return_value=0)
    monkeypatch.setattr(cache, "prune", prune)
    assert cache.save("key", np.ones((2, 2), dtype=np.uint8))
    prune.assert_called_once()


@pytest.mark.parametrize(
    "image",
    [
        "bad",
        np.array([], dtype=np.uint8),
        np.zeros((2,), dtype=np.uint8),
        np.zeros((1, 1), dtype=np.bool_),
        np.array([[np.nan]], dtype=np.float32),
    ],
)
def test_cache_rejects_invalid_arrays(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
    logger: Mock,
    image,
) -> None:
    cache = _cache(tmp_path, settings, logger)
    with pytest.raises((TypeError, ValueError)):
        cache.save("key", image)


def test_cache_removes_expired_and_tampered_entries(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
    logger: Mock,
) -> None:
    cache = _cache(
        tmp_path,
        replace(settings, cache_ttl_seconds=0.01),
        logger,
    )
    image = np.ones((2, 2), dtype=np.uint8)
    assert cache.save("expired", image)
    path = cache.directory / "expired.npy"
    old = time.time() - 1
    os.utime(path, (old, old))
    assert cache.get("expired") is None
    assert not path.exists()

    np.save(cache.directory / "nan.npy", np.array([[np.nan]], dtype=np.float32))
    assert cache.get("nan") is None
    assert not (cache.directory / "nan.npy").exists()
    stats = cache.get_statistics()
    assert stats["cache_read_failures"] == 1
    assert stats["cache_evictions"] == 2


def test_cache_save_failure_and_cleanup_failure_are_observable(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
    logger: Mock,
    monkeypatch,
) -> None:
    cache = _cache(tmp_path, settings, logger)
    monkeypatch.setattr(
        np,
        "save",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("save failed")),
    )
    assert not cache.save("key", np.ones((2, 2), dtype=np.uint8))
    assert cache.get_statistics()["cache_write_failures"] == 1
    logger.warning.assert_called()

    path = cache.directory / "remove.npy"
    path.write_bytes(b"x")
    monkeypatch.setattr(
        Path,
        "unlink",
        lambda self, **_kwargs: (_ for _ in ()).throw(OSError("remove failed")),
    )
    assert cache._remove(path) is False


def test_cache_publish_failure_removes_completed_temporary(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
    logger: Mock,
    monkeypatch,
) -> None:
    cache = _cache(tmp_path, settings, logger)
    monkeypatch.setattr(
        Path,
        "replace",
        lambda self, target: (_ for _ in ()).throw(OSError("publish failed")),
    )
    assert not cache.save("key", np.ones((2, 2), dtype=np.uint8))
    assert not list(cache.directory.glob(".*.tmp.npy"))


def test_cache_prune_enforces_entry_and_byte_limits(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
    logger: Mock,
) -> None:
    limited = replace(
        settings,
        max_cache_entries=2,
        max_cache_bytes=500,
        cleanup_interval_writes=100,
        cache_ttl_seconds=3600,
    )
    cache = _cache(tmp_path, limited, logger)
    for index in range(4):
        assert cache.save(str(index), np.full((10, 10), index, dtype=np.uint8))
        path = cache.directory / f"{index}.npy"
        timestamp = time.time() + index
        os.utime(path, (timestamp, timestamp))
    temporary = cache.directory / ".stale.tmp.npy"
    temporary.write_bytes(b"x")
    old = time.time() - 7200
    os.utime(temporary, (old, old))
    removed = cache.prune()
    assert removed >= 3
    assert len(list(cache.directory.glob("*.npy"))) <= 2
    assert not temporary.exists()

    remaining = cache.clear()
    assert remaining <= 2
    assert not list(cache.directory.glob("*.npy"))


def test_cache_prune_removes_expired_entries_and_keeps_fresh_temporary(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
    logger: Mock,
) -> None:
    cache = _cache(
        tmp_path,
        replace(settings, cache_ttl_seconds=1),
        logger,
    )
    expired = cache.directory / "expired.npy"
    fresh_temp = cache.directory / ".fresh.tmp.npy"
    np.save(expired, np.ones((2, 2), dtype=np.uint8))
    fresh_temp.write_bytes(b"x")
    old = time.time() - 10
    os.utime(expired, (old, old))
    assert cache.prune() == 1
    assert not expired.exists()
    assert fresh_temp.exists()


def test_cache_failed_removal_is_not_counted_as_eviction(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
    logger: Mock,
    monkeypatch,
) -> None:
    cache = _cache(
        tmp_path,
        replace(settings, cache_ttl_seconds=0.01),
        logger,
    )
    path = cache.directory / "expired.npy"
    np.save(path, np.ones((2, 2), dtype=np.uint8))
    old = time.time() - 1
    os.utime(path, (old, old))
    monkeypatch.setattr(cache, "_remove", lambda _path: False)
    assert cache.get("expired") is None
    assert cache.get_statistics()["cache_evictions"] == 0

    path.write_bytes(b"corrupt")
    assert cache.get("expired") is None
    assert cache.get_statistics()["cache_evictions"] == 0


def test_cache_prune_handles_failed_expiry_and_capacity_removal(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
    logger: Mock,
    monkeypatch,
) -> None:
    cache = _cache(
        tmp_path,
        replace(
            settings,
            cache_ttl_seconds=1,
            max_cache_entries=1,
            max_cache_bytes=10_000,
        ),
        logger,
    )
    expired = cache.directory / "expired.npy"
    current = cache.directory / "current.npy"
    second = cache.directory / "second.npy"
    for path in (expired, current, second):
        np.save(path, np.ones((2, 2), dtype=np.uint8))
    old = time.time() - 10
    os.utime(expired, (old, old))
    monkeypatch.setattr(cache, "_remove", lambda _path: False)
    assert cache.prune() == 0


def test_cache_prune_enforces_byte_limit_independently(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
    logger: Mock,
) -> None:
    cache = _cache(
        tmp_path,
        replace(
            settings,
            max_cache_entries=10,
            max_cache_bytes=1,
            cleanup_interval_writes=100,
        ),
        logger,
    )
    assert cache.save("large", np.ones((2, 2), dtype=np.uint8))
    assert cache.prune() == 1
    assert cache.clear() == 0


def test_cache_prune_logs_metadata_and_temporary_stat_failures(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
    logger: Mock,
    monkeypatch,
) -> None:
    cache = _cache(tmp_path, settings, logger)
    cache_file = cache.directory / "entry.npy"
    np.save(cache_file, np.ones((2, 2), dtype=np.uint8))
    temporary = cache.directory / ".entry.tmp.npy"
    temporary.write_bytes(b"x")
    real_stat = Path.stat

    def failing_stat(path: Path, *args, **kwargs):
        if path in {cache_file, temporary}:
            raise OSError("stat failed")
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", failing_stat)
    assert cache.prune() == 0
    assert logger.warning.call_count >= 2


def test_pipeline_constructor_and_cache_path_contracts(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
) -> None:
    falsey_logger = _FalseyLogger()
    pipeline = _pipeline(tmp_path, settings, falsey_logger)
    assert pipeline.logger is falsey_logger
    with pytest.raises(ValueError, match="cannot be provided together"):
        PreprocessingPipeline(config_manager={}, settings=settings)
    with pytest.raises(TypeError, match="boolean"):
        PreprocessingPipeline(enable_cache=1, settings=settings)
    with pytest.raises(ValueError, match="non-empty"):
        PreprocessingPipeline(cache_dir="", settings=settings)
    with pytest.raises(ValueError, match="control"):
        PreprocessingPipeline(cache_dir="bad\npath", settings=settings)


def test_pipeline_falls_back_when_path_helper_is_unavailable(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
    logger: Mock,
    monkeypatch,
) -> None:
    import yolov8.utils.path as path_module

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        path_module,
        "get_path_helper",
        lambda: (_ for _ in ()).throw(RuntimeError("unavailable")),
    )
    configured = replace(settings, cache_directory="relative-cache")
    pipeline = PreprocessingPipeline(logger=logger, settings=configured)
    assert pipeline.cache_dir == tmp_path / "relative-cache"
    logger.debug.assert_called()


def test_pipeline_resolves_configured_relative_path_with_path_helper(
    settings: PreprocessingPipelineSettings,
    logger: Mock,
    monkeypatch,
    tmp_path: Path,
) -> None:
    import yolov8.utils.path as path_module

    monkeypatch.setattr(
        path_module,
        "get_path_helper",
        lambda: SimpleNamespace(base_dir=tmp_path),
    )
    pipeline = PreprocessingPipeline(
        enable_cache=False,
        logger=logger,
        settings=replace(settings, cache_directory="relative-cache"),
    )
    assert pipeline.cache_dir == tmp_path / "relative-cache"


def test_pipeline_constructor_loads_initial_config(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
) -> None:
    pipeline = PreprocessingPipeline(
        config={"steps": [{"name": "small", "func": "resize"}]},
        enable_cache=False,
        cache_dir=str(tmp_path / "cache"),
        settings=settings,
    )
    assert [step.name for step in pipeline.steps] == ["small"]


def test_step_management_is_validated_and_snapshotted(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
    logger: Mock,
) -> None:
    pipeline = _pipeline(tmp_path, replace(settings, max_steps=1), logger)
    params = {"factor": 2}
    pipeline.add_step("contrast", pipeline._adjust_contrast, params)
    params["factor"] = 5
    assert pipeline.steps[0].params["factor"] == 2
    snapshot = pipeline._snapshot_steps()
    snapshot[0].params["factor"] = 9
    assert pipeline.steps[0].params["factor"] == 2
    with pytest.raises(ValueError, match="exceeds"):
        pipeline.add_step("other", lambda image: image)
    with pytest.raises(ValueError, match="duplicate"):
        pipeline.add_step("contrast", pipeline._adjust_contrast)

    assert pipeline.enable_step("contrast", False)
    assert not pipeline.steps[0].enabled
    assert not pipeline.enable_step("missing")
    with pytest.raises(TypeError):
        pipeline.enable_step("contrast", 1)
    assert pipeline.remove_step("contrast")
    assert not pipeline.remove_step("missing")


def test_step_management_traverses_multiple_steps(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
) -> None:
    pipeline = _pipeline(tmp_path, settings)
    pipeline.add_step("first", lambda image: image)
    pipeline.add_step("second", lambda image: image)
    assert pipeline.enable_step("second", False)
    assert pipeline.remove_step("second")
    assert [step.name for step in pipeline.steps] == ["first"]


def test_empty_step_management_returns_false(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
) -> None:
    pipeline = _pipeline(tmp_path, settings)
    assert pipeline.remove_step("missing") is False
    assert pipeline.enable_step("missing") is False


@pytest.mark.parametrize(
    ("name", "func", "params", "enabled", "error"),
    [
        ("", lambda image: image, {}, True, ValueError),
        ("x", None, {}, True, TypeError),
        ("x", lambda image: image, [], True, TypeError),
        ("x", lambda image: image, {}, 1, TypeError),
        ("x", lambda image: image, {"bad": object()}, True, ValueError),
        ("x", lambda image: image, {"bad": float("nan")}, True, ValueError),
    ],
)
def test_step_validation_rejects_invalid_contracts(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
    name,
    func,
    params,
    enabled,
    error,
) -> None:
    pipeline = _pipeline(tmp_path, settings)
    with pytest.raises(error):
        pipeline.add_step(name, func, params, enabled)


def test_cache_key_tracks_steps_functions_and_image_content(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
) -> None:
    pipeline = _pipeline(tmp_path, settings)
    image = np.zeros((2, 2), dtype=np.uint8)
    first = pipeline._get_cache_key("image.jpg", image)
    changed = pipeline._get_cache_key("image.jpg", np.ones((2, 2), dtype=np.uint8))
    pipeline.add_step("identity", lambda value: value)
    with_step = pipeline._get_cache_key("image.jpg", image)
    assert len({first, changed, with_step}) == 3
    with pytest.raises(ValueError):
        pipeline._get_cache_key("", image)
    with pytest.raises(TypeError):
        pipeline._get_cache_key("image.jpg", "bad")
    assert pipeline._callable_name(pipeline._resize).endswith("PreprocessingPipeline._resize")
    assert pipeline._callable_payload(pipeline._resize)
    assert pipeline._callable_payload(len)
    assert pipeline._get_cache_key("path-only.jpg")
    with pytest.raises(ValueError, match="finite JSON"):
        pipeline._stable_json({"value": float("nan")})


def test_cache_key_tracks_custom_closure_state(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
) -> None:
    def with_offset(offset: int):
        def transform(image: np.ndarray) -> np.ndarray:
            return image + offset

        return transform

    image = np.zeros((2, 2), dtype=np.uint8)
    first = _pipeline(tmp_path / "first", settings)
    first.add_step("offset", with_offset(1))
    second = _pipeline(tmp_path / "second", settings)
    second.add_step("offset", with_offset(2))

    assert first._get_cache_key("image.jpg", image) != second._get_cache_key(
        "image.jpg", image
    )


@pytest.mark.parametrize(
    "image",
    [
        "bad",
        np.array([], dtype=np.uint8),
        np.zeros((2,), dtype=np.uint8),
        np.zeros((1, 1, 1, 1), dtype=np.uint8),
        np.zeros((1, 1), dtype=np.bool_),
        np.array([[np.inf]], dtype=np.float32),
    ],
)
def test_pipeline_rejects_invalid_images(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
    image,
) -> None:
    pipeline = _pipeline(tmp_path, settings)
    with pytest.raises((TypeError, ValueError)):
        pipeline.process(image)


def test_process_cache_disabled_does_not_record_false_miss(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
) -> None:
    pipeline = _pipeline(tmp_path, settings, enabled=False)
    image = np.ones((2, 2), dtype=np.uint8)
    assert np.array_equal(pipeline.process(image, image_path="image.jpg"), image)
    stats = pipeline.get_statistics()
    assert stats["cache_misses"] == 0
    assert stats["total_processes"] == stats["successful_processes"] == 1
    assert pipeline._save_to_cache_locked("key", image) is False


def test_enabled_private_cache_publish_compatibility(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
) -> None:
    pipeline = _pipeline(tmp_path, settings)
    image = np.ones((2, 2), dtype=np.uint8)
    assert pipeline._save_to_cache_locked("manual", image)
    assert np.array_equal(pipeline._load_from_cache("manual"), image)


def test_process_cache_hit_disabled_step_and_statistics(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
) -> None:
    pipeline = _pipeline(tmp_path, settings)
    pipeline.add_step("disabled", lambda image: image + 100, enabled=False)
    image = np.ones((2, 2), dtype=np.uint8)
    first = pipeline.process(image, image_path="image.jpg")
    second = pipeline.process(image, image_path="image.jpg")
    assert np.array_equal(first, image)
    assert np.array_equal(second, image)
    stats = pipeline.get_statistics()
    assert stats["total_processes"] == 2
    assert stats["cache_misses"] == 1
    assert stats["cache_hits"] == 1
    assert stats["cache_hit_rate"] == 0.5
    assert stats["enabled_steps"] == 0


def test_process_failures_are_counted_and_re_raised(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
    logger: Mock,
) -> None:
    pipeline = _pipeline(tmp_path, settings, logger)

    def raises(_image):
        raise RuntimeError("step failed")

    pipeline.add_step("failure", raises)
    with pytest.raises(RuntimeError, match="step failed"):
        pipeline.process(np.ones((2, 2), dtype=np.uint8))
    stats = pipeline.get_statistics()
    assert stats["total_processes"] == stats["failed_processes"] == 1
    assert stats["successful_processes"] == 0
    logger.exception.assert_called_once()

    pipeline.remove_step("failure")
    pipeline.add_step("bad-output", lambda _image: None)
    with pytest.raises(TypeError, match="output"):
        pipeline.process(np.ones((2, 2), dtype=np.uint8))
    assert pipeline.get_statistics()["failed_processes"] == 2


def test_process_argument_contracts(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
) -> None:
    pipeline = _pipeline(tmp_path, settings)
    image = np.ones((2, 2), dtype=np.uint8)
    with pytest.raises(TypeError, match="use_cache"):
        pipeline.process(image, use_cache=1)
    for path in ("", 1):
        with pytest.raises(ValueError, match="image_path"):
            pipeline.process(image, image_path=path)


def test_load_config_is_transactional_and_supports_registry(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
    logger: Mock,
) -> None:
    pipeline = _pipeline(tmp_path, settings, logger)
    pipeline.add_step("existing", lambda image: image)

    def custom(image, value=1):
        return image + value

    pipeline.load_config(
        {
            "steps": [
                {
                    "name": "custom",
                    "func": "custom",
                    "params": {"value": 2},
                },
                {"name": "unknown", "func": "missing"},
            ]
        },
        function_registry={"custom": custom},
    )
    assert [step.name for step in pipeline.steps] == ["custom"]
    assert pipeline.process(np.ones((1, 1), dtype=np.uint8))[0, 0] == 3
    logger.warning.assert_called()

    before = list(pipeline.steps)
    with pytest.raises(ValueError, match="missing name"):
        pipeline.load_config({"steps": [{}]})
    assert pipeline.steps == before


@pytest.mark.parametrize(
    ("config", "registry", "error"),
    [
        ([], None, TypeError),
        ({"steps": "bad"}, None, TypeError),
        ({"steps": [1]}, None, TypeError),
        ({"steps": [{"name": "x", "func": 1}]}, None, ValueError),
        ({"steps": []}, [], TypeError),
        ({"steps": []}, {"": lambda image: image}, ValueError),
        (
            {
                "steps": [
                    {"name": "x", "func": "resize"},
                    {"name": "x", "func": "resize"},
                ]
            },
            None,
            ValueError,
        ),
    ],
)
def test_load_config_rejects_invalid_schema(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
    config,
    registry,
    error,
) -> None:
    pipeline = _pipeline(tmp_path, settings)
    with pytest.raises(error):
        pipeline.load_config(config, function_registry=registry)


def test_load_config_enforces_max_steps(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
) -> None:
    pipeline = _pipeline(tmp_path, replace(settings, max_steps=1))
    with pytest.raises(ValueError, match="exceeds"):
        pipeline.load_config(
            {
                "steps": [
                    {"name": "one", "func": "resize"},
                    {"name": "two", "func": "blur"},
                ]
            }
        )


def test_config_save_and_load_round_trip_builtin_and_custom(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
) -> None:
    pipeline = _pipeline(tmp_path, settings)
    pipeline.load_config(
        {
            "steps": [
                {
                    "name": "small",
                    "func": "resize",
                    "params": {"width": 3, "height": 2},
                }
            ]
        }
    )
    config_path = tmp_path / "nested" / "pipeline.json"
    pipeline.save_config(config_path)
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    assert payload["steps"][0]["func"] == "resize"
    rebuilt = _pipeline(tmp_path / "rebuilt", settings)
    rebuilt.load_config_file(config_path)
    assert rebuilt.process(np.zeros((4, 4, 3), dtype=np.uint8)).shape == (2, 3, 3)

    def custom(image):
        return image

    custom_pipeline = _pipeline(tmp_path / "custom", settings)
    custom_pipeline.add_step("custom", custom)
    custom_path = tmp_path / "custom.json"
    custom_pipeline.save_config(custom_path)
    custom_rebuilt = _pipeline(tmp_path / "custom-rebuilt", settings)
    custom_rebuilt.load_config_file(
        custom_path,
        function_registry={"custom": custom},
    )
    assert custom_rebuilt.steps[0].name == "custom"


def test_load_config_file_and_atomic_save_failures(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
    logger: Mock,
    monkeypatch,
) -> None:
    pipeline = _pipeline(tmp_path, settings, logger)
    bad = tmp_path / "bad.json"
    bad.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="failed to load"):
        pipeline.load_config_file(bad)
    with pytest.raises(ValueError, match="failed to load"):
        pipeline.load_config_file(tmp_path / "missing.json")

    pipeline.add_step("resize", pipeline._resize)
    real_replace = Path.replace

    def failing_replace(path: Path, target: Path):
        if path.name.endswith(".tmp"):
            raise OSError("publish failed")
        return real_replace(path, target)

    monkeypatch.setattr(Path, "replace", failing_replace)
    with pytest.raises(OSError, match="publish failed"):
        pipeline.save_config(tmp_path / "config.json")
    assert not list(tmp_path.glob(".*.tmp"))


def test_atomic_save_logs_temporary_cleanup_failure(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
    logger: Mock,
    monkeypatch,
) -> None:
    pipeline = _pipeline(tmp_path, settings, logger)
    pipeline.add_step("resize", pipeline._resize)

    monkeypatch.setattr(
        Path,
        "replace",
        lambda self, target: (_ for _ in ()).throw(OSError("publish failed")),
    )
    monkeypatch.setattr(
        Path,
        "unlink",
        lambda self, **_kwargs: (_ for _ in ()).throw(OSError("cleanup failed")),
    )
    with pytest.raises(OSError, match="publish failed"):
        pipeline.save_config(tmp_path / "config.json")
    assert any(
        "清理预处理配置临时文件失败" in str(call.args[0])
        for call in logger.warning.call_args_list
    )


def test_pipeline_builtin_compatibility_delegates(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
) -> None:
    pipeline = _pipeline(tmp_path, settings)
    color = np.full((5, 5, 3), 100, dtype=np.uint8)
    gray = np.full((5, 5), 100, dtype=np.uint8)
    assert pipeline._resize(color, width=2, height=2).shape == (2, 2, 3)
    assert pipeline._normalize(color).dtype == np.float32
    assert pipeline._grayscale(color).shape == (5, 5)
    assert pipeline._blur(color, kernel_size=3).shape == color.shape
    assert pipeline._sharpen(color).shape == color.shape
    assert pipeline._adjust_brightness(color).shape == color.shape
    assert pipeline._adjust_contrast(color).shape == color.shape
    assert pipeline._crop(color, width=2, height=2).shape == (2, 2, 3)
    assert pipeline._flip(gray).shape == gray.shape
    assert pipeline._rotate(gray, angle=0).shape == gray.shape


def test_statistics_reset_cache_lifecycle_factory_and_context(
    tmp_path: Path,
    settings: PreprocessingPipelineSettings,
    logger: Mock,
) -> None:
    pipeline = create_preprocessing_pipeline(
        enable_cache=True,
        cache_dir=str(tmp_path / "cache"),
        logger=logger,
        settings=settings,
    )
    assert isinstance(pipeline, PreprocessingPipeline)
    assert pipeline.get_statistics()["average_processing_time"] == 0.0
    assert pipeline.get_statistics()["cache_hit_rate"] == 0.0
    pipeline.process(np.ones((2, 2), dtype=np.uint8), image_path="image.jpg")
    assert pipeline.prune_cache() == 0
    assert pipeline.clear_cache() == 1
    pipeline.reset_statistics()
    stats = pipeline.get_statistics()
    assert stats["total_processes"] == 0
    assert stats["cache_writes"] == 0
    with pipeline as entered:
        assert entered is pipeline
    assert pipeline.__exit__(None, None, None) is False
    logger.info.assert_called()


def test_compatibility_module_exports() -> None:
    from yolov8.utils.preprocessing_pipeline import (
        PreprocessingPipeline as CompatiblePipeline,
        PreprocessingPipelineSettings as CompatibleSettings,
        PreprocessingStep as CompatibleStep,
        create_preprocessing_pipeline as compatible_factory,
    )

    assert CompatiblePipeline is PreprocessingPipeline
    assert CompatibleSettings is PreprocessingPipelineSettings
    assert CompatibleStep is PreprocessingStep
    assert compatible_factory is create_preprocessing_pipeline
