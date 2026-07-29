from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from yolov8.utils.data import preprocessing_pipeline as preprocessing_module
from yolov8.utils.data.preprocessing_pipeline import PreprocessingPipeline


RETRY_CONFIG = {
    "filesystem_persistence": {
        "retry_attempts": 2,
        "retry_delay_seconds": 0,
    }
}


def _pipeline(tmp_path: Path) -> PreprocessingPipeline:
    return PreprocessingPipeline(
        cache_dir=str(tmp_path / "cache"),
        config_manager=RETRY_CONFIG,
    )


def test_cache_key_tracks_image_content_at_same_source_path(tmp_path) -> None:
    pipeline = _pipeline(tmp_path)
    first_image = np.zeros((3, 3), dtype=np.uint8)
    changed_image = np.full((3, 3), 4, dtype=np.uint8)

    first = pipeline.process(first_image, image_path="same.jpg")
    changed = pipeline.process(changed_image, image_path="same.jpg")
    cached = pipeline.process(changed_image, image_path="same.jpg")

    assert np.array_equal(first, first_image)
    assert np.array_equal(changed, changed_image)
    assert np.array_equal(cached, changed_image)
    assert pipeline.get_statistics()["cache_misses"] == 2
    assert pipeline.get_statistics()["cache_hits"] == 1
    assert len(list((tmp_path / "cache").glob("*.npy"))) == 2


def test_cache_publish_retries_transient_sharing_conflict(
    tmp_path,
    monkeypatch,
) -> None:
    pipeline = _pipeline(tmp_path)
    real_replace = Path.replace
    attempts = 0

    def transient_replace(self, destination):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise PermissionError("simulated sharing conflict")
        return real_replace(self, destination)

    monkeypatch.setattr(Path, "replace", transient_replace)

    result = pipeline.process(
        np.ones((4, 4), dtype=np.uint8),
        image_path="retry.jpg",
    )

    assert result.sum() == 16
    assert attempts == 2
    assert len(list((tmp_path / "cache").glob("*.npy"))) == 1
    assert not list((tmp_path / "cache").glob(".*.tmp.npy"))


def test_concurrent_cache_writers_use_unique_temporary_files(
    tmp_path,
    monkeypatch,
) -> None:
    pipeline = _pipeline(tmp_path)
    image = np.arange(16, dtype=np.uint8).reshape(4, 4)
    workers = 4
    barrier = threading.Barrier(workers)
    paths: list[Path] = []
    paths_lock = threading.Lock()
    real_save = preprocessing_module.np.save

    def synchronized_cache_miss(_cache_key):
        barrier.wait(timeout=5)
        return None

    def synchronized_save(path, array, *args, **kwargs):
        with paths_lock:
            paths.append(Path(path))
        return real_save(path, array, *args, **kwargs)

    monkeypatch.setattr(pipeline, "_load_from_cache", synchronized_cache_miss)
    monkeypatch.setattr(preprocessing_module.np, "save", synchronized_save)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(
            executor.map(
                lambda _: pipeline.process(image, image_path="shared.jpg"),
                range(workers),
            )
        )

    assert all(np.array_equal(result, image) for result in results)
    assert len(paths) == workers
    assert len(set(paths)) == workers
    assert len(list((tmp_path / "cache").glob("*.npy"))) == 1
    assert not list((tmp_path / "cache").glob(".*.tmp.npy"))


def test_corrupt_cache_is_removed_and_rebuilt(tmp_path) -> None:
    pipeline = _pipeline(tmp_path)
    image = np.ones((2, 2), dtype=np.uint8)
    cache_key = pipeline._get_cache_key("corrupt.jpg", image)
    cache_file = tmp_path / "cache" / f"{cache_key}.npy"
    cache_file.write_bytes(b"not-a-numpy-file")

    result = pipeline.process(image, image_path="corrupt.jpg")

    assert np.array_equal(result, image)
    assert np.array_equal(np.load(cache_file, allow_pickle=False), image)
    assert not list((tmp_path / "cache").glob(".*.tmp.npy"))
