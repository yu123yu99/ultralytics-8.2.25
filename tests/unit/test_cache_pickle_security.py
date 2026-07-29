import io
import os
import pickle

import numpy as np
import pytest
import torch
from ultralytics.engine.results import Results

from yolov8.utils.common.cache_manager import DiskCache
from yolov8.utils.common.safe_pickle import safe_pickle_loads
from yolov8.utils.prediction_cache import PredictionCache


class _CommandPayload:
    def __init__(self, sentinel):
        self.sentinel = sentinel

    def __reduce__(self):
        command = f'echo executed > "{self.sentinel}"'
        return os.system, (command,)


class _NestedTorchPayload:
    def __init__(self, data):
        self.data = data

    def __reduce__(self):
        return torch.storage._load_from_bytes, (self.data,)


def _malicious_pickle(sentinel):
    return pickle.dumps(_CommandPayload(sentinel), protocol=pickle.HIGHEST_PROTOCOL)


def test_safe_pickle_rejects_arbitrary_global(tmp_path):
    sentinel = tmp_path / "executed.txt"

    with pytest.raises(pickle.UnpicklingError, match="not allowed"):
        safe_pickle_loads(_malicious_pickle(sentinel))

    assert not sentinel.exists()


def test_safe_pickle_blocks_nested_torch_pickle(tmp_path):
    sentinel = tmp_path / "nested-executed.txt"
    nested = io.BytesIO()
    torch.save(_CommandPayload(sentinel), nested)
    outer = pickle.dumps(_NestedTorchPayload(nested.getvalue()))

    with pytest.raises(pickle.UnpicklingError):
        safe_pickle_loads(outer)

    assert not sentinel.exists()


def test_disk_cache_round_trips_numpy_value(tmp_path):
    expected = {"array": np.arange(12, dtype=np.float32).reshape(3, 4), "label": "vehicle"}
    writer = DiskCache(cache_dir=str(tmp_path), default_ttl=60)

    assert writer.set("numpy", expected)

    restored = DiskCache(cache_dir=str(tmp_path), default_ttl=60).get("numpy")
    assert restored["label"] == expected["label"]
    np.testing.assert_array_equal(restored["array"], expected["array"])


def test_prediction_cache_round_trips_torch_results(tmp_path):
    expected = Results(
        orig_img=np.zeros((8, 8, 3), dtype=np.uint8),
        path="frame.jpg",
        names={0: "vehicle"},
        boxes=torch.tensor([[1.0, 1.0, 6.0, 6.0, 0.9, 0.0]]),
    )
    cache = PredictionCache(cache_dir=str(tmp_path), ttl=60)

    assert cache.set("frame.jpg", expected, conf=0.25, iou=0.45)
    cache._store.clear()

    restored = cache.get("frame.jpg", conf=0.25, iou=0.45)
    assert isinstance(restored, Results)
    assert restored.boxes.data.device.type == "cpu"
    torch.testing.assert_close(restored.boxes.data, expected.boxes.data)
    np.testing.assert_array_equal(restored.orig_img, expected.orig_img)


def test_disk_cache_deletes_malicious_file_without_executing_it(tmp_path):
    sentinel = tmp_path / "disk-executed.txt"
    cache = DiskCache(cache_dir=str(tmp_path), default_ttl=60)
    cache_path = cache._path_for("attack")
    cache_path.write_bytes(_malicious_pickle(sentinel))

    assert cache.get("attack") is None
    assert not cache_path.exists()
    assert not sentinel.exists()


def test_prediction_cache_deletes_malicious_file_without_executing_it(tmp_path):
    sentinel = tmp_path / "prediction-executed.txt"
    cache = PredictionCache(cache_dir=str(tmp_path), ttl=60)
    key = cache._make_key("attack.jpg", conf=None, iou=None)
    cache_path = cache._disk_path(key)
    cache_path.write_bytes(_malicious_pickle(sentinel))

    assert cache.get("attack.jpg") is None
    assert not cache_path.exists()
    assert not sentinel.exists()


def test_disk_cache_eviction_rejects_malicious_file(tmp_path):
    sentinel = tmp_path / "eviction-executed.txt"
    cache = DiskCache(cache_dir=str(tmp_path), default_ttl=60)
    cache_path = tmp_path / "malicious.pkl"
    cache_path.write_bytes(_malicious_pickle(sentinel))

    assert cache.evict_expired() == 1
    assert not cache_path.exists()
    assert not sentinel.exists()


def test_disk_cache_clear_reports_files_that_could_not_be_removed(
    tmp_path, monkeypatch, caplog
):
    cache = DiskCache(cache_dir=str(tmp_path), default_ttl=60)
    assert cache.set("locked", {"value": 1})
    locked = cache._path_for("locked")
    original_unlink = type(locked).unlink

    def guarded_unlink(path, *args, **kwargs):
        if path == locked:
            raise PermissionError("locked")
        return original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(type(locked), "unlink", guarded_unlink)

    with caplog.at_level("WARNING"):
        cache.clear()

    assert locked.exists()
    assert "Cache clear completed with 1 failure" in caplog.text
